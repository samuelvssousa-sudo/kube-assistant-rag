"""Record and replay (D78), and the key, which is written nowhere. No network: the "real" transport is a script."""

import ast
import json
import logging
import re
import subprocess
import sys
import traceback
from datetime import UTC, datetime
from pathlib import Path

import pytest
from llm_helpers import prices

import kube_assistant.llm as llm
from kube_assistant.llm import (
    Fail,
    LLMClient,
    LLMError,
    LLMInvalidOutput,
    LLMSetupError,
    Message,
    NotRecorded,
    RecordingRefused,
    RecordingTransport,
    ReplayTransport,
    Reply,
    RunBudget,
    ScriptedTransport,
    Slow,
    load_llm_settings,
)
from kube_assistant.rules import load_secret_patterns
from kube_assistant.schemas.llm_output import LLMOutput
from kube_assistant.schemas.pasted import PastedBlock
from kube_assistant.strict_model import StrictModel
from kube_assistant.yaml_files import InvalidFileError

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "kube_assistant"
PATTERNS = load_secret_patterns(ROOT / "config" / "secrets.yaml")
SETTINGS = load_llm_settings(ROOT / "config" / "llm.yaml", PATTERNS)
MESSAGES = [Message(role="user", content="Why? password: [REDACTED:password_assignment]")]      # as step 1 leaves it
KEY = "sk-" + "ant-api03-FAKEkeyBODY0001-FAKEkeyBODY_0002"        # in pieces, for the scanners
DAY = datetime(2026, 1, 5, tzinfo=UTC)


def _output(answer: str) -> LLMOutput:
    return LLMOutput(answer=answer, citations=(), cited_urls=(), commands=(), coverage="none", memory_candidates=(), incident_refs=())


def _reply(answer: str) -> Reply:
    return Reply(_output(answer).model_dump_json())


def _record(path: Path, *script) -> tuple[ScriptedTransport, LLMClient]:
    real = ScriptedTransport(script)
    recorder = RecordingTransport(real, path, PATTERNS, now=lambda: DAY)
    return real, LLMClient(SETTINGS, recorder, PATTERNS, now=real.clock.now, sleep=real.clock.sleep)


def _ask(client: LLMClient, messages=MESSAGES, schema: type[StrictModel] = LLMOutput):
    return client.complete(messages, schema, purpose="answer")


def _replay(path: Path, **change: object) -> LLMClient:
    return LLMClient(SETTINGS.model_copy(update=change), ReplayTransport(path), PATTERNS)


# --- record and replay -------------------------------------------------------------------------------------

def test_a_recorded_answer_comes_back_without_the_real_one(tmp_path: Path) -> None:
    path = tmp_path / "cassettes" / "a.jsonl"
    real, client = _record(path, Fail("connection"), _reply("It’s é."))
    assert _ask(client).output == _output("It’s é.")
    assert _ask(_replay(path)).output == _output("It’s é.") and len(real.requests) == 2
    (line,) = path.read_bytes().decode("utf-8").splitlines()               # what failed is not recorded
    saved = json.loads(line)
    assert set(saved) == {"key", "recorded_at", "request", "response"} and saved["recorded_at"] == "2026-01-05T00:00:00Z"
    assert saved["request"]["messages"] == [message.model_dump() for message in MESSAGES]
    assert set(saved["request"]) == {"provider", "model", "purpose", "reasoning_effort", "max_output_tokens", "schema_name", "schema_sha256", "messages"}
    assert b"\r" not in path.read_bytes()


def test_a_bad_answer_is_recorded_as_it_was(tmp_path: Path) -> None:
    _, client = _record(tmp_path / "a.jsonl", Reply(_output("x").model_dump_json(), finish="length"))
    with pytest.raises(LLMInvalidOutput, match="cut by the token limit"):
        _ask(client)
    with pytest.raises(LLMInvalidOutput, match="cut by the token limit"):
        _ask(_replay(tmp_path / "a.jsonl"))


@pytest.mark.parametrize("change", [{"model": "fake-2"}, {"reasoning_effort": "high"}, {"max_output_tokens": 10}])
def test_another_request_is_not_recorded(tmp_path: Path, change: dict) -> None:
    path = tmp_path / "a.jsonl"
    _ask(_record(path, _reply("x"))[1])
    with pytest.raises(NotRecorded, match="not recorded: a.jsonl"):
        _ask(_replay(path, **change))


def test_another_prompt_or_schema_is_not_recorded(tmp_path: Path) -> None:
    path = tmp_path / "a.jsonl"
    _ask(_record(path, _reply("x"))[1])
    same = MESSAGES[0].content
    for messages in ([], [Message(role="user", content=same + " ")], [Message(role="system", content=same)], MESSAGES * 2):
        with pytest.raises(NotRecorded):
            _ask(_replay(path), messages)
    with pytest.raises(NotRecorded):
        _ask(_replay(path), schema=PastedBlock)


def test_the_last_recording_of_a_request_wins(tmp_path: Path) -> None:
    path = tmp_path / "a.jsonl"
    client = _record(path, _reply("old"), _reply("new"))[1]
    _ask(client), _ask(client)
    assert _ask(_replay(path)).output.answer == "new" and len(path.read_text(encoding="utf-8").splitlines()) == 2


def test_a_secret_in_the_request_is_refused_before_it_is_sent(tmp_path: Path) -> None:
    real, client = _record(tmp_path / "a.jsonl", _reply("x"))
    with pytest.raises(RecordingRefused, match=r"secret in the request \(cloud_key\)") as error:
        _ask(client, [Message(role="user", content=f"use {KEY}")])
    assert real.requests == [] and not (tmp_path / "a.jsonl").exists() and KEY[8:] not in str(error.value)


@pytest.mark.parametrize("answer", [f"use {KEY}", "do this:\npassword: " + "FAKE-hunter2"], ids=["key", "after-a-line-break"])
def test_a_secret_in_the_response_is_refused_and_not_redacted(tmp_path: Path, answer: str) -> None:
    _, client = _record(tmp_path / "a.jsonl", _reply("fine"), _reply(answer))
    _ask(client)
    before = (tmp_path / "a.jsonl").read_bytes()
    with pytest.raises(RecordingRefused, match="secret in the response"):
        _ask(client)
    assert (tmp_path / "a.jsonl").read_bytes() == before


@pytest.mark.parametrize("change, message", [
    (lambda line: line.replace("Why?", "Who?"), "not the one that was recorded"),
    (lambda line: line[:-9], "is not a recorded call"),
    (lambda line: line.replace('"finish":"stop"', '"finish":"stop","headers":{}'), "is not a recorded call"),
])
def test_a_recording_that_was_edited_is_refused(tmp_path: Path, change, message: str) -> None:
    path = tmp_path / "a.jsonl"
    _ask(_record(path, _reply("x"))[1])
    text = path.read_text(encoding="utf-8")
    assert change(text.strip()) != text.strip()
    path.write_text(change(text.strip()) + "\n", encoding="utf-8")
    with pytest.raises(InvalidFileError, match=message):
        ReplayTransport(path)


def test_a_recording_that_is_not_there_is_a_message(tmp_path: Path) -> None:
    with pytest.raises(InvalidFileError, match="cannot be read"):
        ReplayTransport(tmp_path / "none.jsonl")


# --- the key ------------------------------------------------------------------------------------------------

class _Leaky:
    """The worst a provider's transport could do: it reads the key at each call, and its exception shows it."""

    def __init__(self, inner: ScriptedTransport, name: str) -> None:
        self.inner, self.name, self.calls = inner, name, 0

    def send(self, request, timeout):
        import os

        self.calls += 1
        key = os.environ[self.name]
        try:
            raise RuntimeError(f"POST headers={{'x-api-key': '{key}'}}")
        except RuntimeError:
            if not self.inner._script:
                raise
            return self.inner.send(request, timeout)          # its TransportError has the other as context


FAILURES = {
    "ok": [_reply("x")], "timeout": [Fail("timeout")] * 3, "connection": [Fail("connection")] * 3, "server": [Fail("status", 503)] * 3,
    "rate": [Fail("status", 429, retry_after=99)], "key": [Fail("status", 401)], "request": [Fail("status", 400)],
    "slow": [Slow(17, Fail("connection"))] * 3, "not-json": [Reply(f"your key is {KEY}")],
    "schema": [Reply(json.dumps({"answer": f"a\ntoken: {KEY}", KEY: 1}))], "length": [Reply(f'{{"answer": "{KEY}', finish="length")],
    "refusal": [Reply(f"no: {KEY}", finish="refusal")], "bug": [], "budget": [_reply("x")], "script": [Fail("connection")],
    "recorded-secret": [_reply(KEY)],
}


# A valid output with a key is the answer itself, which is of the rules layer (K13). Recording it is not.
@pytest.mark.parametrize("name, recorded", [
    (name, recorded) for name in FAILURES for recorded in (False, True) if recorded or name != "recorded-secret"])
def test_the_key_is_written_nowhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, capsys, name: str, recorded: bool,
) -> None:
    monkeypatch.setenv(SETTINGS.api_key_env, KEY)
    caplog.set_level(logging.DEBUG)
    transport = leaky = _Leaky(ScriptedTransport(FAILURES[name]), SETTINGS.api_key_env)
    if recorded:
        transport = RecordingTransport(leaky, tmp_path / "a.jsonl", PATTERNS, now=lambda: DAY)
    clock = leaky.inner.clock
    settings = SETTINGS.model_copy(update={"prices": prices(0.0, 1.0)})
    client = LLMClient(settings, transport, PATTERNS, budget=RunBudget(0.0001 if name == "budget" else 1.0), now=clock.now, sleep=clock.sleep)
    written = []
    try:
        written.append(_ask(client).trace.model_dump_json())
    except (LLMError, LLMSetupError) as error:
        written += traceback.format_exception(error)
        while error is not None:                                # also what a traceback leaves out
            written += [str(error), repr(error), error.trace.model_dump_json() if isinstance(error, LLMError) else ""]
            error = error.__cause__ or error.__context__
    assert (leaky.calls > 0) is (name != "budget")
    out = capsys.readouterr()
    written += [caplog.text, *(str(record.__dict__) for record in caplog.records), out.out, out.err]
    written += [path.read_text(encoding="utf-8") for path in tmp_path.rglob("*") if path.is_file()]
    found = "\n".join(written)
    assert found.strip() and not [KEY[at:at + 8] for at in range(len(KEY) - 7) if KEY[at:at + 8] in found]


# --- who imports what ---------------------------------------------------------------------------------------

# By the first name of the import. `httpx` and `requests` come with other packages, so an import would work.
SDKS = {"anthropic", "openai", "google", "mistralai", "cohere", "groq", "ollama", "litellm", "langchain", "boto3",
        "httpx", "httpx2", "requests", "aiohttp", "urllib3", "http", "socket", "urllib.request"}
DOWNLOADS = {"ingestion/github.py"}                             # the documentation, with urllib, and never in a turn


def _imports(source: str) -> set[str]:
    found = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            found |= {node.module, *(f"{node.module}.{alias.name}" for alias in node.names)}
    return found


def _clients(source: str) -> set[str]:
    return {name for name in _imports(source) if name.partition(".")[0] in SDKS or name in SDKS}


def _sources() -> dict[str, str]:
    return {path.relative_to(PACKAGE).as_posix(): path.read_text(encoding="utf-8") for path in PACKAGE.rglob("*.py")}


def test_only_llm_may_import_an_sdk_or_an_http_client() -> None:
    found = {name: _clients(text) for name, text in _sources().items() if not name.startswith("llm/") and name not in DOWNLOADS}
    assert len(found) > 80 and {name: clients for name, clients in found.items() if clients} == {}


@pytest.mark.parametrize("line", ["import httpx", "from anthropic import Anthropic", "from google import genai",
                                  "    import requests.adapters", "from urllib import request", "import urllib.request"])
def test_a_client_out_of_its_place_is_found(line: str) -> None:
    assert _clients(f"def f():\n    {line.strip()}\n")


def test_only_the_transport_goes_to_the_network_and_only_its_maker_reads_the_key() -> None:
    for name, text in _sources().items():
        if name.startswith("llm/"):
            assert not _clients(text) or name == "llm/openai_transport.py", name
            assert not _imports(text) & {"os", "os.environ", "os.getenv", "dotenv"} or name == "llm/provider.py", name


def test_the_package_does_not_import_the_sdk_until_a_transport_is_made() -> None:
    """It takes a second, and a replay needs none of it."""
    code = "import sys, kube_assistant.orchestrator; sys.exit('openai' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_the_other_modules_import_only_the_public_api() -> None:
    for name, text in _sources().items():
        if not name.startswith("llm/"):
            inside = {each for each in _imports(text) if each.startswith("kube_assistant.llm.")}
            assert inside <= {f"kube_assistant.llm.{public}" for public in llm.__all__}, name


def test_the_package_says_what_each_public_name_is_for() -> None:
    names = set(re.findall(r"``(\w+)``", llm.__doc__)) - {"complete", "__all__"}
    assert names == set(llm.__all__) and all(hasattr(llm, name) for name in names)
