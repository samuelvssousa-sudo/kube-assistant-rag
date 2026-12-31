"""The transport of OpenAI (docs/02-architecture.md D90 to D93): its real SDK, with an HTTP layer that answers what the
provider would. No network and no key."""

import _thread
import json
import time
from pathlib import Path

import httpx2
import pytest

from kube_assistant.llm import (
    LLMBudgetExceeded,
    LLMClient,
    LLMInvalidOutput,
    LLMRejected,
    LLMUnavailable,
    Message,
    load_llm_settings,
    make_transport,
)
from kube_assistant.llm import openai_transport as module
from kube_assistant.llm.ledger import LEDGER, Ledger, read_ledger
from kube_assistant.llm.openai_transport import OpenAITransport
from kube_assistant.llm.strict_schema import strict, strict_schema
from kube_assistant.prompts import SCHEMAS
from kube_assistant.rules import load_secret_patterns
from kube_assistant.schemas.llm_output import LLMOutput
from kube_assistant.startup_error import StartupError

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "golden" / "llm"
PATTERNS = load_secret_patterns(ROOT / "config" / "secrets.yaml")
SETTINGS = load_llm_settings(ROOT / "config" / "llm.yaml", PATTERNS)
KEY = "sk-" + "proj-FAKEkeyBODY0001FAKEkeyBODY"
MARK = "ZEBRA-text-of-the-provider"
MESSAGES = (Message(role="system", content="Answer."), Message(role="user", content="Why does my pod restart?"))
OUTPUT = LLMOutput(answer="It ran out of memory [1].", citations=("a:b:0",), cited_urls=(), commands=(), coverage="full",
                   memory_candidates=(), incident_refs=())
USAGE = {"input_tokens": 3000, "input_tokens_details": {"cached_tokens": 2000, "cache_write_tokens": 500}, "output_tokens": 300,
         "output_tokens_details": {"reasoning_tokens": 120}, "total_tokens": 3300}


def answers(text: str = OUTPUT.model_dump_json(), *, content: dict | None = None, **fields) -> httpx2.Response:
    """A response in the form of the Responses API, with what a reasoning model puts before its message."""
    part = content or {"type": "output_text", "text": text, "annotations": []}
    return httpx2.Response(200, json={
        "id": "resp_1", "object": "response", "created_at": 1, "model": "gpt-6-luna", "status": "completed", "error": None,
        "incomplete_details": None, "usage": USAGE, "output": [
            {"type": "reasoning", "id": "rs_1", "summary": []},
            {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed", "content": [part]}], **fields})


def fails(status: int, code: str | None = None, kind: str | None = None, **headers: str) -> httpx2.Response:
    return httpx2.Response(status, json={"error": {"message": MARK, "code": code, "type": kind, "param": None}}, headers=headers)


class Provider:
    """In the place of the network: gives each answer in its turn, or raises it."""

    def __init__(self, *script: httpx2.Response | Exception | float) -> None:
        self.script, self.requests = list(script), []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        step = self.script.pop(0)
        if isinstance(step, float):
            time.sleep(step)
            step = answers()
        if isinstance(step, Exception):
            raise step
        return step


@pytest.fixture
def ledger(tmp_path: Path) -> Ledger:
    return Ledger(tmp_path / LEDGER, SETTINGS.spend_limit_usd)


def call(provider: Provider, ledger: Ledger, settings=SETTINGS, waits: list[float] | None = None):
    """What the client gives, with the waits written down and not waited."""
    transport = OpenAITransport(settings, KEY, ledger, http_client=httpx2.Client(transport=httpx2.MockTransport(provider)))
    client = LLMClient(settings, transport, PATTERNS, sleep=(waits if waits is not None else []).append)
    return client.complete(MESSAGES, LLMOutput, purpose="answer")


# --- what is sent (D90, D91) --------------------------------------------------------------------------------

def test_a_whole_call(ledger: Ledger) -> None:
    provider = Provider(answers())
    found = call(provider, ledger)
    assert found.output == OUTPUT and found.trace.outcome == "ok"
    assert (found.trace.input_tokens, found.trace.cached_tokens, found.trace.cache_write_tokens, found.trace.output_tokens,
            found.trace.reasoning_tokens) == (3000, 2000, 500, 300, 120)
    assert found.trace.cost_usd == pytest.approx((500 * 0.10 + 2000 * 0.01 + 500 * 0.125 + 300 * 0.50) / 1e6)
    (line,) = read_ledger(ledger.path)
    assert line.cost_usd == found.trace.cost_usd and line.purpose == "answer" and line.answered
    (request,) = provider.requests
    assert str(request.url) == "https://api.openai.com/v1/responses" and request.headers["authorization"] == f"Bearer {KEY}"
    sent = json.loads(request.content)
    assert sent.pop("text")["format"] == {"type": "json_schema", "name": "LLMOutput", "schema": strict_schema(LLMOutput), "strict": True}
    assert sent == {"model": "gpt-6-luna", "input": [each.model_dump() for each in MESSAGES], "reasoning": {"effort": "low"},
                    "max_output_tokens": SETTINGS.max_output_tokens, "store": False}


def test_the_environment_does_not_send_the_key_to_another_address(ledger: Ledger, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.com/v1")
    provider = Provider(answers())
    call(provider, ledger)
    assert provider.requests[0].url.host == "api.openai.com"


@pytest.mark.parametrize("schema", SCHEMAS.values(), ids=SCHEMAS.keys())
def test_the_schema_is_the_golden_one(schema: type) -> None:
    """A change in what the model must return shows in the diff. To accept it, write the file again from this text."""
    text = json.dumps(strict_schema(schema), indent=2, ensure_ascii=False) + "\n"
    assert (GOLDEN / f"{schema.__name__}.schema.json").read_text(encoding="utf-8") == text


def test_the_schema_has_the_form_of_strict_mode() -> None:
    def objects(node):
        if isinstance(node, dict):
            if node.get("type") == "object":
                yield node
            for each in node.values():
                yield from objects(each)
        elif isinstance(node, list):
            for each in node:
                yield from objects(each)

    for schema in SCHEMAS.values():
        made = strict_schema(schema)
        assert made["type"] == "object" and list(objects(made))
        for each in objects(made):
            assert each["additionalProperties"] is False and each["required"] == list(each["properties"])
        assert not any(f'"{word}":' in json.dumps(made) for word in ("oneOf", "discriminator", "default", "title"))


@pytest.mark.parametrize("node, reason", [
    ({"type": "object", "properties": {"a": {"type": "string"}}}, "a field with a default"),
    ({"type": "object", "additionalProperties": {"type": "string"}}, "known fields"),
    ({"type": "object"}, "known fields"), ({"allOf": []}, "can't have `allOf`"), ({"type": "array", "prefixItems": []}, "prefixItems"),
])
def test_what_strict_mode_cannot_have_is_refused_here(node: dict, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        strict(node)


# --- each line of the table (D92) ----------------------------------------------------------------------------

@pytest.mark.parametrize("script, error, calls, waits", [
    ([httpx2.ReadTimeout(MARK)] * 3, LLMUnavailable, 3, [1, 2]),
    ([httpx2.ConnectError(MARK)] * 3, LLMUnavailable, 3, [1, 2]),
    ([httpx2.ConnectError(MARK), answers()], None, 2, [1]),
    ([fails(429, "rate_limit_exceeded", "rate_limit_error", **{"retry-after": "7"}), answers()], None, 2, [7]),
    ([fails(429, "slow_down", "rate_limit_error")] * 3, LLMUnavailable, 3, [1, 2]),
    ([fails(429, "rate_limit_exceeded", **{"retry-after": "Wed, 30 Dec 2026 10:00:00 GMT"}), answers()], None, 2, [1]),
    ([fails(429, "insufficient_quota", "insufficient_quota")], LLMBudgetExceeded, 1, []),
    ([fails(429, "credit_balance_exhausted", "insufficient_quota")], LLMBudgetExceeded, 1, []),
    ([fails(429, "project_spend_limit_exceeded")], LLMBudgetExceeded, 1, []),
    ([fails(500), fails(502), fails(503)], LLMUnavailable, 3, [1, 2]),
    ([fails(503, "server_is_overloaded", **{"retry-after": "4"}), answers()], None, 2, [4]),
    ([fails(400, "invalid_json_schema", "invalid_request_error")], LLMRejected, 1, []),
    ([fails(404, "model_not_found")], LLMRejected, 1, []),
    ([fails(401, "invalid_api_key")], LLMUnavailable, 1, []),
    ([fails(403)], LLMUnavailable, 1, []),
    ([answers(content={"type": "refusal", "refusal": MARK})], LLMRejected, 1, []),
    ([answers('{"answer": "drain it"}')], LLMInvalidOutput, 1, []),
    ([answers('{"answer": "dra', status="incomplete", incomplete_details={"reason": "max_output_tokens"})], LLMInvalidOutput, 1, []),
    ([answers(status="incomplete", incomplete_details={"reason": "content_filter"})], LLMInvalidOutput, 1, []),
    ([answers(status="failed", error={"code": "server_error", "message": MARK})], LLMInvalidOutput, 1, []),
    ([answers(usage=None)], LLMRejected, 1, []),                    # an API that changed: no other try would help
    ([httpx2.Response(200, text=MARK)], LLMRejected, 1, []),
], ids=["timeout", "connection", "connection-once", "rate", "rate-no-wait", "rate-date", "quota", "credit", "spend-limit", "5xx",
        "overloaded", "400", "404", "401", "403", "refusal", "schema", "cut", "filter", "failed", "no-usage", "no-json"])
def test_each_line_of_the_table(ledger: Ledger, script: list, error: type | None, calls: int, waits: list[float]) -> None:
    provider, waited = Provider(*script), []
    if error is None:
        assert call(provider, ledger, waits=waited).output == OUTPUT
    else:
        with pytest.raises(error) as caught:
            call(provider, ledger, waits=waited)
        said = f"{caught.value}{caught.value.trace.model_dump_json()}"
        assert MARK not in said and KEY not in said
        assert caught.value.__context__ is None and caught.value.__cause__ is None
        assert len(caught.value.trace.attempts) == calls
    assert len(provider.requests) == calls and waited == waits      # `max_retries=0`: the SDK adds none


def test_a_late_answer_is_a_timeout_of_the_whole_call(ledger: Ledger) -> None:
    """The timeout of the SDK begins again with each read."""
    settings = SETTINGS.model_copy(update={"timeout_seconds": 0.2, "total_budget_seconds": 0.2, "retries": 0})
    began = time.monotonic()
    with pytest.raises(LLMUnavailable):
        call(Provider(1.5), ledger, settings)
    assert time.monotonic() - began < 1.2
    (line,) = read_ledger(ledger.path)
    assert not line.answered and line.cost_usd > 0


def test_a_call_that_ctrl_c_interrupts_counts_as_its_most(ledger: Ledger) -> None:
    """The interruption is of the thread that waits, as the one of a terminal, and not of the one that calls. The provider
    may have billed the call, and the process is about to end with the reservation (D93)."""
    class Interrupted(Provider):
        def __call__(self, request: httpx2.Request) -> httpx2.Response:
            _thread.interrupt_main()
            return super().__call__(request)

    provider = Interrupted(0.2)
    with pytest.raises(KeyboardInterrupt):
        call(provider, ledger)
    assert len(provider.requests) == 1                      # and no other try
    (line,) = read_ledger(ledger.path)
    assert not line.answered and line.input_tokens == 0
    assert line.cost_usd > SETTINGS.max_output_tokens * SETTINGS.prices.output / 1_000_000


# --- the money (D93) ---------------------------------------------------------------------------------------------

def test_a_call_that_may_go_over_the_limit_is_not_made(tmp_path: Path) -> None:
    provider = Provider(answers(), answers())
    small = Ledger(tmp_path / LEDGER, 0.0013)                       # all of the output is 0.001, and the input the rest
    assert call(provider, small)
    with pytest.raises(LLMBudgetExceeded, match="spend limit") as caught:
        call(provider, small)
    assert len(provider.requests) == 1 and caught.value.trace.attempts == () and len(read_ledger(small.path)) == 1


@pytest.mark.parametrize("script, lines", [
    ([fails(503)] * 3, []), ([fails(400)], []),                                                 # not billed
    ([httpx2.ReadTimeout(MARK), answers()], [False, True]),                                     # nobody knows
    ([answers("no")], [True]), ([answers(content={"type": "refusal", "refusal": "no"})], [True]),
    ([answers(usage=None)], [False]),
], ids=["5xx", "400", "timeout", "invalid", "refusal", "no-usage"])
def test_what_may_have_been_billed_is_written(ledger: Ledger, script: list, lines: list[bool]) -> None:
    try:
        call(Provider(*script), ledger)
    except (LLMUnavailable, LLMRejected, LLMInvalidOutput):
        pass
    assert [each.answered for each in read_ledger(ledger.path)] == lines


def test_a_damaged_ledger_lets_no_call_out(ledger: Ledger) -> None:
    ledger.path.parent.mkdir()
    ledger.path.write_text("damaged\n", encoding="utf-8")
    provider = Provider(answers())
    with pytest.raises(LLMBudgetExceeded):
        call(provider, ledger)
    assert provider.requests == []


# --- the key ---------------------------------------------------------------------------------------------------------

@pytest.fixture
def made(monkeypatch) -> list[str]:
    """The keys that a transport was made with."""
    monkeypatch.delenv(SETTINGS.api_key_env, raising=False)
    keys: list[str] = []
    monkeypatch.setattr(module, "OpenAITransport", lambda settings, api_key, ledger: keys.append(api_key))
    return keys


@pytest.mark.parametrize("line", [f"OPENAI_API_KEY={KEY}", f'\ufeffOTHER=1\n# a note\n OPENAI_API_KEY = "{KEY}" \n'])
def test_the_key_comes_from_its_file_and_stays_out_of_the_environment(tmp_path: Path, made: list, line: str) -> None:
    import os
    (tmp_path / "chaves.env").write_text(line, encoding="utf-8")
    make_transport(tmp_path, SETTINGS)
    assert made == [KEY] and SETTINGS.api_key_env not in os.environ


def test_the_environment_comes_first(tmp_path: Path, made: list, monkeypatch) -> None:
    (tmp_path / "chaves.env").write_text("OPENAI_API_KEY=old", encoding="utf-8")
    monkeypatch.setenv(SETTINGS.api_key_env, KEY)
    make_transport(tmp_path, SETTINGS)
    assert made == [KEY]


@pytest.mark.parametrize("content, reason", [
    (None, "is missing"), ("OPENAI_API_KEY=\n", "is missing"), ("OTHER=x\n", "is missing"),
    ("OPENAI_API_KEY=ZEBRA one\n", "is not a key"), ("OPENAI_API_KEY=ZEBRA\u00e9\n", "is not a key"), (b"\xff\xfe\x00", "cannot be read"),
])
def test_without_a_key_it_does_not_start(tmp_path: Path, made: list, content: str | bytes | None, reason: str) -> None:
    if content is not None:
        (tmp_path / "chaves.env").write_bytes(content if isinstance(content, bytes) else content.encode())
    with pytest.raises(StartupError, match=reason) as error:
        make_transport(tmp_path, SETTINGS)
    assert made == [] and "ZEBRA" not in str(error.value) and "\n" not in str(error.value) and error.value.__context__ is None


def test_a_damaged_ledger_or_the_fake_provider_does_not_start(tmp_path: Path, made: list) -> None:
    (tmp_path / "chaves.env").write_text(f"OPENAI_API_KEY={KEY}", encoding="utf-8")
    with pytest.raises(StartupError, match="'fake' has no transport"):
        make_transport(tmp_path, SETTINGS.model_copy(update={"provider": "fake"}))
    (tmp_path / "data").mkdir()
    (tmp_path / LEDGER).write_text("damaged\n", encoding="utf-8")
    with pytest.raises(StartupError, match="data/llm_spend.jsonl: line 1 is not a call"):
        make_transport(tmp_path, SETTINGS)
    assert made == []
