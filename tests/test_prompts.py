"""The prompts and their loader (D69)."""

import re
from pathlib import Path

import pytest

from kube_assistant.prompts import PROMPTS, SCHEMAS, load_prompt
from kube_assistant.schemas.llm_output import LLMOutput, SummaryOutput
from kube_assistant.yaml_files import InvalidFileError

ROOT = Path(__file__).resolve().parents[1]
NAMES = sorted(path.stem for path in PROMPTS.glob("*.md") if path.stem != "README")
HEADER = "---\nname: x\npurpose: answer\nschema: LLMOutput\nstatus: ready\n---\n"


def _load(folder: Path, content: str | bytes, name: str = "x", **options):
    (folder / f"{name}.md").write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
    return load_prompt(name, folder=folder, **options)


def test_every_prompt_loads() -> None:
    assert NAMES == ["summary", "system"]
    prompts = {name: load_prompt(name, allow_draft=True) for name in NAMES}
    assert prompts["system"].schema is LLMOutput and prompts["summary"].schema is SummaryOutput
    assert {each.status for each in prompts.values()} == {"ready"}
    assert all(isinstance(each.schema, type) and not each.text.startswith("---") for each in prompts.values())
    assert len({each.sha256 for each in prompts.values()}) == len(NAMES)


def test_the_readme_lists_them_with_their_status() -> None:
    readme = (PROMPTS / "README.md").read_text(encoding="utf-8")
    rows = dict(re.findall(r"^\| \[`(\w+)\.md`\]\(\1\.md\) \|.*\| (Draft|Ready) \|$", readme, flags=re.MULTILINE))
    assert rows == {name: load_prompt(name, allow_draft=True).status.capitalize() for name in NAMES}


def test_the_hash_is_of_the_content(tmp_path: Path) -> None:
    original = _load(tmp_path, HEADER + "One.\nTwo.\n")
    # Fixed: another value means that every trace of before names a prompt that nobody can find.
    assert original.sha256 == "4506df66369f23a675fac5e181ca4a3901e7dbd80b9ac95809902da1ae4d1cf3"
    assert _load(tmp_path, HEADER + "One.\nTwo.\n") == original
    assert _load(tmp_path, (HEADER + "One.\nTwo.\n").replace("\n", "\r\n")) == original
    for changed in (HEADER + "One.\nTwo!\n", HEADER + "One.\nTwo.\n\n", HEADER.replace("answer", "judge") + "One.\nTwo.\n"):
        assert _load(tmp_path, changed).sha256 != original.sha256


def test_a_draft_is_refused(tmp_path: Path) -> None:
    draft = HEADER.replace("ready", "draft") + "One."
    with pytest.raises(InvalidFileError, match="is a draft"):
        _load(tmp_path, draft)
    assert _load(tmp_path, draft, allow_draft=True).status == "draft"
    for name in NAMES:
        if load_prompt(name, allow_draft=True).status == "draft":
            with pytest.raises(InvalidFileError, match="is a draft"):
                load_prompt(name)


def test_no_code_of_the_project_allows_a_draft() -> None:
    uses = [path.name for path in (ROOT / "src").rglob("*.py") if "allow_draft" in path.read_text(encoding="utf-8")]
    assert uses == ["prompts.py"]
    assert "environ" not in (ROOT / "src" / "kube_assistant" / "prompts.py").read_text(encoding="utf-8").replace("environment", "")


@pytest.mark.parametrize("name", ["nothing", "README", "../README", "..\\x", "x/y", "", "X", "x.md", "x\n"])
def test_an_unknown_name_is_an_error_and_never_a_path(tmp_path: Path, name: str) -> None:
    folder = tmp_path / "prompts"
    folder.mkdir()
    (tmp_path / "README.md").write_text(HEADER + "x", encoding="utf-8")
    _load(folder, HEADER + "One.")
    with pytest.raises(InvalidFileError, match=r"has no prompt .*it has x$"):
        load_prompt(name, folder=folder)


@pytest.mark.parametrize("content, reason", [
    ("One.", "must begin with a header"), ("\n" + HEADER + "One.", "must begin with a header"),
    ("---\nname: x\n", "must begin with a header"), (HEADER, "has no text"), (HEADER + " \n\n", "has no text"),
    (HEADER.replace("name: x", "name: y") + "One.", "header is of the prompt 'y'"),
    (HEADER.replace("LLMOutput", "LLMOutputs") + "One.", "unknown schema 'LLMOutputs'"),
    (HEADER.replace("answer", "chat") + "One.", "purpose"), (HEADER.replace("ready", "done") + "One.", "status"),
    (HEADER.replace("status: ready\n", "") + "One.", "status: Field required"),
    (HEADER.replace("status:", "version: 2\nstatus:") + "One.", "version"),
    ("---\nname: [x\n---\nOne.", "not valid YAML"), ("---\nx\n---\nOne.", "header is wrong"), (b"\xff\xfe", "cannot be read"),
])
def test_a_broken_prompt_is_refused(tmp_path: Path, content: str | bytes, reason: str) -> None:
    with pytest.raises(InvalidFileError, match=reason) as error:
        _load(tmp_path, content)
    assert error.value.path == tmp_path / "x.md"


def test_every_schema_is_one_of_the_project_or_plain_text() -> None:
    assert all(name == each.__name__ and (each.__module__.startswith("kube_assistant.schemas."))
               for name, each in SCHEMAS.items())
