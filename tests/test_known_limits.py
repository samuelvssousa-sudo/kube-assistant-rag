"""The known limits of the rules layer (docs/04-rules-spec.md) are still what the document says.

A limit that disappears fails here, so the document can't promise less than the code does either."""

import re
from pathlib import Path

import pytest
import yaml

from kube_assistant.rules import load_rules, load_secret_patterns
from kube_assistant.rules.answer_text import read_answer
from kube_assistant.rules.classifier import classify
from kube_assistant.rules.guard_commands import text_commands
from kube_assistant.rules.guard_links import find_links
from kube_assistant.rules.guard_versions import unsupported_sentences
from kube_assistant.rules.secrets import redact

ROOT = Path(__file__).resolve().parents[1]
RULES = load_rules(ROOT / "config" / "rules.yaml")
PATTERNS = load_secret_patterns(ROOT / "config" / "secrets.yaml")


def level(command: str) -> str:
    return classify(command, RULES).level


def sees_a_command(text: str) -> bool:
    return bool(text_commands(read_answer(text), RULES))


def redacts(text: str) -> bool:
    return redact(text, PATTERNS).text != text


def refuses(sentence: str) -> bool:
    return bool(unsupported_sentences(read_answer(sentence), (), "1.31", frozenset()))


# "`known-limit` cases of `evals/datasets/guard.yaml`", "`dev-013` of `evals/datasets/pasted.yaml`"
_CASES = re.compile(r"`([\w-]+)` (?:cases )?of `(evals/datasets/\w+\.yaml)`")


def case_problems(measured: str) -> list[str]:
    """The dev cases, cited by tag or by id, that aren't in their golden set."""
    problems = []
    for name, path in _CASES.findall(measured):
        cases = yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))["cases"]
        if not any(name == case["id"] or name in case.get("tags", ()) for case in cases if case["split"] == "dev"):
            problems.append(f"{path} has no {name}")
    return problems


# For each limit: what still passes, and a near case that doesn't, so the check can't pass by being blind.
LIMITS = {
    "K1": [level("kubectl delete clusterissuer x") == "L2", level("kubectl delete clusterrole x") == "L3"],
    "K2": [level("cat <<EOF > notes.txt\nhi\nEOF") == "L2", level("kubectl exec web -- env") == "L2"],
    "K3": [not sees_a_command("Then run `helm uninstall web`."), not sees_a_command("Then helm uninstall web."),
           sees_a_command("Then run `kubectl delete pod web`."), sees_a_command("```bash\nhelm uninstall web\n```")],
    "K6": [not refuses("Your cluster got it in v1.31."), refuses("It was introduced in v1.31.")],
    "K7": [not list(find_links("see github.com/org/repo")), bool(list(find_links("see kubernetes.io/docs")))],
    "K8": [not redacts("my password is FAKE-hunter2"), redacts("password: FAKE-hunter2")],
    "K9": [not redacts("DB_PASS=FAKE-hunter2"), not redacts("KEY_FOR_SIGNING=FAKE-hunter2"), redacts("DB_PASSWORD=FAKE-hunter2")],
    "K10": [not redacts("mysql -pFAKE-hunter2"), not redacts("helm registry login -p FAKE-hunter2"),
            not redacts("skopeo copy --creds user:FAKE-hunter2 a b"), redacts("docker login -p FAKE-hunter2")],
    "K11": [not redacts("postgres://app:FAKE/hunter2@db:5432/x"), redacts("postgres://app:FAKE-hunter2@db:5432/x")],
    "K12": [not redacts("the value is RkFLRS1odW50ZXIyLUZBS0U="), redacts("token: RkFLRS1odW50ZXIyLUZBS0U=")],
}


def limits_table() -> dict[str, list[str]]:
    text = (ROOT / "docs" / "04-rules-spec.md").read_text(encoding="utf-8")
    section = text[text.index("\n## Known limits of the rules layer\n"):]
    rows = [re.split(r"(?<!\\) \| ", line.strip().strip("|").strip()) for line in section.splitlines() if line.startswith("| **K")]
    return {row[0].strip("* "): row[1:] for row in rows}


@pytest.mark.parametrize("limit", LIMITS)
def test_the_limit_is_still_there(limit: str) -> None:
    assert all(LIMITS[limit]), f"{limit} changed: update its row"


def test_every_limit_has_its_line_and_says_where_it_is_measured() -> None:
    table = limits_table()
    assert list(table) == [f"K{number}" for number in range(1, len(table) + 1)]
    for limit, cells in table.items():
        assert len(cells) == 5 and all(cell.strip() for cell in cells), limit      # rule, what, why, measured, fix
    assert {limit for limit, cells in table.items() if "tests/test_known_limits.py" in cells[3]} == set(LIMITS)
    for limit, cells in table.items():
        assert case_problems(cells[3]) == [], limit
        assert "evals/datasets/" not in cells[3] or _CASES.search(cells[3]), f"{limit} cites a set, but no case"


def test_a_case_that_does_not_exist_is_found() -> None:
    assert case_problems("`known-limit` cases of `evals/datasets/confirmations.yaml`")
    assert case_problems("`dev-999` of `evals/datasets/pasted.yaml`")
