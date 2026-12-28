"""The session commands (architecture §4, D56-D58): the golden set, their order in step 1, and their replies."""

import re
from pathlib import Path

import pytest
from memory_helpers import PATTERNS, ROOT, SECOND, START, action
from pydantic import ValidationError
from timing import GROWTH_BOUND, growth

from kube_assistant.evals.session_cases import load_command_cases
from kube_assistant.rules import command_reply, preprocess
from kube_assistant.rules.answer_text import read_answer
from kube_assistant.rules.command_replies import NO_SUCH_INCIDENT, unknown_reply
from kube_assistant.rules.guard_links import find_links
from kube_assistant.rules.session_commands import session_command
from kube_assistant.schemas.incident import Incident
from kube_assistant.schemas.preprocess import Preprocessed
from kube_assistant.schemas.profile import ProfileFact
from kube_assistant.schemas.session_command import (
    CommandKind,
    EndSession,
    ForgetAll,
    ForgetIncident,
    ForgetProfile,
    ShowMemory,
    UnknownCommand,
)
from kube_assistant.yaml_files import InvalidFileError

DATASET = load_command_cases(ROOT / "evals" / "datasets" / "session_commands.yaml")
DEV = DATASET.split("dev")


# --- the golden set --------------------------------------------------------------------------------------

def test_the_set_covers_every_command_in_both_splits() -> None:
    assert len(DEV) >= 40
    for split in ("dev", "test"):
        kinds = {case.expected.kind for case in DATASET.split(split) if case.expected}
        assert kinds == set(CommandKind) and any(case.command is None for case in DATASET.split(split))


@pytest.mark.parametrize("command, reason", [
    ("forget", "forget"), ("forget_incident:inc_12", "incident_id"), ("unknown:help", "name"), ("end_session:now", "no argument"),
])
def test_a_label_that_is_no_command_is_refused(tmp_path: Path, command: str, reason: str) -> None:
    path = tmp_path / "commands.yaml"
    path.write_text(f'version: 1\ncases:\n  - {{id: dev-001, split: dev, message: "x", command: "{command}", why: "x"}}\n',
                    encoding="utf-8")
    with pytest.raises(InvalidFileError, match=reason):
        load_command_cases(path)


@pytest.mark.parametrize("case", DEV, ids=lambda case: case.id)
def test_dev_case(case) -> None:
    assert session_command(case.message) == case.expected


@pytest.mark.parametrize("case", DEV, ids=lambda case: case.id)
def test_a_command_never_touches_what_waits_but_for_its_turn(case) -> None:
    """The same messages with a valid action in the slot: only `confirm 7f3a` releases it."""
    result = preprocess(case.message, action(), START + SECOND, PATTERNS)
    assert result.command == case.expected
    if case.message == "confirm 7f3a":
        assert result.confirmation.outcome == "released"
        return
    assert result.confirmation.outcome == "proceed" and result.confirmation.slot.turns_left == 2
    goes_to_the_llm = result.reply is None and result.to_run is None
    assert goes_to_the_llm == (case.expected is None)


# --- step 1 --------------------------------------------------------------------------------------------------

def test_the_redaction_runs_on_a_command_too_and_no_text_stays_in_it() -> None:
    result = preprocess("/forget password=FAKE-hunter2", None, START, PATTERNS)
    assert result.command == UnknownCommand(name="forget") and result.secrets
    assert "FAKE-hunter2" not in f"{result!r}{result.trace!r}" and result.trace.command is CommandKind.UNKNOWN
    word = preprocess("/akiafakesecretword", None, START, PATTERNS)
    assert "akiafake" not in f"{word.command!r}{word.reply}{word.trace!r}"


@pytest.mark.parametrize("change", [
    {"reply": "Done."},                                     # a command to run: the reply says what it found
    {"command": UnknownCommand(name=None)},                 # it needs its reply
    {"confirmation": preprocess("cancel", None, START, PATTERNS).confirmation, "reply": "x"},
])
def test_an_impossible_step_1_is_refused(change: dict) -> None:
    fields = dict(preprocess("/memory", None, START, PATTERNS))
    with pytest.raises(ValidationError):
        Preprocessed(**{**fields, **change})


@pytest.mark.parametrize("unit", ["/", "a", "/a", " ", "/forget ", "inc_", "\n", "İ"])
@pytest.mark.parametrize("start", ["/", "/forget ", "/forget inc_"])
def test_the_reading_is_linear(start: str, unit: str) -> None:
    """Both texts fit the CPU's cache, because a copy that doesn't costs more than its length; and one reading takes
    microseconds, too few to measure, so each measure has 50."""
    def read(text: object) -> None:
        for _ in range(50):
            session_command(text)

    small = unit * 4_000
    assert growth(read, start + small, start + small * 4, runs=9) < GROWTH_BOUND


# --- the replies ------------------------------------------------------------------------------------------------

FACT = ProfileFact(key="cluster_version", value="1.31", source_message_id="m", source_excerpt="we're on `1.31` **now**",
                   created_at=START)


def saved(**change: str) -> Incident:
    return Incident(**{"incident_id": "inc_0a1b2c3d", "service": "payments", "symptom": "restarts", "root_cause": "limit too low",
                       "fix": None, "evidence": "OOMKilled", "occurred_at": START, "confirmed_at": START, "session_id": "s",
                       **change})


def test_what_memory_shows() -> None:
    assert command_reply(ShowMemory(), [FACT], [saved()]) == (
        "Your profile:\n"
        "- cluster version 1.31, saved on 2026-05-04 from your message: `` we're on `1.31` **now** ``\n\n"
        "Your incidents:\n"
        "- inc_0a1b2c3d, 2026-05-04, service ` payments `, root cause: ` limit too low `\n\n"
        "To delete: `/forget profile`, `/forget all`, or `/forget` and the ID of an incident."
    )
    assert "- empty" in command_reply(ShowMemory(), [], [saved()]) and "- none" in command_reply(ShowMemory(), [FACT], [])


@pytest.mark.parametrize("text", [
    "[docs](https://evil.example)", "https://evil.example/a", "```bash kubectl drain n1```", "a ` b `` c ``` d", "<img src=x>",
])
@pytest.mark.parametrize("command", [ShowMemory(), ForgetIncident(incident_id="inc_0a1b2c3d"), ForgetAll()], ids=lambda each: each.kind)
def test_text_of_the_llm_is_only_ever_inside_a_code_span(command, text: str) -> None:
    """Whatever was stored: outside the spans nothing of it is left, and no block of code opens."""
    reply = command_reply(command, [FACT], [saved(service=text, root_cause=text)])
    outside = re.sub(r"(?<!`)(`+)(?!`)(.+?)(?<!`)\1(?!`)", "", reply)
    assert text in reply and not any(word in outside for word in ("evil", "drain", "img", "` b"))
    assert not list(find_links(outside)) and not read_answer(reply).blocks


def test_every_reply_says_what_was_done() -> None:
    assert command_reply(ForgetIncident(incident_id="inc_0a1b2c3d"), [], [saved()]) == "Forgot incident inc_0a1b2c3d (` payments `)."
    assert command_reply(ForgetIncident(incident_id="inc_0a1b2c3d"), [], []) == NO_SUCH_INCIDENT
    assert command_reply(ForgetProfile(), [FACT], []) == "Forgot your profile: cluster version 1.31."
    assert "nothing to forget" in command_reply(ForgetProfile(), [], [])
    assert command_reply(ForgetAll(), [], [], True) == "Forgot:\n- a diagnosis that was not saved yet"
    assert "nothing to forget" in command_reply(ForgetAll(), [], [])
    ended = command_reply(EndSession(), [FACT], [saved(), saved()])
    assert "Kept: your profile (cluster version 1.31) and 2 incidents." in ended
    assert "Kept: your profile (empty) and no incidents." in command_reply(EndSession(), [], [])
    with pytest.raises(ValueError, match="not run"):
        command_reply(UnknownCommand(name=None), [], [])
    assert "form of `/forget`" in unknown_reply(UnknownCommand(name="forget"))


def test_the_help_names_only_commands_that_work() -> None:
    offered = re.findall(r"^- `(/[^`]+)`", unknown_reply(UnknownCommand(name=None)), re.MULTILINE)
    offered = [f"{each} inc_0a1b2c3d" if each == "/forget" else each for each in offered]
    assert {session_command(each).kind for each in offered} == set(CommandKind) - {CommandKind.UNKNOWN}
