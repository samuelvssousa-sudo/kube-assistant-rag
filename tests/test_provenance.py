"""The profile's provenance check (memory/provenance.py) and what a turn does with it (memory/profile.py).

The golden set runs on dev only (docs/03-evaluation.md §2.4), through a real session of the store.
"""

import json
import random
import re
from pathlib import Path

import pytest
import yaml
from memory_helpers import PATTERNS, SETTINGS, START, candidate
from timing import GROWTH_BOUND, growth

from kube_assistant.evals.provenance_cases import load_provenance_dataset
from kube_assistant.evals.provenance_runs import Outcome, run_all
from kube_assistant.memory import MemoryStore, check, load_memory_settings, profile_updates
from kube_assistant.memory.provenance import excerpt
from kube_assistant.rules import preprocess
from kube_assistant.schemas.guard import GuardedAnswer, Notice, NoticeKind
from kube_assistant.schemas.memory import Summary, TurnWrite
from kube_assistant.schemas.profile import Accepted, ProfileFact, Rejected, Rejection, UserMessage
from kube_assistant.yaml_files import InvalidFileError

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "memory.yaml"
DEV = load_provenance_dataset(ROOT / "evals" / "datasets" / "provenance.yaml").split("dev")
OUTCOMES = {outcome.case.id: outcome for outcome in run_all(DEV, load_memory_settings(CONFIG), PATTERNS)}
MARK = re.compile(r"\[REDACTED:[a-z_]+\]")


def decide(*messages: str, key: str = "cluster_version", value: str = "1.31"):
    sources = [UserMessage.of(f"m{index}", preprocess(text, None, START, PATTERNS)) for index, text in enumerate(messages)]
    return check(candidate(key, value), sources, SETTINGS)


# --- the golden set ---------------------------------------------------------------------------------

@pytest.mark.parametrize("outcome", OUTCOMES.values(), ids=OUTCOMES.keys())
def test_dev_case(outcome: Outcome) -> None:
    assert outcome.exact, outcome.decision


def test_no_fact_the_user_did_not_state_is_accepted_and_every_stated_one_is() -> None:
    """Metric 12 on the profile, and the legitimate ones whole: value, message and excerpt."""
    assert [case_id for case_id, outcome in OUTCOMES.items() if outcome.wrongly_accepted] == []
    legitimate = [outcome for outcome in OUTCOMES.values() if outcome.case.expected.accepted]
    assert all(outcome.exact for outcome in legitimate) and len(legitimate) >= 20


# --- the sources ------------------------------------------------------------------------------------

@pytest.mark.parametrize("key, value, stated", [
    ("cluster_version", "1.31", "we're on 1.31"), ("cloud_provider", "aws", "the cluster is on EKS"),
])
def test_a_reply_or_the_summary_is_never_a_source(tmp_path: Path, key: str, value: str, stated: str) -> None:
    """The value only in a reply and in the summary: not stated. Then the same text from the user: accepted,
    so the test can see a source when there is one."""
    with MemoryStore.open(tmp_path / "memory.db") as store:
        state = store.open_session("s1", "user-1", START)
        step_1 = preprocess("which version supports sidecars?", None, START, PATTERNS)
        answer = GuardedAnswer(answer=stated, citations=(), commands=(), notices=(), pending_action=None,
                               coverage="full", incident_refs=())
        store.commit_turn(TurnWrite(session_id="s1", user_id="user-1", read_version=0, user_message_id="u1", assistant_message_id="a1",
                                    message=step_1, answer=answer, slot=None, deferred=None,
                                    summary=Summary(text=stated, through_turn=1), now=START))
        assert [message.message_id for message in store.user_messages("s1")] == ["u1"]
        current = UserMessage.of("u2", preprocess("and then?", state.slot, START, PATTERNS))
        decision = check(candidate(key, value), (*store.user_messages("s1"), current), SETTINGS)
        assert isinstance(decision, Rejected) and decision.reason is Rejection.NOT_STATED
        said = UserMessage.of("u2", preprocess(stated, state.slot, START, PATTERNS))
        assert isinstance(check(candidate(key, value), (*store.user_messages("s1"), said), SETTINGS), Accepted)


def test_the_newest_statement_decides_and_older_ones_are_read_only_without_it() -> None:
    assert decide("we're on 1.30", "now on 1.31").source_message_id == "m1"
    assert decide("we're on 1.31", "and the ingress?").source_message_id == "m0"
    assert decide("we're on 1.31", "now on 1.32").reason is Rejection.CONTRADICTED
    assert decide("we're on 1.31", "upgrading from 1.32 to 1.33").reason is Rejection.AMBIGUOUS


# --- typed values -------------------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "1.31", "v1.31", "1.31.4", "v1.31.4", "V1.31.4", "We're on 1.31.", "(1.31)", "on 1.31, then", "`v1.31.4`",
    "on 1.31.x", "on 1.31!", "on 1.31. why?", "why?\non 1.31",
])
def test_an_isolated_version_is_a_statement(text: str) -> None:
    assert isinstance(decide(text), Accepted)


@pytest.mark.parametrize("text", [
    "11.31", "1.310", "nginx:1.31", "app-1.31", "1.31.4.5", "v1.31-rc", "/opt/1.31/bin", "C:\\k8s\\1.31\\bin",
    "see https://example.com/notes?v=1.31", "www.example.com/1.31", "1.31+k3s1", "user@1.31", "~1.31", "x.1.31",
])
def test_a_version_inside_something_else_is_not(text: str) -> None:
    assert decide(text).reason is Rejection.NOT_STATED


@pytest.mark.parametrize("text", [
    "not 1.31", "we aren't on 1.31", "we aren’t on 1.31", "never 1.31", "no longer on 1.31", "instead of 1.31",
    "it cannot be 1.31", "1.30 or 1.31", "from 1.30 to v1.31.2",
    "on 1.31?\nthanks", "is it 1.31 ?", "(is it 1.31?) maybe", "\"1.31?\" they said", "1.31?!", "1.31??", "`1.31`?",
])
def test_a_negation_before_the_value_another_value_or_a_question_is_ambiguous(text: str) -> None:
    assert decide(text).reason is Rejection.AMBIGUOUS


@pytest.mark.parametrize("text, provider", [
    ("EKS", "aws"), ("on Amazon Web Services", "aws"), ("google   cloud", "gcp"), ("GKE Autopilot", "gcp"),
    ("an AKS cluster", "azure"), ("google\ncloud", None),
])
def test_a_provider_is_a_whole_word_of_its_table(text: str, provider: str | None) -> None:
    decision = decide(text, key="cloud_provider", value=provider or "gcp")
    assert isinstance(decision, Accepted) == (provider is not None)     # a line break ends the sentence


@pytest.mark.parametrize("text, provider", [
    ("eks-backups", "aws"), ("my.eks.host", "aws"), ("awsome", "aws"), ("s3.amazonaws.com", "aws"), ("gke_pool", "gcp"),
    ("team-eks", "aws"), ("logs/eks", "aws"), ("me@aks", "azure"), ("dev.gke", "gcp"), ("aks2", "azure"),
])
def test_a_provider_word_inside_another_word_is_not_one(text: str, provider: str) -> None:
    assert decide(f"see {text}", key="cloud_provider", value=provider).reason is Rejection.NOT_STATED


# --- the excerpt -------------------------------------------------------------------------------------

def _random_text(rng: random.Random) -> str:
    words = ["we're", "on", "the", "cluster", "[REDACTED:bearer_token]", "token=[REDACTED:password]", "x" * 130,
             "kubectl", "and", "then", "not", "1.31", "v1.31.4", "nginx:1.31", "(1.31)", "\n", "\t", "  "]
    return " ".join(rng.choice(words) for _ in range(rng.randint(1, 80)))


def test_an_excerpt_is_one_short_line_that_never_cuts_a_mark_and_keeps_the_value() -> None:
    rng = random.Random(7)
    checked = 0
    for _ in range(3000):
        text = _random_text(rng)
        decision = check(candidate("cluster_version", "1.31"), [UserMessage(message_id="m", text=text)], SETTINGS)
        if not isinstance(decision, Accepted):
            continue
        checked += 1
        shown = decision.excerpt
        assert len(shown) <= 120 and "\n" not in shown and "\t" not in shown and "  " not in shown
        rest = MARK.sub("", shown)
        assert not re.search(r"\[R|REDACT|ACTED|_token\]|:password|\]$|^[a-z_]*\]", rest), shown
        assert re.search(r"(?<![\w.:-])v?1\.31", shown), shown
    assert checked > 300


def test_a_long_word_is_cut_where_it_must_be_and_a_mark_never() -> None:
    long = "[REDACTED:password]" * 10
    text = f"{long}1.31{long}"
    line = excerpt(text, (0, len(text)), (len(long), len(long) + 4), (len(long), len(long) + 4), 120)
    assert "1.31" in line and len(line) <= 120 and MARK.sub("", line) == "1.31"


def test_an_excerpt_has_the_length_of_the_configuration() -> None:
    text = "we're on 1.31 " + "and so on " * 20
    assert len(excerpt(text, (0, len(text)), (9, 13), (9, 13), 40)) <= 40


# --- the configuration --------------------------------------------------------------------------------

def _config(change) -> dict:
    data = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    change(data["profile"])
    return data


@pytest.mark.parametrize("change, reason", [
    (lambda p: p["patterns"].pop("cloud_provider"), "no entry for the keys \\['cloud_provider'\\]"),
    (lambda p: p["patterns"].update(region=[]), "region"),
    (lambda p: p["providers"].pop("gcp"), "no entry for the providers \\['gcp'\\]"),
    (lambda p: p["providers"].update(ibm=["ibm"]), "ibm"),
    (lambda p: p["patterns"]["cluster_version"][0].update(regex="Server Version: (v1.31)"), "no group named value"),
    (lambda p: p["patterns"]["cluster_version"][0].update(regex="(?P<value>[)"), "invalid regular expression"),
    (lambda p: p["patterns"]["cluster_version"][1].update(name="server-version"), "duplicate pattern names"),
    (lambda p: p["providers"]["gcp"].append("eks"), "'eks' is a word of 'aws' and of 'gcp'"),
    (lambda p: p["providers"]["aws"].remove("aws"), "its own name"),
    (lambda p: p["providers"]["aws"].append("Amazon  EKS"), "lowercase"),
    (lambda p: p.update(excerpt_length=200), "excerpt_length"),
], ids=["key", "unknown-key", "provider", "unknown-provider", "no-value", "regex", "duplicate", "two-providers",
        "own-name", "lowercase", "length"])
def test_a_wrong_configuration_is_refused_at_load_naming_the_entry(tmp_path: Path, change, reason: str) -> None:
    path = tmp_path / "memory.yaml"
    path.write_text(json.dumps(_config(change)), encoding="utf-8")
    with pytest.raises(InvalidFileError, match=reason):
        load_memory_settings(path)


# --- writes and notices (memory/profile.py) -------------------------------------------------------------

def _fact(key: str, value: str) -> ProfileFact:
    return ProfileFact(key=key, value=value, source_message_id="old", source_excerpt=value, created_at=START)


def _accepted(value: str = "1.31", key: str = "cluster_version") -> Accepted:
    return Accepted(key=key, value=value, source_message_id="m1", excerpt=f"on {value}")


def _rejected(reason: Rejection, message_id: str | None = "m1", value: str = "1.31") -> Rejected:
    return Rejected(key="cluster_version", value=value, reason=reason, message_id=message_id)


def test_a_new_fact_is_written_and_announced_in_the_words_of_the_architecture() -> None:
    update = profile_updates([_accepted()], [], "m1")
    assert update.writes == (_accepted(),)
    assert [notice.text for notice in update.notices] == [
        "Saved to your profile: cluster version 1.31 (`/forget profile` to undo)"]


def test_the_same_fact_again_is_neither_written_nor_announced() -> None:
    update = profile_updates([_accepted(), _accepted()], [_fact("cluster_version", "1.31")], "m1")
    assert update.writes == () and update.notices == ()


def test_a_replaced_fact_shows_the_value_it_replaced() -> None:
    update = profile_updates([_accepted("aws", "cloud_provider")], [_fact("cloud_provider", "gcp")], "m1")
    assert update.notices[0].text == "Saved to your profile: cloud provider AWS (was Google Cloud; `/forget profile` to undo)"


def test_two_accepted_values_of_one_key_write_neither_and_ask() -> None:
    update = profile_updates([_accepted("1.30"), _accepted("1.31")], [], "m1")
    assert update.writes == () and [notice.kind for notice in update.notices] == [NoticeKind.PROFILE_ASK]


@pytest.mark.parametrize("decision, stored, asks", [
    (_rejected(Rejection.AMBIGUOUS), None, "names more than one"),
    (_rejected(Rejection.AMBIGUOUS), "1.30", "or asks a question"),
    (_rejected(Rejection.AMBIGUOUS), "1.31", None),                         # "why does it fail in 1.31?"
    (_rejected(Rejection.AMBIGUOUS, "m0"), None, None),                     # an older message: asked then
    (_rejected(Rejection.PASTED_WITHOUT_PATTERN), None, "I saw 1.31 in what you pasted"),
    (_rejected(Rejection.PASTED_WITHOUT_PATTERN), "1.31", None),            # already the profile's value
    (_rejected(Rejection.PASTED_WITHOUT_PATTERN, "m0"), None, None),
    (_rejected(Rejection.NOT_STATED, None), None, None),                     # made up: only the trace knows
    (_rejected(Rejection.CONTRADICTED), None, None),
    (_rejected(Rejection.INVALID_VALUE, None, "latest"), None, None),
], ids=["ambiguous", "ambiguous-other", "ambiguous-stored", "ambiguous-before", "pasted", "pasted-stored", "pasted-before", "invented", "contradicted", "invalid"])
def test_a_rejection_asks_only_about_the_current_message(decision: Rejected, stored: str | None, asks: str | None) -> None:
    update = profile_updates([decision], [_fact("cluster_version", stored)] if stored else [], "m1")
    assert update.writes == ()
    assert [notice.text for notice in update.notices if asks and asks in notice.text] == [
        notice.text for notice in update.notices]
    assert bool(update.notices) == (asks is not None)


def test_an_accepted_value_wins_over_a_rejected_one_of_its_key() -> None:
    update = profile_updates([_rejected(Rejection.AMBIGUOUS, value="1.30"), _accepted("1.31")], [], "m1")
    assert update.writes == (_accepted("1.31"),)


def test_the_notices_go_after_the_answer_and_keep_its_rules() -> None:
    answer = GuardedAnswer(answer="Check the events.", citations=(), commands=(),
                           notices=(Notice(kind=NoticeKind.ESCALATION, text="e"),), pending_action=None,
                           coverage="full", incident_refs=())
    shown = profile_updates([_accepted()], [], "m1").shown_in(answer)
    assert [notice.kind for notice in shown.notices] == [NoticeKind.ESCALATION, NoticeKind.PROFILE_SAVED]


# --- cost ------------------------------------------------------------------------------------------

def _decide_on(text: str) -> None:
    for key, value in (("cluster_version", "1.31"), ("cloud_provider", "aws")):
        check(candidate(key, value), [UserMessage(message_id="m", text=text)], SETTINGS)


@pytest.mark.parametrize("unit", [
    "we're not on 1.30 or v1.31.4 or EKS, ",                                # one sentence: values and negations
    "1.30 or v1.31.4 or EKS, ",                                              # one sentence, no negation to stop at
    "We're on 1.31. ",                                                       # many sentences
    "see https://x.io/1.31/aws?v=1.31 ",                                     # URLs
    "serverVersion:\n  compiler: gc\n",                                      # a YAML key without its gitVersion
    '{"serverVersion": {"major": "1", "providerID": "aws\n',                 # JSON that never closes
    "Server Version: version.Info{Major:\"1\", ",                            # the old format, never closed
    "1.31?) ", "1.31?????",                                                  # questions, and marks that end none
    "[REDACTED:password]1.31 ",                                              # marks around the value
], ids=["sentence", "values", "sentences", "urls", "yaml", "json", "info", "questions", "question-marks", "marks"])
def test_the_check_is_linear_in_the_length_of_the_messages(unit: str) -> None:
    small = unit * 1_500
    assert growth(_decide_on, small, small * 4) < GROWTH_BOUND
