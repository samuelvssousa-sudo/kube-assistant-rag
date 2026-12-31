"""The incidents of a turn (memory/incidents.py): the check, the slot, and what a later turn loads.

The golden set runs on dev only (docs/03-evaluation.md §2.4), through a real session of the store.
"""

import random
from datetime import timedelta
from pathlib import Path

import pytest
from memory_helpers import PATTERNS, RULES, START, action, answer, incident
from timing import GROWTH_BOUND, growth

from kube_assistant.evals.incident_cases import load_incident_dataset
from kube_assistant.evals.incident_runs import Outcome, run_all
from kube_assistant.memory import check_incident, incident_updates
from kube_assistant.memory.incidents import referred_incidents, relevant_incidents
from kube_assistant.rules import incident_confirmation, preprocess
from kube_assistant.rules.answer_text import read_answer
from kube_assistant.rules.classifier import classify
from kube_assistant.rules.confirmation import offer, on_message
from kube_assistant.rules.guard_commands import text_commands
from kube_assistant.rules.guard_notices import reply
from kube_assistant.schemas.guard import NoticeKind, PendingIncident
from kube_assistant.schemas.incident import Incident, IncidentDraft, IncidentRejection, RejectedIncident
from kube_assistant.schemas.memory import Turn
from kube_assistant.schemas.profile import UserMessage
from kube_assistant.schemas.risk import RiskLevel

ROOT = Path(__file__).resolve().parents[1]
DEV = load_incident_dataset(ROOT / "evals" / "datasets" / "incidents.yaml").split("dev")
OUTCOMES = {outcome.case.id: outcome for outcome in run_all(DEV, RULES, PATTERNS)}


def decide(*messages: str, **fields):
    sources = [UserMessage.of(f"m{index}", preprocess(text, None, START, PATTERNS)) for index, text in enumerate(messages)]
    return check_incident(incident(**fields), sources, RULES, START)


def draft(service: str = "payments-api", root_cause: str = "memory limit too low", evidence: str = "OOMKilled",
          fix: str | None = None) -> IncidentDraft:
    return IncidentDraft(service=service, symptom="restarts", root_cause=root_cause, fix=fix, evidence=evidence,
                         occurred_at=START)


def pending(of: IncidentDraft | None = None, token: str = "7f3a") -> PendingIncident:
    return PendingIncident(action_id=f"act-{token}", type="save_incident", incident=of or draft(),
                           incident_id="inc_00000001", token=token, created_at=START, turns_left=3)


def saved(number: int, service: str = "payments-api", session: str = "old", **fields) -> Incident:
    return Incident(**{**dict(draft(service, **fields)), "incident_id": f"inc_{number:04}", "session_id": session,
                       "confirmed_at": START + timedelta(days=number)})


# --- the golden set ---------------------------------------------------------------------------------

@pytest.mark.parametrize("outcome", OUTCOMES.values(), ids=OUTCOMES.keys())
def test_dev_case(outcome: Outcome) -> None:
    assert outcome.exact, outcome.decision


def test_no_incident_the_user_did_not_show_is_offered() -> None:
    """Metric 12 on the incidents."""
    assert [case_id for case_id, outcome in OUTCOMES.items() if outcome.invented] == []


# --- the check ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("text, named", [
    ("payments-api", True), ("PAYMENTS-API is down", True), ("deployment/payments-api", True), ("(payments-api)", True),
    ("payments-api.shop.svc.cluster.local", True), ("payments-api-7d4b9c6f5d-x2x9q", True), ("payments-api-0", True),
    ("payments-api-x2x9q", True), ("payments-api:8080", True), ("payments-api.", True),
    ("payments", False), ("payments-api-v2", False), ("payments-api-cache", False), ("my-payments-api", False),
    ("payments-api_old", False), ("payments-apis", False), ("eu.payments-api", False), ("payments api", False),
])
def test_how_a_service_is_named(text: str, named: bool) -> None:
    """The same reading when an incident is checked and when a later message is matched (UC6)."""
    decision = decide(f"{text} was OOMKilled")
    assert isinstance(decision, IncidentDraft) == named
    others = [saved(9, "other"), saved(1)]
    assert (relevant_incidents(others, f"{text} again") == (others[1],)) == named


@pytest.mark.parametrize("field", ["service", "root_cause", "fix", "evidence"])
@pytest.mark.parametrize("command", ["kubectl delete pod web", "`kubectl drain node-1`", "k delete ns prod"])
def test_no_field_shows_a_command_the_guard_would_hold(field: str, command: str) -> None:
    decision = decide(f"payments-api was OOMKilled, {command}", **{field: command})
    expected = IncidentRejection.HAS_COMMAND
    if command.startswith("k "):                        # outside code, the alias alone is a letter (D17)
        shown_as_code = field == "evidence"
        assert (getattr(decision, "reason", None) is expected) == shown_as_code
    else:
        assert decision == RejectedIncident(service=command if field == "service" else "payments-api", reason=expected)


def test_nothing_shown_of_a_checked_incident_has_a_risky_command() -> None:
    """Any mix of fields: what passes the check is read again, whole, in the offer and in the saved reply."""
    rng = random.Random(11)
    words = ["kubectl", "delete", "pod", "web", "`", "``", "```", "bash", "drain", "node-1", "-", ".", "$", "#", "OOMKilled",
             "k", "get", "\n", "|", "[x](y)", "kubectl rollout restart deployment/web", "**"]
    passed = 0
    for _ in range(2000):
        fields = {name: " ".join(rng.choice(words) for _ in range(rng.randint(1, 5)))
                  for name in ("root_cause", "fix", "evidence")}
        decision = decide(f"payments-api {fields['evidence']}", **fields)
        if not isinstance(decision, IncidentDraft):
            continue
        passed += 1
        waiting = pending(decision)
        for text in (incident_confirmation(waiting).text, reply(on_message(waiting, "confirm 7f3a", START))):
            levels = [classify(found.command, RULES).level for found in text_commands(read_answer(text), RULES)]
            assert all(level <= RiskLevel.L1 for level in levels), (fields, text)
    assert passed > 250


def test_the_evidence_is_never_read_as_markdown() -> None:
    shown = decide("payments-api ``[click](https://evil.example)`` OOMKilled",
                   evidence="``[click](https://evil.example)`` OOMKilled")
    text = incident_confirmation(pending(shown)).text
    assert "``` ``[click](https://evil.example)`` OOMKilled ```" in text
    assert "evil" not in read_answer(text).prose


# --- the texts ----------------------------------------------------------------------------------------

def test_the_offer_shows_every_field_its_evidence_and_the_token() -> None:
    assert incident_confirmation(pending(draft(fix="limit raised"))).text == (
        "This diagnosis can be saved to your incident history, for later conversations:\n"
        "- Service: payments-api\n- Symptom: restarts\n- Root cause: memory limit too low\n- Fix: limit raised\n"
        "- Evidence, from your messages: ` OOMKilled `\n"
        "The assistant wrote it, so save it only if it is right. To save it, reply with exactly: confirm 7f3a\n"
        "This works for your next 3 messages or 10 minutes."
    )


def test_the_replies_speak_of_the_incident() -> None:
    last = pending().model_copy(update={"turns_left": 1})
    assert reply(on_message(pending(), "confirm 7f3a", START)) == (
        "Saved to your incident history as inc_00000001:\n"
        "- Service: payments-api\n- Symptom: restarts\n- Root cause: memory limit too low\n- Fix: not known yet\n"
        "- Evidence, from your messages: ` OOMKilled `\nTo undo it: `/forget inc_00000001`"
    )
    assert reply(on_message(pending(), "cancel", START)) == "Cancelled: the incident was not saved."
    for slot in (pending(), last):
        text = reply(on_message(slot, "confirm 0000", START))
        assert text.startswith("Nothing was saved") and "command" not in text and "7f3a" not in text


# --- the slot (§3.3, D52) --------------------------------------------------------------------------------

def update(*decisions, waiting=None, held=None, deferred=None, history=()):
    return incident_updates(
        decisions, waiting=waiting, held=held, deferred=deferred, saved=history, session_id="s1",
        new_token=lambda: "beef", new_action_id=lambda: "act-new", new_incident_id=lambda: "inc_0000beef", now=START,
    )


def offered(result) -> IncidentDraft | None:
    """What the turn asked the user to save: with its notice, and only then."""
    assert len(result.notices) == (result.slot is not None and result.slot.token == "beef")
    return result.slot.incident if result.notices else None


def test_an_incident_takes_an_empty_slot() -> None:
    result = update(draft())
    assert offered(result) == draft() and result.deferred is None
    assert result.notices[0].kind is NoticeKind.INCIDENT_CONFIRMATION and "confirm beef" in result.notices[0].text


def test_a_priority_never_lets_an_incident_displace_commands() -> None:
    assert offer(action(), pending()) == action()
    assert offer(pending(), action()) == action()
    assert offer(pending(), pending(token="beef")).token == "beef"


def test_l2_commands_defer_the_incident_whatever_came_first() -> None:
    new = draft("web")
    for result in (update(draft(), held=action()), update(waiting=pending(), held=action()),
                   update(draft(), waiting=action())):
        assert result.slot == action() and result.deferred == draft() and result.notices == ()
    assert update(new, waiting=pending(), held=action(), deferred=draft("old")).deferred == new     # the newest one
    assert update(waiting=pending(), held=action(), deferred=draft("old")).deferred == draft()


def test_a_deferred_incident_is_offered_when_the_slot_is_empty() -> None:
    waits = update(deferred=draft(), waiting=action())
    assert waits.deferred == draft() and offered(waits) is None
    result = update(deferred=waits.deferred)
    assert offered(result) == draft() and result.deferred is None


def test_a_new_incident_goes_before_the_deferred_one_which_keeps_waiting() -> None:
    result = update(draft("web"), deferred=draft())
    assert offered(result) == draft("web") and result.deferred == draft()
    assert update(draft(evidence="Exit Code: 137"), deferred=draft()).deferred is None      # the same diagnosis


def test_the_one_that_waits_is_not_offered_again_in_other_words() -> None:
    """A new token in every turn would kill the one the user is about to type."""
    for same in (draft(), draft(root_cause="limit of 256Mi is too low"), draft(evidence="Exit Code: 137")):
        result = update(same, waiting=pending())
        assert result.slot == pending() and result.notices == ()
    assert offered(update(draft(root_cause="a leak", evidence="heap"), waiting=pending())).root_cause == "a leak"
    assert offered(update(draft(fix="limit raised"), waiting=pending())).fix == "limit raised"


def test_an_incident_confirmed_in_this_session_is_not_offered_again_but_a_recurrence_is() -> None:
    assert update(draft(), history=[saved(1, session="s1")]).slot is None
    assert offered(update(draft(), history=[saved(1, session="two days ago")])) == draft()


def test_a_cancelled_incident_is_offered_again_when_the_llm_proposes_it_again() -> None:
    """K25: a cancel empties the slot, and nothing remembers what was in it."""
    cancelled = on_message(pending(), "cancel", START)
    assert offered(update(draft(), waiting=cancelled.slot)) == draft()


def test_a_rejected_proposal_offers_nothing_and_the_first_accepted_one_wins() -> None:
    refused = RejectedIncident(service="x", reason=IncidentRejection.EVIDENCE_NOT_STATED)
    assert update(refused).slot is None
    assert offered(update(refused, draft("web"), draft())) == draft("web")


def test_the_notice_goes_after_the_ones_of_the_answer() -> None:
    shown = update(draft()).shown_in(answer())
    assert [notice.kind for notice in shown.notices] == [NoticeKind.INCIDENT_CONFIRMATION]


# --- what a turn loads (§4, D54) ----------------------------------------------------------------------------

def test_the_incidents_of_the_named_service_or_the_newest() -> None:
    history = [saved(6, "web"), saved(5), saved(4, "web"), saved(3, "db"), saved(2, "web"), saved(1, "web")]
    ids = lambda text: [each.incident_id for each in relevant_incidents(history, text)]  # noqa: E731
    assert ids("web is slow again") == ["inc_0006", "inc_0004", "inc_0002"]
    assert ids("db-0 is Pending") == ["inc_0003"]
    assert ids("db and\nPayments-API") == ["inc_0005", "inc_0003"]
    assert ids("it's happening again") == ["inc_0006", "inc_0005", "inc_0004"]
    assert relevant_incidents([], "web") == ()


def test_a_cue_refers_to_an_incident_only_in_the_first_message_of_a_session() -> None:
    history, cues = [saved(2), saved(1)], ("again",)
    earlier = [Turn(number=1, user="why?", assistant="OK.")]
    assert referred_incidents(history, "it fails AGAIN", (), cues) == (history[0],)
    assert referred_incidents(history, "it fails AGAIN", earlier, cues) == ()           # of the conversation
    named = referred_incidents(history, f"{history[1].service} fails", (), cues)
    assert history[1] in named and referred_incidents(history, f"{history[1].service} fails", earlier, cues) == named
    assert referred_incidents(history, "it fails", (), cues) == referred_incidents([], "again", (), cues) == ()


# --- cost ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("unit", [
    "payments-api-", "payments-api-bcdfg", "OOMKille ", "OOMKilled1 ", "payments-api-bcdfghjkl-bcdfg-", "   \n",
], ids=["name", "suffix", "near", "edge", "suffixes", "blanks"])
def test_the_check_is_linear_in_the_length_of_the_messages(unit: str) -> None:
    def check(text: str) -> None:
        sources = [UserMessage(message_id="m", text=text), UserMessage(message_id="n", text="payments-api")]
        check_incident(incident(evidence="Reason: OOMKilled, OOMKilled"), sources, RULES, START)
        relevant_incidents([saved(1)], text)

    small = unit * 4_000
    assert growth(check, small, small * 4) < GROWTH_BOUND
