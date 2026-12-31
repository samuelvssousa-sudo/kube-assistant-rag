"""The door to the model (docs/02-architecture.md §3.7, D76, D77, D79). No network, no key, and no test waits: the clock is
the script's."""

import json
import random
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import pytest
from llm_helpers import prices
from pydantic import ValidationError

from kube_assistant.llm import (
    Completion,
    Fail,
    LLMBudgetExceeded,
    LLMClient,
    LLMError,
    LLMInvalidOutput,
    LLMRejected,
    LLMUnavailable,
    Message,
    Reply,
    RunBudget,
    ScriptedTransport,
    ScriptExhausted,
    Slow,
    TransportError,
    load_llm_settings,
    scripted_outputs,
)
from kube_assistant.llm.budget import cost_usd
from kube_assistant.rules import load_secret_patterns
from kube_assistant.schemas.llm import LLMTrace, Usage
from kube_assistant.schemas.llm_output import LLMOutput
from kube_assistant.schemas.llm_settings import LLMSettings, Prices

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = load_secret_patterns(ROOT / "config" / "secrets.yaml")
SETTINGS = load_llm_settings(ROOT / "config" / "llm.yaml", PATTERNS).model_copy(
    update={"prices": prices(3.0, 15.0)})
MESSAGES = (Message(role="system", content="Answer."), Message(role="user", content="Why does my pod restart?"))
OUTPUT = LLMOutput(answer="It ran out of memory [1].", citations=("a:b:0",), cited_urls=(), commands=(), coverage="full",
                   memory_candidates=(), incident_refs=())
VALID = OUTPUT.model_dump_json()
KEY = "sk-" + "ant-api03-FAKEkeyBODY0001-FAKEkeyBODY_0002"        # in pieces, for the scanners

OK, TIMEOUT = Reply(VALID), Fail("timeout")


def _client(transport: ScriptedTransport, settings: LLMSettings = SETTINGS, budget: RunBudget | None = None) -> LLMClient:
    return LLMClient(settings, transport, PATTERNS, budget=budget, now=transport.clock.now, sleep=transport.clock.sleep)


def _call(transport: ScriptedTransport, **options) -> Completion[LLMOutput] | LLMError:
    try:
        return _client(transport, **options).complete(MESSAGES, LLMOutput, purpose="answer")
    except LLMError as error:
        return error


# --- the table of failures of §3.7 ----------------------------------------------------------------------

def _changed(**change: object) -> str:
    return json.dumps({**json.loads(VALID), **change})


def _without(field: str) -> str:
    return json.dumps({name: value for name, value in json.loads(VALID).items() if name != field})


@pytest.mark.parametrize("script, result, attempts, seconds", [
    ([OK], Completion, 1, 0),
    ([TIMEOUT, TIMEOUT, OK], Completion, 3, 18 + 1 + 18 + 2),
    ([TIMEOUT] * 3, LLMUnavailable, 3, 57),
    ([Fail("connection")] * 3, LLMUnavailable, 3, 1 + 2),
    ([Fail("connection"), OK], Completion, 2, 1),
    ([Fail("status", 503), OK], Completion, 2, 1),
    ([Fail("status", 529)] * 3, LLMUnavailable, 3, 3),
    ([Fail("status", 429, retry_after=20), OK], Completion, 2, 20),
    ([Fail("status", 429, retry_after=0.1), OK], Completion, 2, 1),         # never sooner than the backoff
    ([Fail("status", 429, retry_after=58), OK], Completion, 2, 58),         # leaves just the least useful time
    ([Fail("status", 429, retry_after=58.1)], LLMUnavailable, 1, 0),        # doesn't fit: it doesn't wait for nothing
    ([Fail("status", 429, retry_after=float("nan")), OK], Completion, 2, 1),
    ([Fail("status", 400)], LLMRejected, 1, 0),
    ([Fail("status", 401)], LLMUnavailable, 1, 0),              # the key: the request is fine
    ([Fail("status", 403)], LLMUnavailable, 1, 0),
    ([Fail("quota", 429)], LLMBudgetExceeded, 1, 0),            # a 429 that no wait solves
    ([Fail("status", 503), Fail("quota", 429)], LLMBudgetExceeded, 2, 1),
    ([Fail("spend_limit")], LLMBudgetExceeded, 0, 0),
    ([Fail("status", 404)], LLMRejected, 1, 0),
    ([Fail("status", 408)], LLMRejected, 1, 0),
    ([Fail("status", 413)], LLMRejected, 1, 0),
    ([Fail("status", 503), Fail("status", 400)], LLMRejected, 2, 1),
    ([Reply("Sure! Here is the answer.")], LLMInvalidOutput, 1, 0),
    ([Reply("")], LLMInvalidOutput, 1, 0),
    ([Reply(VALID[:-5])], LLMInvalidOutput, 1, 0),
    ([Reply(f"```json\n{VALID}\n```")], LLMInvalidOutput, 1, 0),            # no repair either
    ([Reply(_changed(risk_level="L0"))], LLMInvalidOutput, 1, 0),
    ([Reply(_changed(coverage="most"))], LLMInvalidOutput, 1, 0),
    ([Reply(_without("citations"))], LLMInvalidOutput, 1, 0),
    ([Reply(VALID, finish="length")], LLMInvalidOutput, 1, 0),
    ([Reply("", finish="refusal")], LLMRejected, 1, 0),                     # the model refused, not the provider
    ([Reply(VALID, finish="refusal")], LLMRejected, 1, 0),
    ([Reply(VALID, finish="other")], LLMInvalidOutput, 1, 0),
    ([Fail("connection"), Reply("no")], LLMInvalidOutput, 2, 1),
    ([Slow(17, OK)], Completion, 1, 17),
    ([Slow(18, OK), OK], Completion, 2, 18 + 1),                            # as long as the timeout is a timeout
    ([Slow(17, Fail("status", 503)), Slow(17, Fail("status", 429, retry_after=25))], LLMUnavailable, 2, 17 + 1 + 17),
    ([Slow(17, Fail("status", 429, retry_after=20)), Slow(17, OK)], Completion, 2, 17 + 20 + 17),
])
def test_each_failure_ends_as_the_table_says(script: list, result: type, attempts: int, seconds: float) -> None:
    transport = ScriptedTransport(script)
    found = _call(transport)
    assert type(found) is (Completion[LLMOutput] if result is Completion else result)
    assert len(found.trace.attempts) == attempts and len(transport.requests) == max(attempts, 1)      # 0: it made no call
    assert transport.clock.time == pytest.approx(seconds) and found.trace.latency_ms == round(seconds * 1000)
    outcome = {Completion: "ok", LLMUnavailable: "unavailable", LLMRejected: "rejected", LLMInvalidOutput: "invalid_output",
               LLMBudgetExceeded: "budget"}
    refused = isinstance(script[-1], Reply) and script[-1].finish == "refusal"
    assert found.trace.outcome == ("refused" if refused else outcome[result])
    if result is Completion:
        assert found.output == OUTPUT


@pytest.mark.parametrize("seconds, result, end", [(12.5, Completion, 59.5), (13.5, LLMUnavailable, 60)])
def test_an_attempt_has_only_the_time_that_is_left(seconds: float, result: type, end: float) -> None:
    transport = ScriptedTransport([Slow(17, Fail("status", 429, retry_after=30)), Slow(seconds, OK), OK])
    assert isinstance(_call(transport), result)                 # 47 s are gone
    assert transport.timeouts == [18, 13] and transport.clock.time == end


def test_an_attempt_with_no_useful_time_is_not_begun() -> None:
    late = ScriptedTransport([Slow(10, Fail("status", 429, retry_after=30)), TIMEOUT, OK])
    assert isinstance(_call(late), LLMUnavailable)              # 10 + 30 + 18 = 58, and the wait of 2 leaves nothing
    assert late.timeouts == [18, 18] and late.clock.time == 58


def test_a_sleep_that_takes_too_long_begins_no_attempt() -> None:
    transport = ScriptedTransport([Fail("connection"), OK])
    client = LLMClient(SETTINGS, transport, PATTERNS, now=transport.clock.now, sleep=lambda _: transport.clock.sleep(59))
    with pytest.raises(LLMUnavailable):
        client.complete(MESSAGES, LLMOutput, purpose="answer")
    assert len(transport.requests) == 1


def test_a_short_timeout_still_has_its_first_attempt() -> None:
    settings = SETTINGS.model_copy(update={"timeout_seconds": 1.0, "total_budget_seconds": 1.0, "retries": 0})
    assert isinstance(_call(ScriptedTransport([OK]), settings=settings), Completion)


class _Broken:
    """A transport with a bug: what it raises is not its own, and has what must not be repeated."""

    def __init__(self) -> None:
        self.calls = 0

    def send(self, request, timeout):
        self.calls += 1
        raise RuntimeError(f"headers: x-api-key {KEY}")


def test_an_exception_of_another_type_never_gets_out() -> None:
    broken = _Broken()
    with pytest.raises(LLMRejected) as error:
        LLMClient(SETTINGS, broken, PATTERNS).complete(MESSAGES, LLMOutput, purpose="judge")
    assert broken.calls == 1 and [each.error for each in error.value.trace.attempts] == ["unexpected"]
    assert error.value.__context__ is None and error.value.__cause__ is None


@pytest.mark.parametrize("step", [TIMEOUT, Fail("status", 401), Reply(KEY), Reply(_changed(extra=KEY))])
def test_an_error_brings_no_other_with_it(step) -> None:
    """The exceptions of an SDK have headers, and pydantic's repeats the text."""
    error = _call(ScriptedTransport([step] * 3))
    assert isinstance(error, LLMError) and error.__context__ is None and error.__cause__ is None


# --- the raw text -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    f"the key is {KEY}, use it",
    f'{{"answer": "the key is {KEY}"',
    '{"answer": "set it:\\npassword: ' + KEY + '"',              # the line break is two characters
    "x" * 1990 + f" {KEY}",                                       # the cut would leave a piece of it
    '{"answer": "\\u0073' + KEY[1:] + '"',
], ids=["prose", "broken-json", "escaped-line", "at-the-cut", "escaped-letter"])
def test_the_excerpt_is_redacted_and_then_cut(text: str) -> None:
    error = _call(ScriptedTransport([Reply(text)]))
    assert isinstance(error, LLMInvalidOutput) and len(error.trace.raw_excerpt) <= 2000
    assert "[REDACTED" in error.trace.raw_excerpt or len(text) > 2000
    assert not [KEY[at:at + 8] for at in range(4, len(KEY) - 8) if KEY[at:at + 8] in error.trace.model_dump_json() + str(error)]


def test_the_excerpt_survives_half_a_character() -> None:
    text = '{"answer": "\\ud83d", "x": 1}'
    assert _call(ScriptedTransport([Reply(text)])).trace.raw_excerpt == text


def test_only_an_invalid_output_keeps_its_text() -> None:
    long = _call(ScriptedTransport([Reply("plain words " * 500)]))
    assert long.trace.raw_excerpt == ("plain words " * 500)[:2000] and "plain" not in str(long)
    for script in ([OK], [TIMEOUT] * 3, [Fail("status", 401)]):
        assert _call(ScriptedTransport(script)).trace.raw_excerpt is None


# --- the trace -------------------------------------------------------------------------------------------

def test_the_trace_is_the_account_of_the_call() -> None:
    found = _call(ScriptedTransport([Fail("status", 503), Slow(2.5, Reply(VALID, input_tokens=2000, output_tokens=400))]))
    assert found.trace.model_dump(mode="json") == {
        "provider": "openai", "model": "gpt-6-luna", "purpose": "answer", "schema_name": "LLMOutput", "outcome": "ok",
        "attempts": [{"waited_ms": 0, "duration_ms": 0, "error": "status", "status": 503},
                     {"waited_ms": 1000, "duration_ms": 2500, "error": None, "status": None}],
        "latency_ms": 3500, "input_tokens": 2000, "output_tokens": 400, "cached_tokens": 0,
        "cache_write_tokens": 0, "reasoning_tokens": 0, "cost_usd": pytest.approx(0.012), "finish": "stop",
        "raw_excerpt": None,
    }
    assert not any(message.content in found.trace.model_dump_json() for message in MESSAGES)


@pytest.mark.parametrize("change", [{"finish": None}, {"cost_usd": None}, {"raw_excerpt": "x"}, {"outcome": "unavailable"}])
def test_a_trace_that_makes_no_sense_is_refused(change: dict) -> None:
    good = _call(ScriptedTransport([OK])).trace.model_dump()
    with pytest.raises(ValidationError):
        LLMTrace.model_validate({**good, **change})


def test_the_request_is_the_settings_the_schema_and_the_messages() -> None:
    transport = ScriptedTransport([OK])
    _call(transport)
    (request,) = transport.requests
    assert request.messages == MESSAGES and request.json_schema == LLMOutput.model_json_schema()
    assert (request.provider, request.model, request.purpose, request.reasoning_effort) == ("openai", "gpt-6-luna", "answer", "low")
    assert request.max_output_tokens == SETTINGS.max_output_tokens


def test_each_kind_of_token_has_its_price() -> None:
    usage = Usage(input_tokens=10_000, cached_tokens=6_000, cache_write_tokens=3_000, output_tokens=500, reasoning_tokens=400)
    each = Prices(checked_on=date(2026, 1, 1), input=1, cached_input=0.1, cache_write=1.25, output=5)
    assert cost_usd(usage, each) == pytest.approx((1_000 * 1 + 6_000 * 0.1 + 3_000 * 1.25 + 500 * 5) / 1e6)
    with pytest.raises(ValidationError):
        Usage(input_tokens=5, cached_tokens=3, cache_write_tokens=3, output_tokens=0)


# --- the budget of a run (D79) ---------------------------------------------------------------------------

def test_a_call_that_may_not_fit_is_not_made() -> None:
    transport = ScriptedTransport([OK])
    budget = RunBudget(0.02)                                    # 2000 output tokens alone cost 0.03
    error = _call(transport, budget=budget)
    assert isinstance(error, LLMBudgetExceeded) and error.trace.attempts == () and error.trace.outcome == "budget"
    assert transport.requests == [] and budget.spent_usd == 0


def test_the_budget_counts_what_was_spent_and_not_the_estimate() -> None:
    transport, budget = ScriptedTransport([OK, Reply("no"), OK]), RunBudget(1.0)
    for _ in range(3):
        _call(transport, budget=budget)
    assert budget.spent_usd == pytest.approx(3 * 0.0045)        # an invalid output is paid too


def test_a_run_stops_before_it_costs_more_than_its_budget() -> None:
    dear = Reply(VALID, input_tokens=500, output_tokens=1500)
    transport, budget = ScriptedTransport([dear] * 100), RunBudget(0.20)
    while isinstance(last := _call(transport, budget=budget), Completion):
        pass
    assert isinstance(last, LLMBudgetExceeded) and 0.15 < budget.spent_usd <= 0.20


def test_what_nobody_knows_if_it_was_billed_counts_as_the_most() -> None:
    lost, refused = RunBudget(1.0), RunBudget(1.0)
    _call(ScriptedTransport([TIMEOUT, OK]), budget=lost)
    _call(ScriptedTransport([Fail("status", 503), OK]), budget=refused)
    assert refused.spent_usd == pytest.approx(0.0045) and lost.spent_usd > 0.0225 + 0.0045
    transport = ScriptedTransport([TIMEOUT, OK])
    error = _call(transport, budget=RunBudget(0.04))            # one fits, and not another
    assert isinstance(error, LLMBudgetExceeded) and len(transport.requests) == len(error.trace.attempts) == 1
    assert transport.clock.time == 18                           # and it doesn't wait to say so


def test_a_conversation_has_no_budget() -> None:
    settings = SETTINGS.model_copy(update={"prices": prices(1e6, 1e6)})
    assert isinstance(_call(ScriptedTransport([OK]), settings=settings), Completion)


# --- what must hold in any sequence ----------------------------------------------------------------------

def _step(draw: random.Random, slow: bool = True):
    kind = draw.random()
    if slow and kind < 0.35:
        return Slow(draw.uniform(0, 25), _step(draw, slow=False))
    if kind < 0.5:
        return Fail("timeout")
    if kind < 0.6:
        return Fail("connection")
    if kind < 0.85:
        return Fail("status", draw.choice([400, 401, 404, 408, 413, 429, 429, 429, 500, 503, 529]),
                    draw.choice([None, 0, -1, draw.uniform(0, 70), float("inf")]))
    return Reply(draw.choice([VALID, VALID, "no", "{}", _changed(x=1)]), draw.choice(["stop", "stop", "length", "refusal", "other"]))


def _ends(step) -> object:
    return _ends(step.then) if isinstance(step, Slow) else step


def test_what_must_hold_in_any_sequence() -> None:
    draw, seen = random.Random(20260101), set()
    for _ in range(2000):
        retries = draw.randint(0, 5)
        timeout = draw.uniform(0.5, 20)
        settings = SETTINGS.model_copy(update={"retries": retries, "timeout_seconds": timeout,
                                               "total_budget_seconds": draw.uniform(timeout, 60)})
        script: Sequence = [_step(draw) for _ in range(retries + 1)]
        transport = ScriptedTransport(script)
        budget = draw.choice([None, RunBudget(draw.uniform(0, 0.2))])
        found = _call(transport, settings=settings, budget=budget)          # any other exception fails the test
        seen.add(found.trace.outcome)
        assert transport.clock.time <= settings.total_budget_seconds + 1e-6
        assert len(transport.requests) == len(found.trace.attempts) <= retries + 1
        assert all(least >= min(2.0, timeout) - 1e-6 for least in transport.timeouts)
        answered = [each.error is None for each in found.trace.attempts]
        assert answered.count(True) == (found.trace.outcome in ("ok", "invalid_output", "refused")) and not any(answered[:-1])
        if found.trace.outcome == "ok":
            last = _ends(script[len(answered) - 1])
            assert last.finish == "stop" and last.text == VALID
        assert LLMTrace.model_validate_json(found.trace.model_dump_json()) == found.trace
    assert seen == {"ok", "invalid_output", "refused", "unavailable", "rejected", "budget"}


# --- the script --------------------------------------------------------------------------------------------

def test_a_script_that_ended_invents_nothing() -> None:
    transport = scripted_outputs(OUTPUT)
    assert _call(transport).output == OUTPUT
    with pytest.raises(ScriptExhausted, match="has 1 steps"):
        _call(transport)


@pytest.mark.parametrize("arguments", [("status",), ("timeout", 500)])
def test_a_transport_error_says_its_status_or_has_none(arguments: tuple) -> None:
    with pytest.raises(ValueError, match="status code exactly when"):
        TransportError(*arguments)
