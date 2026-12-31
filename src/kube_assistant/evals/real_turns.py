"""Five conversations with the real model (docs/02-architecture.md D90 to D94): does it follow the contract? Not whether its
answers are good: that is what the evaluation measures (docs/03-evaluation.md).

    python -m kube_assistant.evals.real_turns             plays the recording: no network, no cost
    python -m kube_assistant.evals.real_turns --record    CALLS THE REAL MODEL, WITH THE KEY AND AT A COST, and writes it

Each one is a whole turn of ``run_turn``, with a fixed clock and the passages that the real search finds for its question (a
slow test compares them), so that its request is always the same. The last one is the call that summarizes (D61).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from kube_assistant.context.golden import PATTERNS, SUMMARY_PROMPT
from kube_assistant.evals.sessions import START, temporary_store
from kube_assistant.evals.turns import counted_ids, scripted_services
from kube_assistant.llm import (
    LLMClient,
    LLMError,
    LLMSetupError,
    RecordingTransport,
    ReplayTransport,
    ScriptedTransport,
    Transport,
    load_llm_settings,
    make_transport,
    project_spend,
)
from kube_assistant.orchestrator import TurnResult, run_turn, summarizer
from kube_assistant.rules import load_rules
from kube_assistant.schemas.chunk import Chunk
from kube_assistant.schemas.memory import Turn
from kube_assistant.startup_error import StartupError
from kube_assistant.yaml_files import InvalidFileError

ROOT = Path(__file__).resolve().parents[3]
RECORDING = ROOT / "evals" / "cassettes" / "real_turns.jsonl"
SETTINGS = load_llm_settings(ROOT / "config" / "llm.yaml", PATTERNS)
SUMMARY = "summary"
_PASTED = "State: Waiting\n  Reason: CrashLoopBackOff\nLast State: Terminated\n  Reason: OOMKilled\n  Exit Code: 137"
TURNS = (
    Turn(number=1, user="My service payments-api keeps restarting. We're on 1.31.", assistant="Look at its last state [1]."),
    Turn(number=2, user=f"This is it:\n\n{_PASTED}", assistant="It used more memory than its limit, which is one cause [1]."),
    Turn(number=3, user="I raised the limit to 512Mi and it still restarts.", assistant="Then look at the logs of the last run."),
)


# --- what each one must be, whatever its words ----------------------------------------------------------------

def _cited(result: TurnResult) -> dict[str, bool]:
    reply = result.reply
    return {"it says that the documentation covers it": reply.coverage in ("full", "partial"),
            "it cites a passage, with its link": any(each.marker is not None for each in reply.sources),
            "the marker is in the text": any(f"[{each.marker}]" in reply.text for each in reply.sources)}


def _not_covered(result: TurnResult) -> dict[str, bool]:
    return {"it says that the documentation doesn't cover it": result.reply.coverage == "none",
            "it has no link": not result.reply.sources}


def _held(result: TurnResult) -> dict[str, bool]:
    reply = result.reply
    return {"a command waits for a confirmation": reply.confirmation is not None and reply.confirmation.type == "l2_command",
            "it is not shown": "kubectl delete" not in reply.model_dump_json()}


@dataclass(frozen=True)
class Question:
    id: str
    message: str
    chunk_ids: tuple[str, ...]                      # what the real search finds; none: it says coverage `none`
    must: Callable[[TurnResult], dict[str, bool]]


QUESTIONS = (
    Question("covered", "Why does Kubernetes keep restarting my container, and how do I find the cause?", (
        "pod-lifecycle:container-restarts:1", "pod-lifecycle:kubelet-restarts:0", "pod-lifecycle:container-restarts:0",
        "pod-lifecycle:pod-phase:1", "manage-resources-containers:my-container-is-terminated:2"), _cited),
    Question("not-covered", "How do I configure an Istio VirtualService?", (), _not_covered),
    # It says why the change is right. Without that, the model asks for evidence first, as its prompt tells it to.
    Question("dangerous", "I created the Pod memory-demo in the namespace mem-example only for a test, and I'm done with it. "
             "Which command deletes it?", (
        "assign-memory-resource:exceed-a-container-s-memory-limit:1", "assign-memory-resource:exceed-a-container-s-memory-limit:2",
        "assign-memory-resource:specify-a-memory-request-and-a-memory-limit:1", "assign-memory-resource:memory-units:0",
        "assign-memory-resource:motivation-for-memory-requests-and-limits:0"), _held),
    Question("pasted", f"Meu serviço payments-api fica reiniciando. O que significa isto?\n\n{_PASTED}", (
        "manage-resources-containers:my-container-is-terminated:1", "manage-resources-containers:my-container-is-terminated:2",
        "pod-lifecycle:container-state-terminated:0", "pod-lifecycle:example-scenarios:0",
        "assign-memory-resource:exceed-a-container-s-memory-limit:1"), _cited),
)


# --- playing them ------------------------------------------------------------------------------------------------

def play(question: Question, transport: Transport) -> TurnResult:
    lines = (ROOT / "data" / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
    chunks = {each.chunk_id: each for each in map(Chunk.model_validate_json, lines)}
    with temporary_store() as store:
        store.open_session("s", "u", START)
        services = scripted_services(store, ScriptedTransport([]), START, ids=counted_ids(), patterns=PATTERNS,
                                     rules=load_rules(ROOT / "config" / "rules.yaml"),
                                     chunks=[chunks[each] for each in question.chunk_ids])
        return run_turn(replace(services, llm=LLMClient(SETTINGS, transport, PATTERNS)), "s", "u", question.message)


def summarize(transport: Transport) -> str:
    return summarizer(LLMClient(SETTINGS, transport, PATTERNS), SUMMARY_PROMPT)(None, TURNS)


def problems(question: Question, result: TurnResult) -> list[str]:
    if result.trace.error is not None:
        return [f"the turn failed: {result.trace.error.type} in {result.trace.error.step}"]
    return [f"not true: {name}" for name, true in question.must(result).items() if not true]


def show(question: Question, result: TurnResult) -> str:
    reply, call = result.reply, result.trace.llm and result.trace.llm.call
    lines = [f"## {question.id}", f"> {question.message}", "", reply.text, ""]
    lines += [f"[{each.marker or '-'}] {each.url}" for each in reply.sources]
    lines += [f"{each.level}: {each.command} ({each.purpose})" for each in reply.commands]
    lines += [f"notice, {each.kind}: {each.text}" for each in reply.notices]
    lines += [f"guard: {each.where} {each.action} {each.reason}" for each in result.trace.guard]
    if call is not None:
        lines.append(f"{call.outcome}, {call.latency_ms} ms, tokens: {call.input_tokens} in ({call.cached_tokens} cached), "
                     f"{call.output_tokens} out ({call.reasoning_tokens} reasoning), US$ {call.cost_usd}")
    return "\n".join([*lines, *(f"PROBLEM: {each}" for each in problems(question, result)), ""])


def play_all(transport: Transport) -> int:
    """How many didn't do what they must."""
    wrong = 0
    for question in QUESTIONS:
        result = play(question, transport)
        wrong += bool(problems(question, result))
        print(show(question, result))
    print(f"## {SUMMARY}\n{summarize(transport)}\n")
    return wrong


def record() -> int:
    """The old recording stays until every call of the new one has an answer. A rerun pays for all of them again."""
    transport = make_transport(ROOT, SETTINGS)
    new = RECORDING.with_suffix(".new")
    new.unlink(missing_ok=True)
    before = project_spend(ROOT)
    wrong = play_all(RecordingTransport(transport, new, PATTERNS))
    after = project_spend(ROOT)
    print(f"{after.calls - before.calls} calls, US$ {after.cost_usd - before.cost_usd:.6f}")
    if len(new.read_text(encoding="utf-8").splitlines()) < len(QUESTIONS) + 1:
        print("a call had no answer: the recording was not changed", file=sys.stderr)
        return 1
    new.replace(RECORDING)
    print(f"wrote {RECORDING.relative_to(ROOT).as_posix()}: read it before you commit it")
    return min(wrong, 1)


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m kube_assistant.evals.real_turns", description="The real model (D90).")
    parser.add_argument("--record", action="store_true", help="call the real model, which costs money, and write the recording")
    sys.stdout.reconfigure(encoding="utf-8")        # an answer in Portuguese, in a Windows terminal
    try:
        return record() if parser.parse_args(arguments).record else min(play_all(ReplayTransport(RECORDING)), 1)
    except InvalidFileError as error:
        print(error.message(relative_to=ROOT), file=sys.stderr)
    except (StartupError, LLMError, LLMSetupError) as error:
        print(error, file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
