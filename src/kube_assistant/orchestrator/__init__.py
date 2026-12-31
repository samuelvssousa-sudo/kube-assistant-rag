"""Runs one turn (steps 1 to 10). The only module that wires the others (docs/02-architecture.md §3, D84 to D89).

It calls and doesn't decide: a rule, a limit or a word list here would be in the wrong place, and a test reads this code to
check it. The interfaces and the evaluation import only this package:

* **At startup**, ``build_services`` gives the ``Services``, or refuses with a ``StartupError``.
* **For each message**, ``run_turn`` gives a ``TurnResult``: the ``Reply`` to draw, and the ``TurnTrace``, already written.
  It never raises.

``summarizer`` is the call of the summary alone, for the evaluation.

A conversation starts with ``MemoryStore.open_session``, on ``Services.store``.
"""

from kube_assistant.orchestrator.query import QuerySettings, load_query_settings, search_query
from kube_assistant.orchestrator.services import (
    Ids,
    Retriever,
    Services,
    Settings,
    StartupError,
    build_services,
    summarizer,
)
from kube_assistant.orchestrator.traces import JsonlTraces, TraceList, TraceSink, load_salt, user_hash
from kube_assistant.orchestrator.turn import TurnResult, run_turn
from kube_assistant.schemas.reply import Reply
from kube_assistant.schemas.turn_trace import TurnTrace, Versions

__all__ = [
    "Ids", "JsonlTraces", "QuerySettings", "Reply", "Retriever", "Services", "Settings", "StartupError", "TraceList",
    "TraceSink", "TurnResult", "TurnTrace", "Versions", "build_services", "load_query_settings", "load_salt", "run_turn",
    "search_query", "summarizer", "user_hash",
]
