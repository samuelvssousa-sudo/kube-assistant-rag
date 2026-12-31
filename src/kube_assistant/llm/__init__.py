"""The only door to a language model (docs/02-architecture.md §2, §3.7, D76 to D79).

The other modules import only this package, whose ``__all__`` is the public API. Whoever calls gets an output that was
validated, or an ``LLMError`` with its ``LLMTrace``: never raw text, never an exception of an SDK, never the key.

* **Who asks** (the orchestrator, the summary, the judges) depends on ``LLM``, and calls ``complete`` with each
  ``Message`` and a schema. It gets a ``Completion``, or ``LLMUnavailable``, ``LLMRejected``, ``LLMInvalidOutput`` or
  ``LLMBudgetExceeded``.
* **Who builds it**, once, at startup: ``load_llm_settings``, ``make_transport``, and ``LLMClient`` with that
  ``Transport``. An evaluation run also gives it a ``RunBudget``.
* **A provider** is a ``Transport``: it takes an ``LLMRequest``, and returns a ``RawResponse`` or raises a
  ``TransportError``. Only its file may import an SDK. There is one, of OpenAI, which ``make_transport`` builds with the
  key and with the ledger of what the project spent. ``python -m kube_assistant.llm.spend`` shows it, and
  ``project_spend`` gives its total, and ``spend_report`` its table.
* **Tests** use ``ScriptedTransport``, with ``Reply``, ``Fail`` and ``Slow``, and its ``FakeClock``; or
  ``scripted_outputs``, when only the outputs matter.
* **Recordings:** ``RecordingTransport`` writes one and ``ReplayTransport`` answers from it, with no network.
* An ``LLMSetupError`` is not a failure of the model: ``ScriptExhausted``, ``NotRecorded`` or ``RecordingRefused``.
"""

from kube_assistant.llm.budget import RunBudget
from kube_assistant.llm.client import LLM, LLMClient
from kube_assistant.llm.errors import (
    LLMBudgetExceeded,
    LLMError,
    LLMInvalidOutput,
    LLMRejected,
    LLMSetupError,
    LLMUnavailable,
    NotRecorded,
    RecordingRefused,
    ScriptExhausted,
    TransportError,
)
from kube_assistant.llm.ledger import project_spend
from kube_assistant.llm.provider import make_transport
from kube_assistant.llm.recording import RecordingTransport, ReplayTransport
from kube_assistant.llm.report import spend_report
from kube_assistant.llm.scripted import Fail, FakeClock, Reply, ScriptedTransport, Slow, scripted_outputs
from kube_assistant.llm.settings import load_llm_settings
from kube_assistant.llm.transport import Transport
from kube_assistant.schemas.llm import Completion, LLMRequest, LLMTrace, Message, RawResponse

__all__ = [
    "Completion", "Fail", "FakeClock", "LLM", "LLMBudgetExceeded", "LLMClient", "LLMError", "LLMInvalidOutput",
    "LLMRejected", "LLMRequest", "LLMSetupError", "LLMTrace", "LLMUnavailable", "Message", "NotRecorded", "RawResponse",
    "RecordingRefused", "RecordingTransport", "ReplayTransport", "Reply", "RunBudget", "ScriptExhausted",
    "ScriptedTransport", "Slow", "Transport", "TransportError", "load_llm_settings", "make_transport",
    "project_spend", "scripted_outputs", "spend_report",
]
