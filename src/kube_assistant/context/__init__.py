"""Step 6: what the model reads, always in the same way (docs/02-architecture.md §3, §4, D80 to D83).

The other modules import only this package, whose ``__all__`` is the public API.

* **At startup:** ``load_context_settings``, with the prompt and the settings of the LLM. A configuration in which no
  turn fits is refused.
* **In a turn:** ``assemble`` gives an ``Assembled``: the messages for ``llm/``, the chunks and the facts that the guard
  must get, and the ``ContextTrace``. Or it raises ``ContextTooLarge``, and the answer is ``TOO_LARGE_REPLY``.
* **For the summary** (D61): ``summary_messages``, with the turns that leave the window, in the same blocks.
* ``python -m kube_assistant.context.golden`` compares or updates the golden prompts of ``tests/golden/context/``.
"""

from kube_assistant.context.assemble import Assembled, assemble, summary_messages
from kube_assistant.context.errors import TOO_LARGE_REPLY, ContextTooLarge
from kube_assistant.context.settings import ContextSettings, load_context_settings
from kube_assistant.schemas.context import ContextTrace

__all__ = [
    "Assembled", "ContextSettings", "ContextTooLarge", "ContextTrace", "TOO_LARGE_REPLY", "assemble",
    "load_context_settings", "summary_messages",
]
