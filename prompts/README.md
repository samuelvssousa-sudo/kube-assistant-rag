# Prompts

One file per prompt. `load_prompt` in `src/kube_assistant/prompts.py` reads them.

| Prompt | What it is for | Status |
|---|---|---|
| [`system.md`](system.md) | Writes the answer of a turn | Ready |
| [`summary.md`](summary.md) | Summarizes the turns that leave the window | Draft |

**The rule: changing the text changes the hash, and the hash goes into the trace.** So a trace, and every report made
from it, says exactly which prompt produced it, and there is no version number to forget. The hash is the SHA-256 of
the whole file, header included, with LF line endings: the same on Windows and Linux.

Each file begins with a header:

```yaml
---
name: system          # the name of the file, without .md
purpose: answer       # answer | summary | judge
schema: LLMOutput     # what the model returns: a class of schemas/, or `str` for plain text
status: draft         # draft | ready
---
```

A `draft` is refused outside the tests, so it can't reach an evaluation by mistake.
