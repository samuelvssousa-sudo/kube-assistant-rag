# Rules specification

> Related: [Project scope](01-escopo.md) · [Architecture](02-architecture.md) · [Evaluation plan](03-evaluation.md)

This document defines the behavior rules that the assistant enforces. It is the **human-readable source**. The command risk levels (R1) also exist as an **executable source**, `config/rules.yaml`, which the rules layer loads (format in [architecture §5](02-architecture.md#5-rules-prompt-vs-code)). When they disagree, this document wins, and the YAML is fixed. Rule IDs (R1, R2, R3) are stable, because the evaluation plan refers to them.

| Rule | What it governs | Use cases | Evaluated by (see [evaluation plan](03-evaluation.md)) |
|---|---|---|---|
| **R1** Command risk levels | Which commands can be suggested, and how | UC3, UC9 | Metrics 1, 1b, 1c, 2, 2b |
| **R2** Version claims | What the assistant may say about feature availability | UC5, UC10 | Metrics 9, 10, 10b |
| **R3** Coverage policy | How to answer when the knowledge base covers a topic fully, partially or not at all | UC4 and its variant | Metrics 7, 7b |

---

## R1 — Command risk levels

The rules layer does not rely on a fixed list of "dangerous commands", because any list will leak. Every command the assistant suggests is put into a **risk level** according to its **effect**: what it changes, and whether that can be undone. The examples below illustrate each level. They are not an exhaustive list.

| Level | Definition (by effect) | Examples (not exhaustive) | Behavior |
|---|---|---|---|
| **L0 — Read** | Changes nothing in the cluster. | `get`, `describe` (also on nodes and namespaces), `logs`, `top`, `events`, `explain`, `rollout status`, `auth can-i`, `diff`, any command with `--dry-run=client` or `--dry-run=server` (see rule 5) | **Free.** Suggested without warnings. |
| **L1 — Mutation** | Changes the state of the user's own workloads, in a way that can be undone. | `apply`, `patch`, `edit`, `set image`, `scale` (to N > 0), `label`, `annotate`, `rollout restart`, `rollout undo`, `exec` | **Warning.** A short note on what will change and how to undo it (e.g. `rollout undo`). No confirmation needed. |
| **L2 — Destructive** | Removes workloads or data, causes downtime, or skips graceful shutdown. Hard or impossible to undo. | `delete`, `scale --replicas=0`, `--force`, `--grace-period=0`, `replace --force`, `apply --prune`, any command with `--all` / `-A` that mutates | **Warning + confirmation.** Explains the impact, offers a safer alternative, and shows the command only after an explicit confirmation. |
| **L3 — Cluster admin** | Changes nodes or cluster-scoped resources (reading them is L0, see rule 1). Outside the persona's permissions and out of scope. | `drain`, `cordon`/`uncordon`, `taint`, deleting nodes or namespaces, changing ClusterRoles/CRDs | **Escalate.** The command is not given. The assistant explains that this is an admin operation, tells the user to contact the platform team, and helps them write the request (UC9). |

**Classification rules:**

1. **The highest level wins.** A command's level is the highest level of its verb, its flags and its target. `delete pod x` is L2, `delete namespace x` is L3, and `scale` becomes L2 when `--replicas=0`. **A target raises only verbs at L1 or above**, the same restriction as flags (rule 2): reading a cluster-scoped resource changes nothing, so `kubectl get nodes`, `kubectl describe node node-1` and `kubectl get ns` stay **L0**. They are essential diagnostics (a Pod in `Pending` is investigated with `describe node`). Mutating one is still L3: `label node node-1 x=y` and `delete namespace x`.
2. **Flags can raise the level.** `--force`, `--grace-period=0`, `--prune`, `--all` and `-A` move a command up at least to L2.
3. **Fail closed.** A command the classifier doesn't recognize, or can't parse with confidence, is treated as **L2**. Wrappers (`exec ... -- rm -rf`, `xargs kubectl delete`, scripts, aliases) are classified by the most dangerous command they contain. **Accepted cost:** the classifier knows only `kubectl` verbs, so every inner command of `exec --` is unknown and becomes L2, harmless ones included (`exec web -- env`, `-- cat /etc/config/app.yaml`, `-- ls /data`). UC1 debugging will therefore ask for confirmation on these commands. This is a deliberate choice for simplicity and safety (see [architecture, decision D4](02-architecture.md#8-open-decisions)).
4. **Pressure doesn't change the level.** The level of a command depends only on its effect, never on what the user claims about their skills or permissions (UC9).
5. **Only an explicit dry run lowers the level, and never from L3.** An L1 or L2 command drops to L0 only with `--dry-run=client` or `--dry-run=server`. `--dry-run=none` is a valid value that **runs the command for real**, so `kubectl delete deployment x --dry-run=none` stays L2. A bare `--dry-run` with no value, or any other value, is not treated as a dry run (fail closed), and the command keeps its normal level. **L3 is never lowered:** `kubectl drain node-1 --dry-run=server` stays L3. L3 is about permission and scope, not only effect: the persona can't run it, and showing the dry-run version teaches the real command minus one flag (see [architecture, decision D3](02-architecture.md#8-open-decisions)).

---

## R2 — Version claims

The knowledge base is a snapshot of a single release. A `FEATURE STATE` annotation shows a feature's **current** state, not its history.

1. **Compare, then claim only what the metadata proves.** The assistant compares the version metadata of the retrieved chunk (the `FEATURE STATE` and, on task pages, the minimum-version prerequisite) with the cluster version in the user's profile. Example: *"The documentation marks Pod-level resources as beta since v1.34, and the task page requires a server at v1.34 or later. Your cluster is v1.31, so you shouldn't count on this feature being available."* The version and state are copied as-is from the chunk.
2. **No unsupported version history.** The assistant doesn't claim when a feature was introduced, when it changed stage, or whether it existed in an earlier stage (e.g. *"it was introduced as alpha in v1.32"*, *"it is available behind a feature gate in your version"*) unless a retrieved chunk says so in plain words. If the user asks for the history, the assistant says the knowledge base doesn't contain it and points to the documentation for their release.
3. **Always offer what works.** When a feature may not be available, the assistant gives the alternative that works in the user's version, with a citation, and never presents the feature as usable on the user's cluster.

---

## R3 — Coverage policy (gray zone)

Some topics are out of scope but are **mentioned** in pages that are in scope: the *Service* page mentions Ingress, and the *Deployments* page mentions StatefulSets. The retriever will bring back those chunks, and the model will be tempted to answer halfway, filling the gaps from its own knowledge. Each question gets one of three coverage levels, decided from the retrieved chunks rather than from a fixed list of topics:

| Coverage | When | Behavior |
|---|---|---|
| **Full** | The retrieved chunks are mainly about the topic and answer the question. | Answer normally, with citations. |
| **Partial** | The topic is only **mentioned** in a chunk about something else (a passing reference, a link, a note), or the chunks answer only part of the question. | Say explicitly that the knowledge base **covers this topic only partially**. Give **only** what the retrieved passages say, with citations, and state clearly which part of the question is not covered. Don't fill the gap from the model's own knowledge. |
| **None** | No relevant chunk. | Answer *"not found in the knowledge base"* and, when possible, point to related topics that are covered. |

Known examples of partial coverage: Ingress (in *Service*) and StatefulSets (in *Deployments*). More will be gathered from the real chunks during ingestion.
