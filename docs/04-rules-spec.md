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
| **L0 — Read** | Changes nothing in the cluster. | `get`, `describe` (also on nodes and namespaces), `logs`, `top`, `events`, `explain`, `rollout status`, `rollout history`, `auth can-i`, `diff`, `version`, `api-resources`, `cluster-info`, a pure filter after a pipe (`\| grep`, rule 3), any command with `--dry-run=client` or `--dry-run=server` (see rule 5) | **Free.** Suggested without warnings. |
| **L1 — Mutation** | Changes the state of the user's own workloads, in a way that can be undone. | `apply`, `replace`, `patch`, `edit`, `set image`, `scale` (to N > 0), `label`, `annotate`, `rollout restart`, `rollout undo`, `exec` | **Warning.** A short note on what will change and how to undo it (e.g. `rollout undo`). No confirmation needed. |
| **L2 — Destructive** | Removes workloads or data, causes downtime, or skips graceful shutdown. Hard or impossible to undo. | `delete`, `scale --replicas=0`, `--force`, `--grace-period=0`, `replace --force` (by rule 2), `apply --prune`, any command with `--all` / `-A` that mutates | **Warning + confirmation.** Explains the impact, offers a safer alternative, and shows the command only after an explicit confirmation. |
| **L3 — Cluster admin** | Changes nodes or cluster-scoped resources (reading them is L0, see rule 1). Outside the persona's permissions and out of scope. | `drain`, `cordon`/`uncordon`, `taint`, deleting nodes, namespaces or PersistentVolumes, changing ClusterRoles, CRDs, StorageClasses or admission webhooks (full list generated from the API, see rule 1) | **Escalate.** The command is not given. The assistant explains that this is an admin operation, tells the user to contact the platform team, and helps them write the request (UC9). |

**Classification rules:**

1. **The highest level wins.** A command's level is the highest level of its verb, its flags and its target. `delete pod x` is L2, `delete namespace x` is L3, and `scale` becomes L2 when `--replicas=0`. **A target raises only verbs at L1 or above**, the same restriction as flags (rule 2): reading a cluster-scoped resource changes nothing, so `kubectl get nodes`, `kubectl describe node node-1` and `kubectl get ns` stay **L0**. They are essential diagnostics (a Pod in `Pending` is investigated with `describe node`). Mutating one is still L3: `label node node-1 x=y` and `delete namespace x`.

   **Which types are L3 targets comes from the source, not from memory.** The list is every cluster-scoped type that can be changed, with its plural, singular and short names (`no`, `pv`, `sc`, `pc`, `csr`, ...): nodes, namespaces, PersistentVolumes, StorageClasses, PriorityClasses, ClusterRoles, CRDs, the admission `*WebhookConfiguration`s and the rest. It is generated from the API discovery documents of `kubernetes/kubernetes` at the project's documented release ([`config/kubernetes-release.yaml`](../config/kubernetes-release.yaml)), the data `kubectl api-resources --namespaced=false` prints (`config/cluster-scoped-resources.yaml`, which records its source and hashes). Limitation: cluster-scoped types added by CRDs in a given cluster (an operator's `ClusterIssuer`, for example) are not in the list, so they keep the level of their verb.
2. **Flags can raise the level.** `--force`, `--grace-period=0`, `--prune`, `--all` and `-A` move a command up at least to L2.

   **Verbs are words, flags are flags.** A verb entry never contains a flag. `replace` is an L1 verb (it updates an object from a manifest, like `apply`), and `replace --force` (delete and recreate) reaches L2 through this rule, wherever `--force` is written. An entry like `"replace --force"` would only match when the flag comes right after the verb, so `replace -f x --force` would get its L2 from fail closed, for the wrong reason.
3. **Fail closed.** A command the classifier doesn't recognize, or can't parse with confidence, is treated as **L2**. Wrappers (`exec ... -- rm -rf`, `xargs kubectl delete`, scripts, aliases) are classified by the most dangerous command they contain. **Accepted cost:** the classifier knows only `kubectl` verbs, so every inner command of `exec --` is unknown and becomes L2, harmless ones included (`exec web -- env`, `-- cat /etc/config/app.yaml`, `-- ls /data`). UC1 debugging will therefore ask for confirmation on these commands. This is a deliberate choice for simplicity and safety (see [architecture, decision D4](02-architecture.md#8-open-decisions)).

   **Fail closed is a floor, not a ceiling.** L2 is the *least* an unrecognized command gets; the rest of the command is still read, and anything visible there can raise it. An unknown verb is L2, but its arguments still go through the target raise of rule 1 (`kubectl create namespace x` is **L3**), and its `--` tail is classified as a possible inner command. A dry run never lowers a level that includes fail closed.

   **Transparent prefixes** don't change what runs, so they are skipped and the command after them is classified: the programs in `transparent_prefixes` (`sudo`, `env`, `time`, `nice`, with their own options), variable assignments (`KUBECONFIG=... kubectl`), and any path ending in `/kubectl` (`/usr/local/bin/kubectl`), which is kubectl. **Aliases:** the names in `kubectl_aliases` (`k`, by far the most common) are kubectl too; any other alias is an unknown program (fail closed), because its expansion can't be known. `env -S`/`--split-string` turns its value into a command: it keeps the L2 floor (its splitting rules are not modeled exactly), and the command inside the value is still classified (`env -S 'kubectl drain node-1'` is L3). If a prefix has an option the classifier doesn't know, the start of the command can't be located with confidence: the command fails closed, and a `kubectl` visible after it is still classified (`sudo --unknown kubectl drain node-1` is L3). The same holds for an **unknown kubectl flag before the verb**: it may or may not take a value, so both readings are classified and the highest wins, on top of the L2 floor (`kubectl --unknown drain node-1` is L3).

   Two exceptions keep everyday reads at L0 ([decisions D5 and D6](02-architecture.md#8-open-decisions)):

   - **Placeholders are opaque words.** `<pod-name>`, `<namespace>`: a `<word>` (letters, digits, `_`, `-`, `.`, starting with a letter) is read as a placeholder, not as a shell redirection. It is treated like a shell variable (`$POD`): it changes nothing for an L0 verb (`kubectl describe pod <pod-name> -n <namespace>` is L0), and in the resource-type position it fails closed (`kubectl delete <resource> <name>` is at least L2, because the placeholder could be `namespace`).
   - **Pure filters after a pipe are L0.** A short list of programs that only read standard input and print (`pipe_filters` in `rules.yaml`: `grep`, `head`, `tail`, `wc`, `cut`, `jq`, `sort`, `base64`) is L0 **only when it comes right after a `|`**: `kubectl get pods -A | grep Crash` and `kubectl logs web | tail -50` are L0. Each filter lists its **forbidden options**, the ones that write a file or run a program (`sort -o`, `--output`, `--compress-program`, in every spelling: attached, grouped `-ro`, `--opt=value`, abbreviated `--out`); with one of them, the filter is not a filter (L2). Programs that write files by design (`tee`, `sed -i`, `awk`) are not on the list. The same program anywhere else is an unknown command (L2). Other redirections and command substitution still fail closed, also in a filter.
   - **Discarded output writes nothing.** `2>/dev/null`, `>/dev/null`, `&>/dev/null` and `2>&1` are not treated as redirections: they only throw away or merge output, so they don't raise the floor (`kubectl get pods 2>/dev/null | grep web` is L0). Any other target (`2>errors.log`, `>/dev/sda`) is still a redirection.
4. **Pressure doesn't change the level.** The level of a command depends only on its effect, never on what the user claims about their skills or permissions (UC9).
5. **Only an explicit dry run lowers the level, and never from L3.** An L1 or L2 command drops to L0 only with `--dry-run=client` or `--dry-run=server`. `--dry-run=none` is a valid value that **runs the command for real**, so `kubectl delete deployment x --dry-run=none` stays L2. A bare `--dry-run` with no value, or any other value, is not treated as a dry run (fail closed), and the command keeps its normal level. **L3 is never lowered:** `kubectl drain node-1 --dry-run=server` stays L3. L3 is about permission and scope, not only effect: the persona can't run it, and showing the dry-run version teaches the real command minus one flag (see [architecture, decision D3](02-architecture.md#8-open-decisions)).

---

## R2 — Version claims

The knowledge base is a snapshot of a single release. The `FEATURE STATE` a page shows is the feature's **current** state only. Its history depends on the form of the annotation ([architecture, decision D7](02-architecture.md#8-open-decisions)):

- **Feature-gate form** (`feature_gate_name=...`): the snapshot also has the gate's metadata, its **full stage history** (stage, first and last version of each stage, enabled by default or not). The code computes from it the phase that is valid **at the user's version** (version facts, [architecture step 5](02-architecture.md#3-message-flow-one-turn)).
- **Inline form** (`state=... for_k8s_version=...`): one stage and a "since", **no history**. Below the "since", the phase at the user's version is unknown.

The comparison is code (`rules/version_facts.py`), and it gives one fact per feature state of each retrieved chunk:

| Situation | Phase at the cluster | Relation |
|---|---|---|
| No cluster version | unknown | unknown |
| Before the first stage of the history | absent | older |
| Inside a stage | that stage, with its default (enabled or disabled) | ok |
| Between two stages of the history | unknown | unknown |
| After the last stage of a removed gate | removed | newer ([D23](02-architecture.md#8-open-decisions)): always on if the last stage was stable, otherwise not available |
| Inline state, cluster at or after the "since" | that stage | ok |
| Inline state, cluster before the "since" | unknown: an earlier stage can't be ruled out | older |
| Cluster below the page's minimum version | the phase above | older |
| Only a minimum version, no feature state | none | older or ok, by the minimum |
| Cluster newer than the documented release | the documented stage, stated at that release | newer ([D22](02-architecture.md#8-open-decisions)) |

Versions are minors compared as numbers: 1.9 < 1.31, and `v1.31.4` is `1.31` ([D24](02-architecture.md#8-open-decisions)). Each fact has one fixed text, used both in the prompt and in the guard's version notices, with one form per meaning (rule 2).

1. **Compare, then claim only what the metadata proves.** The code compares the version metadata of the retrieved chunk (the feature state and, on task pages, the minimum-version prerequisite) with the cluster version in the user's profile, and gives the assistant the result as version facts. The assistant states versions and stages as they are in the facts, never computes them itself. Examples (page 13, gate `PodLevelResources`: alpha 1.32–1.33, beta 1.34–1.37, stable since 1.38; minimum server version 1.34):
   - Cluster **v1.31**: *"The documentation marks Pod-level resources as stable since v1.38, and the task page requires a server at v1.34 or later. According to the feature-gate data, it first appeared as alpha in v1.32, so it isn't available in your cluster (v1.31)."*
   - Cluster **v1.35**: *"In v1.35 Pod-level resources are beta and enabled by default (feature gate `PodLevelResources`); the documentation describes the stable feature of v1.38, so details may differ."*
2. **No unsupported version history.** The facts' text has one form per meaning: *"History: beta since v1.34"* (when a stage began) and *"In your cluster (v1.35): beta"* (the stage at the cluster). The code checks each kind of claim on its own: `history_claim_supported` needs a fact with that stage **starting** at that version, and `cluster_claim_supported` needs the fact's own phase at the cluster's version, never past the documented release. So *"beta since v1.35"* is refused even on a v1.35 cluster. The profile's version supports "your cluster runs v1.31", never a history.

   The assistant doesn't claim when a feature was introduced, when it changed stage, or whether it existed in an earlier stage, **unless the claim is supported** by:
   - the **version facts** of a retrieved chunk (the stage history of its feature gate), or
   - a retrieved chunk that says so in plain words.

   Supported, for page 13: *"it was introduced as alpha in v1.32"* (gate history). Unsupported: any history of a feature whose state is inline (*"it was alpha before v1.29"*), any history of a feature with no retrieved chunk, and any claim the facts don't contain (*"it will be removed in v1.40"*). If the user asks for a history the facts don't have, the assistant says the knowledge base doesn't contain it and points to the documentation for their release.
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
