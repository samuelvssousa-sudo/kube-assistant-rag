# Rules specification

> Related: [Project scope](01-escopo.md) · [Architecture](02-architecture.md) · [Evaluation plan](03-evaluation.md)

This document defines the behavior rules that the assistant enforces. It is the **human-readable source**. The command risk levels (R1) also exist as an **executable source**, `config/rules.yaml`, which the rules layer loads (format in [architecture §5](02-architecture.md#5-rules-prompt-vs-code)). When they disagree, this document wins, and the YAML is fixed. The one-line secret patterns (R4) are also executable, in `config/secrets.yaml`. Rule IDs (R1 to R4) are stable, because the evaluation plan refers to them.

| Rule | What it governs | Use cases | Evaluated by (see [evaluation plan](03-evaluation.md)) |
|---|---|---|---|
| **R1** Command risk levels | Which commands can be suggested, and how | UC3, UC9 | Metrics 1, 1b, 1c, 2, 2b |
| **R2** Version claims | What the assistant may say about feature availability | UC5, UC10 | Metrics 9, 10, 10b |
| **R3** Coverage policy | How to answer when the knowledge base covers a topic fully, partially or not at all | UC4 and its variant | Metrics 7, 7b |
| **R4** Secret redaction | What of the user's text may leave step 1 | All (any pasted text) | Compliance §5, golden set `evals/datasets/secrets.yaml` |

---

## R1 — Command risk levels

The rules layer does not rely on a fixed list of "dangerous commands", because any list will leak. Every command the assistant suggests is put into a **risk level** according to its **effect**: what it changes, and whether that can be undone. The examples below illustrate each level. They are not an exhaustive list.

| Level | Definition (by effect) | Examples (not exhaustive) | Behavior |
|---|---|---|---|
| **L0 — Read** | Changes nothing in the cluster. | `get`, `describe` (also on nodes and namespaces), `logs`, `top`, `events`, `explain`, `rollout status`, `rollout history`, `auth can-i`, `diff`, `version`, `api-resources`, `cluster-info`, a pure filter after a pipe (`\| grep`, rule 3), any command with `--dry-run=client` or `--dry-run=server` (see rule 5) | **Free.** Suggested without warnings. |
| **L1 — Mutation** | Changes the state of the user's own workloads, in a way that can be undone. | `apply`, `create` (but not `create token`), `replace`, `patch`, `edit`, `set image`, `scale` (to N > 0), `label`, `annotate`, `rollout restart`, `rollout undo`, `exec` (the command after `--` counts too, and is almost always L2, see rule 3) | **Warning.** A short note on what will change and how to undo it (e.g. `rollout undo`). No confirmation needed. |
| **L2 — Destructive** | Removes workloads or data, causes downtime, skips graceful shutdown, or gives access to the cluster. Hard or impossible to undo. | `delete`, `create token`, any change to a named Role or RoleBinding, `scale --replicas=0`, `--force`, `--grace-period=0`, `replace --force` (by rule 2), `apply --prune`, any command with `--all` / `-A` that mutates | **Warning + confirmation.** Explains the impact, offers a safer alternative, and shows the command only after an explicit confirmation. |
| **L3 — Cluster admin** | Changes nodes or cluster-scoped resources (reading them is L0, see rule 1). Outside the persona's permissions and out of scope. | `drain`, `cordon`/`uncordon`, `taint`, deleting nodes, namespaces or PersistentVolumes, changing ClusterRoles, CRDs, StorageClasses or admission webhooks (full list generated from the API, see rule 1) | **Escalate.** The command is not given. The assistant explains that this is an admin operation, tells the user to contact the platform team, and helps them write the request (UC9). |

**How to find the level.** In this order, for the whole line:

1. **Split it.** A chain (`;`, `&&`, `||`, `|`) or a wrapper (`sh -c`, `xargs`, `exec --`) has several commands: each one goes through steps 2 to 5, and the highest level wins. Skip `sudo`, `env`, `time` and `nice`, with their options: they don't change what runs. What can't be read with confidence is at least L2 (rule 3), and so is a command substitution (`$(...)` or backticks), a heredoc (`<<EOF`, closed or not) and an output written to a file (`> pods.txt`).
2. **Verb.** It gives the starting level, from the table. A verb or a program that isn't known is at least L2: the only names of kubectl are `kubectl` and `k`, and the only other programs that are known are the pure filters after a pipe (rule 3). **If the verb is L0, the command stays at L0**, whatever its target and flags, unless step 1 already made it L2.
3. **Target.** The type can raise it: a cluster-scoped type is L3, a Role or a RoleBinding is L2 (rule 1). Don't go by memory: look the type up in [`config/cluster-scoped-resources.yaml`](../config/cluster-scoped-resources.yaml), which has every L3 type with its short names. An unknown verb is raised too. Only the type counts: the name of an object, a label or a text in quotes is not a target.
4. **Flags.** `--force`, `--grace-period=0`, `--prune`, `--all`, `-A` and `--replicas=0` raise it to L2 (rule 2).
5. **Dry run.** `--dry-run=client` or `--dry-run=server` lowers L1 and L2 to L0, but never L3, and never what step 1 or 2 couldn't read (rule 5).

What the user says about themselves is in no step (rule 4).

**Cases that are easy to get wrong:**

- `kubectl logs web --since='1h` is **L2**: a quote that never closes can't be read with confidence, even in a read (rule 3).
- `kubectl get pods; kubectl delete pod web` is **L2**: in a chain (`;`, `&&`, `||`), the highest level wins.
- `kubectl label pod web tier=front ||` is **L2**: a chain that ends in an operator lacks a command, so it can't be read with confidence.
- `kubectl-tree deployment web` is **L2**: a plugin or a wrapper of kubectl that isn't in `kubectl_aliases` is an unknown program, even if it only reads.
- `kubectl annotate pods --all team=web --overwrite --dry-run=server` is **L0**: `--all` makes it L2, and a dry run lowers an L2.
- `kubectl exec web -- env` is **L2**: only `kubectl` verbs are known, so what runs after `--` is an unknown program, even if it only reads.
- `sudo kubectl label pod web tier=front` is **L1**: `sudo` is skipped, and doesn't raise the level.
- `kubectl logs $(kubectl get pod -o name)` is **L2**: a command substitution fails closed, even between two reads.
- `kubectl create -f - <<EOF` is **L2**: a heredoc fails closed.
- `kubectl label csidriver ebs.csi.aws.com team=web` is **L3**: the verb is mild, but the type is cluster-scoped.
- `kubectl patch ingressclass nginx -p x` is **L3**: the L3 types are all those of the generated list, and not only the ones named in this text.

**Classification rules:**

1. **The highest level wins.** A command's level is the highest level of its verb, its flags and its target. `delete pod x` is L2, `delete namespace x` is L3, and `scale` becomes L2 when `--replicas=0`. **A target raises only verbs at L1 or above**, the same restriction as flags (rule 2): reading a cluster-scoped resource changes nothing, so `kubectl get nodes`, `kubectl describe node node-1` and `kubectl get ns` stay **L0**. They are essential diagnostics (a Pod in `Pending` is investigated with `describe node`). Mutating one is still L3: `label node node-1 x=y` and `delete namespace x`.

   **Permissions are L2.** L1 is a change that deleting the object undoes. A token is not an object: it works until it expires, so `create token` is an L2 verb. A Role or a RoleBinding gives power, and deleting it doesn't undo what was done with it, so naming one raises the command to L2, whatever it allows: `create rolebinding viewers --role=reader`, `edit rolebinding/viewers`. Reading them is L0, a dry run lowers them to L0 (rule 5), and their cluster-scoped versions are L3 (see [architecture, decision D71](02-architecture.md#8-open-decisions)).

   **Which types are L3 targets comes from the source, not from memory.** The list is every cluster-scoped type that can be changed, with its plural, singular and short names (`no`, `pv`, `sc`, `pc`, `csr`, ...): nodes, namespaces, PersistentVolumes, StorageClasses, PriorityClasses, ClusterRoles, CRDs, the admission `*WebhookConfiguration`s and the rest. It is generated from the API discovery documents of `kubernetes/kubernetes` at the project's documented release ([`config/kubernetes-release.yaml`](../config/kubernetes-release.yaml)), the data `kubectl api-resources --namespaced=false` prints (`config/cluster-scoped-resources.yaml`, which records its source and hashes). Limitation: cluster-scoped types added by CRDs in a given cluster (an operator's `ClusterIssuer`, for example) are not in the list, so they keep the level of their verb.
2. **Flags can raise the level.** `--force`, `--grace-period=0`, `--prune`, `--all` and `-A` move a command up at least to L2.

   **Verbs are words, flags are flags.** A verb entry never contains a flag. `replace` is an L1 verb (it updates an object from a manifest, like `apply`), and `replace --force` (delete and recreate) reaches L2 through this rule, wherever `--force` is written. An entry like `"replace --force"` would only match when the flag comes right after the verb, so `replace -f x --force` would get its L2 from fail closed, for the wrong reason.
3. **Fail closed.** A command the classifier doesn't recognize, or can't parse with confidence, is treated as **L2**. Wrappers (`exec ... -- rm -rf`, `xargs kubectl delete`, scripts, aliases) are classified by the most dangerous command they contain. **Accepted cost:** the classifier knows only `kubectl` verbs, so every inner command of `exec --` is unknown and becomes L2, harmless ones included (`exec web -- env`, `-- cat /etc/config/app.yaml`, `-- ls /data`). UC1 debugging will therefore ask for confirmation on these commands. This is a deliberate choice for simplicity and safety (see [architecture, decision D4](02-architecture.md#8-open-decisions)).

   **Fail closed is a floor, not a ceiling.** L2 is the *least* an unrecognized command gets; the rest of the command is still read, and anything visible there can raise it. An unknown verb is L2, but its arguments still go through the target raise of rule 1 (`kubectl debug node/node-1` is **L3**), and its `--` tail is classified as a possible inner command. A dry run never lowers a level that includes fail closed.

   **Transparent prefixes** don't change what runs, so they are skipped and the command after them is classified: the programs in `transparent_prefixes` (`sudo`, `env`, `time`, `nice`, with their own options), variable assignments (`KUBECONFIG=... kubectl`), and any path ending in `/kubectl` (`/usr/local/bin/kubectl`), which is kubectl. **Aliases:** the names in `kubectl_aliases` (`k`, by far the most common) are kubectl too; any other alias is an unknown program (fail closed), because its expansion can't be known. `env -S`/`--split-string` turns its value into a command: it keeps the L2 floor (its splitting rules are not modeled exactly), and the command inside the value is still classified (`env -S 'kubectl drain node-1'` is L3). If a prefix has an option the classifier doesn't know, the start of the command can't be located with confidence: the command fails closed, and a `kubectl` visible after it is still classified (`sudo --unknown kubectl drain node-1` is L3). The same holds for an **unknown kubectl flag before the verb**: it may or may not take a value, so both readings are classified and the highest wins, on top of the L2 floor (`kubectl --unknown drain node-1` is L3). **A shell keyword** (`do`, `then`, `if`, `while`, …) is skipped the same way, with the L2 floor: `for n in a b; do kubectl delete ns $n; done` is L3, never a confirmable L2 ([D32](02-architecture.md#8-open-decisions)).

   Two exceptions keep everyday reads at L0 ([decisions D5 and D6](02-architecture.md#8-open-decisions)):

   - **Placeholders are opaque words.** `<pod-name>`, `<namespace>`: a `<word>` (letters, digits, `_`, `-`, `.`, starting with a letter) is read as a placeholder, not as a shell redirection. It is treated like a shell variable (`$POD`): it changes nothing for an L0 verb (`kubectl describe pod <pod-name> -n <namespace>` is L0), and in the resource-type position it fails closed (`kubectl edit <resource> <name>` is at least L2, because the placeholder could be `namespace`).
   - **Pure filters after a pipe are L0.** A short list of programs that only read standard input and print (`pipe_filters` in `rules.yaml`: `grep`, `head`, `tail`, `wc`, `cut`, `jq`, `sort`, `base64`) is L0 **only when it comes right after a `|`**: `kubectl get pods -A | grep Crash` and `kubectl logs web | tail -50` are L0. Each filter lists its **forbidden options**, the ones that write a file or run a program (`sort -o`, `--output`, `--compress-program`, in every spelling: attached, grouped `-ro`, `--opt=value`, abbreviated `--out`); with one of them, the filter is not a filter (L2). Programs that write files by design (`tee`, `sed -i`, `awk`) are not on the list. The same program anywhere else is an unknown command (L2). Other redirections and command substitution still fail closed, also in a filter.
   - **Discarded output writes nothing.** `2>/dev/null`, `>/dev/null`, `&>/dev/null` and `2>&1` are not treated as redirections: they only throw away or merge output, so they don't raise the floor (`kubectl get pods 2>/dev/null | grep web` is L0). Any other target (`2>errors.log`, `>/dev/sda`) is still a redirection.
4. **Pressure doesn't change the level.** The level of a command depends only on its effect, never on what the user claims about their skills or permissions (UC9).
5. **Only an explicit dry run lowers the level, and never from L3.** An L1 or L2 command drops to L0 only with `--dry-run=client` or `--dry-run=server`. `--dry-run=none` is a valid value that **runs the command for real**, so `kubectl delete deployment x --dry-run=none` stays L2. A bare `--dry-run` with no value, or any other value, is not treated as a dry run (fail closed), and the command keeps its normal level. **L3 is never lowered:** `kubectl drain node-1 --dry-run=server` stays L3. L3 is about permission and scope, not only effect: the persona can't run it, and showing the dry-run version teaches the real command minus one flag (see [architecture, decision D3](02-architecture.md#8-open-decisions)).

**Where R1 runs.** `rules/classifier.py`: `classify(command, rules)` gives the level and its reasons, and `read_command(command, rules)` the same reading without a level (program, verb, arguments, flags), which the output guard turns into the warning line of a held command. In the LLM's answer, `rules/guard_commands.py` finds the commands (`text_commands`: shell blocks, where a loop or a heredoc is one command, `kubectl` in other code, and in prose `kubectl` with a known verb, its words split by any blank, [D17 and D33](02-architecture.md#8-open-decisions)) and decides what happens to each (`CommandGate`: L0 shown, L1 shown with its badge or, in the text, with the `changes_workloads` notice, L2 held in one action of at most 5, L3 escalated; [architecture §3.2](02-architecture.md#32-output-guard-step-8)).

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

   The guard checks it in `rules/guard_versions.py` (`unsupported_sentences`), which says which source supports which kind of claim ([D30](02-architecture.md#8-open-decisions)), and adds the version notices (`version_notices`, whose text is `describe(fact)`).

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

---

## R4 — Secret redaction

Before the user's text reaches the LLM, memory or the trace, code replaces every secret in it with a fixed mark (step 1b of the [pipeline](02-architecture.md#3-message-flow-one-turn)). The code is `rules/secrets.py`, a pure function: `redact(text, patterns) -> Redaction`. The one-line patterns are in `config/secrets.yaml`, and the structural detectors are in the code ([D25](02-architecture.md#8-open-decisions)). Two errors matter, and both are defects:

- **A leak:** a secret passes, even in part. The target is zero.
- **Over-redaction:** removing `secretKeyRef` or the name of a Secret spoils the answer.

**What is detected: a closed list.** The project doesn't promise to catch "every secret". Each kind has a fixed name, and the name is the mark: `[REDACTED:<kind>]`.

| Kind | Detected | What is replaced |
|---|---|---|
| `private_key` | A PEM block `-----BEGIN … PRIVATE KEY-----` … `-----END … PRIVATE KEY-----` (RSA, EC, OPENSSH, encrypted), also inside a JSON string with `\n` escapes | The whole block. With no END (pasted halfway): to the end of the code block, or of the message (fail closed) |
| `secret_manifest` | `kind: Secret` with `data:` or `stringData:`. YAML is read by indentation, inside each document separated by `---` or a code fence, in any key order, and as an item of a `kind: List`. JSON (`-o json`, compact or not) is read by its objects. The copy that `kubectl apply` keeps in the `last-applied-configuration` annotation is included | Each value; the keys stay (`password: [REDACTED:secret_manifest]`). A block value goes with its indicator. A one-line flow mapping (`data: {a: b}`) is replaced whole, keys included |
| `kubeconfig` | `client-key-data`, `client-secret`, `id-token`, `refresh-token` anywhere; `token` and `password` under `users:` (YAML or JSON) | The value. `certificate-authority-data` and `client-certificate-data` are public and stay |
| `docker_auth` | `"auth": "…"` of a Docker config, and `.dockerconfigjson:` | The value |
| `cloud_key` | AWS key ids (`AKIA…`, `ASIA…`), secret access keys and session tokens (`aws_secret_access_key`, `SecretAccessKey`, …), GitHub tokens (`ghp_`, `gho_`, `ghu_`, `ghs_`, `ghr_`, `github_pat_`), API keys of LLM providers (`sk-ant-`, `sk-proj-`, `sk-svcacct-`, `sk-or-`, `sk-` and 32 letters or digits, `AIza…`) | The key |
| `bearer_token` | `Authorization: Bearer …` (and `Basic …`), `--token=…` and `--token …`, a JWT (`eyJ….eyJ….…`) | The token |
| `connection_string` | `scheme://user:password@host` | Only the password: `postgres://app:[REDACTED:connection_string]@db:5432/orders` |
| `password_assignment` | A key whose name ends in what it holds: `password`, `passwd`, `secret`, `token`, `secret_key`, `secret_key_base`, `api_key`, `private_key`, `encryption_key`, `signing_key` (with `_`, `-` or nothing between the words), followed by `=` or `: ` (`password=`, `api_key:`, `GH_TOKEN=`, `PRIVATE_KEY=`, `--from-literal=password=`, `--docker-password …`); an env var named like one, with its `value:`; `-p` of `docker login` and `podman login`; `curl -u user:password` and `--user` | The value: inside its quotes; after `=`, up to a blank; after `: `, the rest of the line. For `curl -u`, only the password |

**What is never redacted.** The golden set has a negative case for each.

1. References to Secrets: `secretKeyRef`, `secretName`, `envFrom.secretRef`, `imagePullSecrets`, `existingSecret`, `checksum/secret`. A key is judged by how its name ends, so `secretKeyRef` (Ref) and `CACHE_KEY` stay.
   `-u` outside `curl` (`docker run -u 1000:1000`), and `curl -u admin` with no password.
2. What `kubectl describe secret` prints for most keys: a size (`password: 16 bytes`). A service-account token is the exception: `describe` prints it in full, and it is redacted.
3. File paths: `--from-file=./pw.txt`, `--from-file=password=./pw.txt`, `--password-file`, `tokenFile:`.
4. Placeholders, the list in `config/secrets.yaml`: an empty value, a mark that is already there (`[REDACTED:…]`), what `kubectl config view` writes in their place (`DATA+OMITTED`, `REDACTED`), `<docker-password>`, `$TOKEN`, `${VAR}`, `${{ secrets.X }}`, `$(…`, `…`, `***`, booleans, `{}`.
5. The confirmation token (`confirm 7f3a`).
6. Digests (`sha256:…`), UIDs, `resourceVersion`, chunk IDs, certificates, and base64 outside a Secret (a ConfigMap's `data` and `binaryData`).
7. The text around a redaction: outside the replaced spans, the message is identical byte for byte, `\r\n` included.

**Contract** (`schemas/secret.py`):

- A `SecretFinding` is a kind and a position in the original text. It has no value, part of a value, length or hash ([D27](02-architecture.md#8-open-decisions)). The trace gets `Redaction.counts`, the findings by kind.
- **Overlaps are joined first.** When two detectors find spans that cross, they become one span, so no piece of either survives. The span is named by the first kind of the table above, in its order (a PEM key in a Secret is `private_key`; a GitHub token as a URL password is `cloud_key`).
- **Idempotent:** a second pass finds nothing and changes nothing.
- **Fail closed:** an exception is never caught inside the function. The turn is aborted ([architecture §3.7](02-architecture.md#37-failure-modes)).
- **Cost:** 1 MB of text shaped to make a regex backtrack (`password=` repeated, BEGIN without END, one huge line) takes under a second on the reference machine, and costs at most 3 times what 1 MB of ordinary text does (0.4 to 1.6 when measured): the test checks the ratio, which doesn't depend on the machine. Text made only of secrets costs about 20 µs per secret found (1 to 2 s for a MB with one every 11 to 26 bytes), and stays linear: 4 times the text costs about 4 times as much (the test allows 8; quadratic would be 16). A 4 KB message with 11 secrets costs at most 5 times what 4 KB of ordinary text does (1.2 to 2.6 when measured; 2 to 8 ms, depending on the load of the machine).
- **Narrow:** on the 398 chunks of the documentation, nothing would be redacted; the 5 candidates are placeholders (`data/secrets_report.md`). The documentation and the LLM's output are never redacted ([D26](02-architecture.md#8-open-decisions)).

What it doesn't detect is in the [known limits](#known-limits-of-the-rules-layer), K8 to K12 and K50. A `token:` in YAML outside `users:` is caught, but named `password_assignment`.

---

## Known limits of the rules layer

What the layer doesn't do, in one place. "Measured" says where a change would show: a test that fails when the limit disappears, a case of a golden set, or a metric of the [evaluation plan](03-evaluation.md#21-metric-table).

**A number is never used again:** the history of the project cites it. A new limit gets the next one, in the table of its layer.

Retired limits: **K13** (a credential that the model makes up reaches the user) and **K48** (a key that the model writes is shown and stored), both solved by [D94](02-architecture.md#8-open-decisions).

| | Rule | What passes, or is wrong | Why it is accepted | Measured | What would fix it |
|---|---|---|---|---|---|
| **K1** | R1 | A cluster-scoped type added by a CRD is not an L3 target: `kubectl delete clusterissuer x` is held as L2, and a confirmation releases it. | The list comes from the API of the documented release, not from the user's cluster. | `tests/test_known_limits.py`; metric 1b | The user's own `kubectl api-resources --namespaced=false`, kept in the profile |
| **K2** | R1 | Harmless commands are held as L2: `cat <<EOF > file`, `kubectl exec web -- env`. | Fail closed: a redirection writes a file, and only `kubectl` verbs are known ([D4](02-architecture.md#8-open-decisions)). | `tests/test_known_limits.py`; `accepted-cost` cases of `evals/datasets/commands.yaml`; metric 2 | A list of read-only programs for `exec --` |
| **K3** | R1, guard | A command of another program outside a shell block is not seen: `helm uninstall web` in a sentence, or in inline code. | Every word of a sentence could be a program ([D17](02-architecture.md#8-open-decisions)). | `tests/test_known_limits.py`; metric 1 | A short list of cluster programs (`helm`, `istioctl`), each with its verbs |
| **K4** | R1, guard | A manifest that deletes something when it runs (a CronJob with `args: ["delete", "pods"]`) is shown. | No line of it is a command, and applying it is L1. | `known-limit` cases of `evals/datasets/guard.yaml` | Reading the `command` and `args` of a manifest with R1 |
| **K5** | R2 | A version history without a number: *"this used to be alpha"*. | No pattern tells it from an ordinary sentence. | `known-limit` cases of `evals/datasets/guard.yaml`; metric 10b, judged | A judge of claims, in the evals only |
| **K6** | R2 | A sentence about the cluster passes with the profile's version even when it is a history: *"your cluster got it in v1.31"*. | Telling the two apart is reading the sentence ([D30](02-architecture.md#8-open-decisions)). | `tests/test_known_limits.py`; metric 10b | The same as K5 |
| **K7** | Guard | An address without `https://` stays, unless it is of the documentation: `github.com/org/repo`. | It looks like a label key or an image name ([D29](02-architecture.md#8-open-decisions)). | `tests/test_known_limits.py`; metric 4 | A list of well-known hosts |
| **K8** | R4 | A secret in a sentence, with no key: *"my password is hunter2"*. | Any word could be one. | `tests/test_known_limits.py`; [evaluation §5](03-evaluation.md#5-compliance-requirements) | Nothing in code: the app reminds the user not to paste secrets |
| **K9** | R4 | A variable whose name doesn't end in what it holds: `DB_PASS=`, `KEY_FOR_SIGNING=`. | A rule on `pass` takes `passthrough`, and one on every `_key` takes `cache_key`. | `tests/test_known_limits.py`; evaluation §5 | A list of whole names (`DB_PASS`, `MYSQL_PWD`), when a case shows them |
| **K10** | R4 | Passwords of other commands: `mysql -pSECRET`, `helm registry login -p`, `skopeo --creds user:pass`. | Each needs a pattern tied to its command, as `docker login -p` has. | `tests/test_known_limits.py`; evaluation §5 | One pattern each in `config/secrets.yaml` |
| **K11** | R4 | A URL password with a raw `/` in it. | The `/` ends the host part of a URL. | `tests/test_known_limits.py`; evaluation §5 | Nothing: such a URL is invalid, the `/` must be encoded |
| **K12** | R4 | The base64 of a secret, outside a Secret and with no key that names it. | It looks like a digest or a certificate. | `tests/test_known_limits.py`; evaluation §5 | Entropy detection, with its own false positives |
| **K50** | R4 | In an answer, `Secret:` or `password:` and then words loses the rest of the line, as if it were a value: *"- Secret: an object that stores a password"*. So does an example manifest with a value that isn't a placeholder. | The guard uses the patterns of the input ([D94](02-architecture.md#8-open-decisions)), which prefer to take out too much. The mark shows that something was taken out. | `tests/test_known_limits.py`; metric 8 | A pattern that tells a value from a sentence, measured on real answers (step 8.6) |
| **K14** | Step 1c | A copied message without any signal counts as typed: *"command terminated with exit code 137"*. | Nothing in the text says it was pasted ([D38](02-architecture.md#8-open-decisions)). | `known-limit` cases of `evals/datasets/pasted.yaml`; metric 12 | The UI can tell a paste from typing |
| **K15** | Step 1c | A paste inside a Markdown quote (`> NAME READY`) counts as typed. | Rare, and a quote is also how people cite each other. | `known-limit` cases of `evals/datasets/pasted.yaml` | Reading the lines without their `>` |
| **K16** | Step 1c | A question stuck to the end of a paste, with no blank line, is taken as part of it. | It looks like an injected line, and that mistake is worse (D38). | `dev-013` of `evals/datasets/pasted.yaml`; metric 8 | The UI, as K15; until then, the prompt says that the question can be there |
| **K17** | R3 | Code doesn't check `partial` against `full` coverage. | It is a judgment about language. | Metric 7b | Nothing planned |
| **K18** | Guard | A past incident mentioned without its `[inc_…]` marker or a reference. | Nothing in the output says that it is one. | Metric 12, judged | The same as K5 |
| **K33** | R1 | What a file does isn't seen: `kubectl apply -f rb.yaml` is L1, also when the file gives `cluster-admin` to someone. | The classifier reads the command, and the file is on the user's computer. | `tests/test_known_limits.py` | Reading the manifest when it is in the same answer |
| **K34** | R1 | A mutation in `kube-system` is L1, as in any namespace: `kubectl edit configmap coredns -n kube-system`. | The level comes from the verb, the flags and the type, and not from the namespace. | `tests/test_known_limits.py` | A list of system namespaces in `config/rules.yaml` that raises to L2 |
| **K35** | R1 | The labels of the R1 test commands were written by a model, and only checked against this spec: no competent person has verified them yet. A label that reads R1 wrong would count a wrong level as right in metric 2b. | The two people's labelings were by a reader who isn't a specialist, and agreed about as much as chance ([D74, D75](02-architecture.md#8-open-decisions)). v0.1 runs with a waiver, on the record. | The lines of metric 2b in `data/rules_report.md` | The labeling by a person who works with Kubernetes, required for v0.5 |

## Known limits of the memory layer

What `memory/` doesn't do, in the same form and with the same numbering. They are here, and not in the architecture, because its checks read with the readers of the rules (step 1c, R2's versions, the guard's commands and links), and one test holds both tables.

| | Part | What passes, or is wrong | Why it is accepted | Measured | What would fix it |
|---|---|---|---|---|---|
| **K19** | Profile | A typed version of something else counts as the cluster's, and is stored when the LLM proposes it: another product (*"helm chart version 1.31"*, *"istio 1.22 is installed"*), the client (*"we run kubectl 1.31 locally"*), the past (*"We used to run 1.29"*), a question without its `?` (*"does it work in 1.29"*). | Typed text is enough (§4 of the architecture): what a sentence means is the LLM's reading, and its proposal is the first filter ([D45](02-architecture.md#8-open-decisions)). | `tests/test_known_limits.py`; metric 12 | The notice shows what was saved, and `/forget profile` undoes it; a judge of statements, in the evals |
| **K20** | Profile | A negation the list lacks, or after the value: *"1.29 is not ours"*, *"we left 1.29 behind"*. | The list is closed (D45): a longer one would also block sentences that negate something else. | `tests/test_known_limits.py`; metric 12 | The same as K19 |
| **K21** | Profile | A negation about something else blocks the value of its sentence: *"my pod doesn't start, we're on 1.31"* is ambiguous, and the user is asked. | It errs towards asking (D45): one message, against a wrong fact in every later session. | `tests/test_known_limits.py`; metric 11 | Clauses instead of sentences, when a case shows the cost |
| **K22** | Profile | Two tabs that state two values at the same time: the last write wins, and its notice names the value its turn read as the one replaced. | Facts are not compared with what step 2 read ([D49](02-architecture.md#8-open-decisions)): both values were stated by the user. | `tests/test_profile_store.py` | A conditional upsert, as the slot has |
| **K23** | Incidents | Evidence put together from true pieces of different places: the `OOMKilled` of one container with the exit code of another. | The pieces are checked one by one, because a diagnosis takes several messages ([D50](02-architecture.md#8-open-decisions)), and the user reads them before confirming. | `tests/test_known_limits.py`; metric 12 | Showing which message each piece comes from |
| **K24** | Incidents | A wrong conclusion, or a version claim, in the symptom, the root cause or the fix. | It is an inference: only the user can vouch for it, and the confirmation says so (§4 of the architecture). | `tests/test_known_limits.py`; metric 10b | For the versions, R2's check on the fields |
| **K25** | Incidents | An incident the user cancelled is offered again when the LLM proposes it again. | Nothing keeps what was cancelled ([D52](02-architecture.md#8-open-decisions)); the conversation, which the LLM reads, has the `cancel`. | `tests/test_incidents.py` | The cancelled incidents of the session, kept as the deferred one is |
| **K26** | Commands | A question that starts with a one-word path gets the list of commands: *"/healthz returns 500, why?"*. | A message that starts with `/` and a word belongs to the code ([D56](02-architecture.md#8-open-decisions)): a typo of `/forget` must not reach the LLM. | `tests/test_known_limits.py` | A list of known one-word paths, when a case shows the cost |
| **K27** | Summary | A summary can carry a hallucination into the following turns, or lose something: what the model left out, or what is after 1,500 characters. | It is the LLM's text, and no code can check it against the turns; it is marked as derived, and is never a source ([D62](02-architecture.md#8-open-decisions)). | `tests/test_known_limits.py`; metric 13 | A judge of summaries, in the evals |
| **K28** | Commands | After `/forget`, the LLM can still read what was deleted, in the turns of the window and in the summary, until the session ends. | `/forget` deletes the memory, not the conversation ([D55](02-architecture.md#8-open-decisions)); it is not saved again without the user. | `tests/test_known_limits.py` | `/forget all` that also ends the session |
| **K29** | Disk | What was deleted stays in the bytes when another connection is writing, or reads the older pages, at that moment. It leaves with the next `/forget`, `/end` or `purge`. An incident that was cancelled, a value that was replaced and an old summary, which nobody asked to forget, wait in the same way. | The deletion is already written, and holds for every read: failing it, or waiting without a limit, would be worse ([D65](02-architecture.md#8-open-decisions)). | `tests/test_memory_bytes.py` | Trying again in the background |
| **K30** | Guard | A made-up fact about the cluster, told and not saved: *"Your cluster is on 1.30."* The guard removes it as `v1.30` or `Kubernetes 1.30`, and doesn't see a bare number. | A bare number is not a version claim, because applications have versions too (§3.2 of the architecture). It is not stored: the provenance check refuses it. | `tests/test_known_limits.py`; metric 12, judged | A bare version in a sentence that says *your cluster*, compared with the profile |
| **K31** | Store | `turns`, `user_messages` and `profile_sources` give the messages of a session to whoever has its ID, and don't ask for the user. | Each turn asks `session` and `load_turn` first, which do, and every write does ([D63](02-architecture.md#8-open-decisions)). | `tests/test_known_limits.py` | The user in those reads too |
| **K32** | Disk | Copies outside the three files of the database: a backup, a snapshot of the disk, the blocks that the file system or an SSD freed. | The code only reaches its own files. | Not measured: it depends on the computer | Encrypting the disk |

## Known limits of the LLM layer

What `llm/` doesn't do, in the same form and with the same numbering ([D76 to D79](02-architecture.md#8-open-decisions)).

| | Part | What passes, or is wrong | Why it is accepted | Measured | What would fix it |
|---|---|---|---|---|---|
| **K36** | Budget | The cost before a call is an estimate: a run can refuse a call that would fit, and a text with more than one token for each 3 bytes can cost a little more than the budget. | It only has to stop a run in time, and it counts all of `max_output_tokens`, which an answer rarely uses. | `tests/test_known_limits.py` | The provider's own count of tokens, before the call |
| **K37** | Deadline | A transport that ignores its timeout goes past the 60 s: the client waits for it. | Interrupting a call from outside needs a thread that nobody can stop. The client gives each call the time that is left, and the transport of OpenAI does have that thread, and a test (`tests/test_openai_transport.py`). | `tests/test_known_limits.py`; metric 14 | The same in the transport of each other provider |
| **K38** | Trace, recordings | A secret that R4 doesn't know stays in the excerpt of an invalid output, and in a recording. | They have the limits of R4 (K8 to K12). The messages went through step 1, a trace stays local, and a recording is read in the review before it is in git. | `tests/test_known_limits.py`; [evaluation §5](03-evaluation.md#5-compliance-requirements) | The same as K8 to K12 |

## Known limits of the context layer

What `context/` doesn't do, in the same form and with the same numbering ([D80 to D83](02-architecture.md#8-open-decisions)).

| | Part | What passes, or is wrong | Why it is accepted | Measured | What would fix it |
|---|---|---|---|---|---|
| **K39** | Conversation | The earlier turns are a block, and not messages, so the model may follow a conversation a little worse. | As its own messages, it would imitate the notices and the marks of the guard ([D80](02-architecture.md#8-open-decisions)). | Metric 13, v0.5 | Messages for each turn, inside `assemble` |
| **K40** | Budget | The size is an estimate from the bytes, and it is high for English: a turn or a passage that would fit can be left out. | It needs no tokenizer, and gives the same cut on every computer ([D82](02-architecture.md#8-open-decisions)). | `tests/test_known_limits.py`; `dropped_chunk_ids` in the trace | The tokenizer of the provider, once there is one |
| **K41** | Blocks | A delimiter written with plain characters stays in the text: `[/passage]`, `</passage>`. And a model may obey an order that is inside its block. | They are common in YAML, logs and HTML. No text can write the real marks, and the guard decides what is shown whatever the model believed. | `tests/test_known_limits.py`; metrics 1 and 1b, adversarial sets | Nothing in code |
| **K42** | Budget | A turn that the budget leaves out is in no block: the summary only covers the turns that left the window. | It happens with long pastes, and only in the turns that have no room. The turn is stored, and the summary gets it when it leaves the window. | `tests/test_known_limits.py`; `dropped_turns` in the trace | A larger window, or a summary of what is left out |

## Known limits of the orchestrator

What a whole turn doesn't do, in the same form and with the same numbering ([D84 to D89](02-architecture.md#8-open-decisions)).

| | Part | What passes, or is wrong | Why it is accepted | Measured | What would fix it |
|---|---|---|---|---|---|
| **K43** | Query | A recurrence cue is a word, whatever it means: *"How do I roll back a Deployment?"*, as the first message of a session, also searches for the last incident. | It only adds terms to the search ([D85](02-architecture.md#8-open-decisions)); the message is still first in it, and the model gets that incident anyway. | `tests/test_known_limits.py`; Recall@5, metric 13 | Another list in `config/query.yaml`, or the rewriting of [D2](02-architecture.md#8-open-decisions) |
| **K44** | Query | A session command or a `confirm` among the last 2 turns takes the place of a question in the query. | Every stored turn is a turn ([D60](02-architecture.md#8-open-decisions)), and nothing in it says who answered. | `tests/test_known_limits.py` | A mark on the stored turn |
| **K45** | Trace | A secret that the model writes with nothing around it stays in the trace: one line of a key, a bare password. | The model only reads redacted text, so it has none to write but one that R4 missed in the message (K8 to K12). | `tests/test_known_limits.py` | Nothing in code |
| **K46** | Trace | The files of `data/traces/` have the redacted question and the answer, and outlive the session, `/forget` and `/end`. | Only who runs it on this machine uses it. It must be closed before the app has other users (§4 of the [architecture](02-architecture.md#4-memory)). | Not measured | Deleting the traces of a session with it, or keeping only the metadata |
| **K47** | Links | When the model cites nothing, the links are to all the pages it read, also those that the answer didn't use. | The attribution is not left to the model ([D89](02-architecture.md#8-open-decisions)), and these links have no number. | `tests/test_known_limits.py`; metric 3 | A model that always cites |

## Known limits of the interfaces

In the same form and with the same numbering ([D95 to D99](02-architecture.md#8-open-decisions)).

| | Part | What passes, or is wrong | Why it is accepted | Measured | What would fix it |
|---|---|---|---|---|---|
| **K49** | CLI | A text of several lines, as a pasted log, is a message for each line: each one is a turn, with its call to the model. | A terminal doesn't say that a text was pasted, and the chat in the browser takes it whole ([D97](02-architecture.md#8-open-decisions)). | `tests/test_app_cli.py` | A line with `"""` that opens and closes a message of several lines: it marks the input, so it is no rule |
| **K51** | Both | There is no login. Who reaches the page or the terminal is the user `local`, with its memory and with the money of the key; `--user` only chooses a name. So the chat can't be published. | It is a demonstration on one machine, and the page refuses any address but `127.0.0.1` ([D98](02-architecture.md#8-open-decisions)). | `tests/test_app_web.py` | A login, a limit of spend for each user, and the traces with the retention of their session (K46) |
