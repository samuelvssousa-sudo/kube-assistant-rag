# Ingestion notes: what the source really looks like

> Related: [Project scope](01-escopo.md) · [Architecture](02-architecture.md) · [Evaluation plan](03-evaluation.md) · [Rules specification](04-rules-spec.md)

Written **before** any ingestion code (step 4). The parser and the chunker are designed from these
findings, not from what the rendered site seems to contain.

**Snapshot explored:** [`kubernetes/website`](https://github.com/kubernetes/website), branch `main`,
commit `674d4748c5431a8aceea30e883d35d1c4b1dba48` (2026-12-17). Every count below is over the 13
pages of the [scope](01-escopo.md) at that commit. The published pages (kubernetes.io) were
downloaded the same day to compare anchors and rendered text.

## 0. The 13 files

The URL mirrors the path under `content/en/docs/`, with `.md` added. All 13 were checked one by one;
none is an `_index.md` or a page bundle.

| # | Page | File (under `content/en/docs/`) | `content_type` | Lines |
|---|---|---|---|---|
| 1 | Pod Lifecycle | `concepts/workloads/pods/pod-lifecycle.md` | concept | 925 |
| 2 | Configure Liveness, Readiness and Startup Probes | `tasks/configure-pod-container/configure-liveness-readiness-startup-probes.md` | task | 410 |
| 3 | Resource Management for Pods and Containers | `concepts/configuration/manage-resources-containers.md` | concept | 786 |
| 4 | Images | `concepts/containers/images.md` | concept | 589 |
| 5 | Deployments | `concepts/workloads/controllers/deployment.md` | concept | 1546 |
| 6 | Service | `concepts/services-networking/service.md` | concept | 1115 |
| 7 | Debug Pods | `tasks/debug/debug-application/debug-pods.md` | task | 197 |
| 8 | Debug Running Pods | `tasks/debug/debug-application/debug-running-pod.md` | task | 894 |
| 9 | Debug Services | `tasks/debug/debug-application/debug-service.md` | task | 699 |
| 10 | ConfigMaps | `concepts/configuration/configmap.md` | concept | 336 |
| 11 | Configure a Pod to Use a ConfigMap | `tasks/configure-pod-container/configure-pod-configmap.md` | task | 933 |
| 12 | Assign Memory Resources to Containers and Pods | `tasks/configure-pod-container/assign-memory-resource.md` | task | 365 |
| 13 | Assign Pod-level CPU and memory resources | `tasks/configure-pod-container/assign-pod-level-resources.md` | task | 298 |

Pages read in full in raw form: Pod Lifecycle (concept), Assign Pod-level CPU and memory resources
(task), Debug Pods (debug).

**Page structure.** Every file has YAML front matter (`title` and `content_type` on all 13,
`weight` on 12; also `reviewers`, `description`, `feature`, `api_metadata`, `math`, ...). The body
is split by HTML comments that the page layout uses: `<!-- overview -->` (13 pages), `<!-- body -->`
(8), `<!-- steps -->` (4), `<!-- discussion -->` (1). Text before the first `##` (the overview) has
no heading, so it has no anchor of its own: it is labeled with the pseudo-anchor **`_overview`**
([architecture §2](02-architecture.md#2-modules-and-responsibilities)). It often holds more than an
introduction: the Service definition (`glossary_definition`) and page 13's `feature-state` are there. Other HTML comments are editorial notes, not content
(Debug Pods: `<!-- TODO: Now that #11914 is merged, this advice may need to be updated -->`).

## 1. Which shortcodes appear?

There are two syntaxes. `{{< name >}}`: the inner text is passed as is. `{{% name %}}`: the inner
text is rendered as Markdown first. The complete list across the 13 pages:

| Shortcode | Syntax | Uses (pages) | What it renders | Where the content comes from |
|---|---|---|---|---|
| `glossary_tooltip` | `{{< >}}` | 76 (8) | A link with a tooltip. `{{< glossary_tooltip text="Secret" term_id="secret" >}}` renders *Secret*. | `text=` when present (62 uses). **Without `text=` (11 uses), the visible word is the glossary term's title**, from `content/en/docs/reference/glossary/<term_id>.md`: `{{< glossary_tooltip term_id="node" >}}` renders *Node*. |
| `note` / `/note` | `{{< >}}` | 64 pairs (10) | A "Note:" callout around Markdown text. | Inline. |
| `feature-state` | `{{< >}}` | 35 (8) | "Feature state: Beta since Kubernetes v1.35; enabled by default". | Two forms, see §2. 22 look the state up by `feature_gate_name="..."`; 13 give it inline (`for_k8s_version="v1.29" state="beta"`). **One is written across two lines** (Pod Lifecycle, line 554). |
| `code_sample` | `{{% %}}` | 29 (10) | A highlighted file with a download link. `{{% code_sample file="pods/probe/exec-liveness.yaml" %}}` | **Another file**, `content/en/examples/<file>`. See §3. |
| `heading` | `{{% %}}` | 18 (13) | A standard heading text: `## {{% heading "whatsnext" %}}` → *What's next*. | i18n strings (`i18n/en/en.toml`, key `whatsnext_heading`, `prerequisites_heading`, ...). |
| `tabs` / `tab` | `{{< >}}` / `{{% %}}` | 2 tab sets, 13 tabs (2) | Tabbed panels: Deployment (*Max Unavailable / Max Surge / Hybrid*), Service (load balancer annotations per cloud: *Default, GCP, AWS, Azure, ...*). | Inline Markdown in each `tab`. |
| `caution` / `/caution` | `{{< >}}` | 6 pairs (6) | A "Caution:" callout. | Inline. |
| `skew` | `{{< >}}` | 4 (4) | A version number: `In Kubernetes {{< skew currentVersion >}}` → *In Kubernetes 1.38*. | Computed from `params.latest` in `hugo.toml`. |
| `param` | `{{< >}}` | 4 (3) | A site parameter, only inside API reference links here: `/docs/reference/generated/kubernetes-api/{{< param "version" >}}/#podstatus-v1-core`. | `hugo.toml` (`version = "v1.38"`). |
| `include` | `{{< >}}` | 4 (4) | Another file's text: `{{< include "task-tutorial-prereqs.md" >}}` → "You need to have a Kubernetes cluster, and the kubectl command-line tool must be configured ...". | `content/en/includes/task-tutorial-prereqs.md`. |
| `version-check` | `{{< >}}` | 2 (2) | "Your Kubernetes server must be at or later than version 1.34. To check the version, enter `kubectl version`." | Front matter, see §2. |
| `glossary_definition` | `{{< >}}` | 2 (2) | **A whole paragraph** from the glossary. Service: `{{< glossary_definition term_id="service" length="short" prepend="In Kubernetes, a Service is" >}}` → "In Kubernetes, a Service is a method for exposing a network application that is running as one or more Pods in your cluster." | `content/en/docs/reference/glossary/<term_id>.md` (`length="short"`: first paragraph; `"all"`: whole term, used by ConfigMaps). |
| `figure` | `{{< >}}` | 1 (1) | An image with a caption (Pod Lifecycle: `/images/docs/pod.svg`, caption "A multi-container Pod that contains a file puller sidecar and a web server ..."). | Image file; the caption is inline. |
| `api-reference` | `{{< >}}` | 1 (1) | A link: `{{< api-reference page="apps/deployment-v1" >}}` → *Deployment API reference*. | Computed. |
| `alert` / `/alert` | `{{< >}}` | 1 pair (1) | A callout: `{{< alert color="info" title="Note" >}}` (Deployment). | Inline. |

**Not present** in these 13 pages, although the site defines them (`layouts/shortcodes/`): `warning`,
`codenew` (the old name of `code_sample`), `mermaid`, `details`, `table`, `comment`, `toc`, and others.
The parser should **fail loudly on an unknown shortcode**, not silently strip it: a new shortcode
in a future snapshot may carry content, like `glossary_definition` does.

**Consequence for the parser.** Shortcodes are not just decoration to strip. Five of them **put
text on the page that isn't in the file**: `glossary_definition`, `glossary_tooltip` without `text=`,
`include`, `heading` and `code_sample`. Three more compute values (`skew`, `param`, `feature-state`).
Stripping them would lose the first sentence of the Service page, the word "Node" in Pod Lifecycle,
and every YAML manifest of the task pages.

## 2. Where is the minimum version of a task page really written?

**In the front matter, as a page parameter, and only on one page.** The text the site shows is not
in the Markdown. The page only has the `version-check` shortcode:

```markdown
---
title: Assign Pod-level CPU and memory resources
content_type: task
weight: 30
min-kubernetes-server-version: 1.34
---
...
## {{% heading "prerequisites" %}}

{{< include "task-tutorial-prereqs.md" >}} {{< version-check >}}
```

The shortcode (`layouts/shortcodes/version-check.html`) reads that parameter and builds the sentence
from i18n strings (`version_check_mustbeorlater` = "Your Kubernetes server must be at or later than
version "):

```go-html-template
{{ $minVersion := .Page.Param "min-kubernetes-server-version" }}
{{ if eq $minVersion (.Page.Param "version")  }}
{{ T "version_check_mustbe" }}{{ $minVersion }}.
{{ else if $minVersion}}
{{ T "version_check_mustbeorlater" }}{{ $minVersion }}.
{{ end }} <p>{{ T "version_check_tocheck" }} <code>kubectl version</code>.</p>
```

Published page 13: *"Your Kubernetes server must be at or later than version 1.34. To check the
version, enter kubectl version."*

Findings:

- **`min-kubernetes-server-version` is the single source.** Of the 13 pages only page 13 has it
  (`1.34`). The scope already expected this ([UC5](01-escopo.md)).
- **`version-check` without a minimum prints only "To check the version, enter `kubectl version`".**
  Page 12 (Assign Memory Resources) has `{{< version-check >}}` but no `min-kubernetes-server-version`:
  it has no minimum. A parser that keys on the shortcode instead of the parameter would invent one.
- **The value is written without the `v`** (`1.34`), while `params.version` is `v1.38`. The format
  must be normalized when compared with the profile's cluster version.

**Related finding: `feature-state` is version data too, and in its main form it isn't in the page
either.** `{{< feature-state feature_gate_name="PodLevelResources" >}}` looks the gate up in
`content/en/docs/reference/command-line-tools-reference/feature-gates/PodLevelResources.md`, whose
front matter has the **whole history**:

```yaml
stages:
  - stage: alpha
    defaultValue: false
    fromVersion: "1.32"
    toVersion: "1.33"
  - stage: beta
    defaultValue: true
    fromVersion: "1.34"
    toVersion: "1.37"
  - stage: stable
    defaultValue: true
    locked: true
    fromVersion: "1.38"
```

The site renders **only the last stage**: page 13 says *"Feature state: Stable since Kubernetes v1.38"*,
right above *"must be at or later than version 1.34"*. Both are true. But for a user on 1.35 the useful
fact is "beta, enabled by default", and that is only in the gate file. A feature state of
`{version: "1.38", state: "stable"}` (the first shape in architecture §2) would make the R2 version
check tell a 1.35 user that the feature doesn't exist yet. **Decided (D7):** the chunk keeps the
gate's full stage history, and step 5 computes the phase at the user's version
([architecture §2](02-architecture.md#2-modules-and-responsibilities)). 22 of the 35
`feature-state` uses are of this lookup form. The other 13 carry the state inline
(`{{< feature-state for_k8s_version="v1.29" state="beta" >}}`), with no history.

## 3. How do YAML examples get into the pages?

**Both ways, with different meanings.**

1. **Complete manifests live in other files.** `{{% code_sample file="pods/probe/exec-liveness.yaml" %}}`
   includes `content/en/examples/pods/probe/exec-liveness.yaml` (the shortcode builds the path
   `/content/<lang>/examples/<file>`, falling back to English). There are 29 uses of 27 distinct files
   across 10 pages; all 27 exist at the pinned commit. Example: `pods/resource/memory-request-limit.yaml`
   with `options="hl_lines=10-14"` (only highlighting; it doesn't change the text). The same files are
   what the pages tell the user to apply: `kubectl apply -f https://k8s.io/examples/pods/resource/pod-level-memory-request-limit.yaml`.
2. **Fragments and command output are fenced blocks inside the page.** 62 ` ```yaml ` blocks, and they are
   mostly **not** manifests. Page 13 has, after `kubectl get pod memory-demo --output=yaml`:

   ```yaml
   ...
   spec:
     containers:
     ...
     resources:
       requests:
         memory: 100Mi
   ```

   This is partial output with `...` elisions. It is not valid YAML to apply.

Fence languages over the 13 pages: `shell` 210, `yaml` 62, `none` 33, `json` 4, `bash` 4, `go` 1,
`console` 1, and about 100 fences with no language (often command output, like the `kubectl top`
table on page 13).

**Consequences.**
- The snapshot must include the 27 example files, not only the 13 pages. Each needs a path and a hash
  in `manifest.yaml`. Without them, the task pages lose the manifests their steps are about.
- **Comment lines in code blocks start with `#`**: Pod Lifecycle line 584,
  `# container restart delays will start at 10s, increasing`; ConfigMap task line 91, `# Create the ConfigMap`.
  There are 18 such lines in 2 pages. A heading detector that doesn't track fences would cut chunks there.
  Fences are also **indented inside list items** (164 indented fence lines, e.g. ConfigMap task line 543,
  `   ```shell`), so a fence can't be detected only at column 0.

## 4. How are heading anchors built? Are there explicit IDs?

**Configuration** (`hugo.toml`): Goldmark with `autoHeadingID = true`,
`autoHeadingIDType = "blackfriday"`, and `parser.attribute = true`. Attributes enable explicit IDs.

**Explicit IDs exist and are common:** 64 headings across 10 of the 13 pages use `{#id}`. **The
explicit ID often has nothing to do with the text:**

| Markdown | Published anchor |
|---|---|
| `### Container restarts {#restart-policy}` (Pod Lifecycle) | `#restart-policy` |
| `## Container resources example {#example-1}` (Resource Management) | `#example-1` |
| `## How Kubernetes applies resource requests and limits {#how-pods-with-resource-limits-are-run}` | `#how-pods-with-resource-limits-are-run` |
| `### Does any Service work by DNS name? {#does-any-service-exist-in-dns}` (Debug Services) | `#does-any-service-exist-in-dns` |

**Automatic IDs (blackfriday style)** are the text lowercased, each run of other characters made into
one `-`, with no `-` at the ends. Compared with the published pages:

| Markdown | Published anchor | Note |
|---|---|---|
| `## Pod-level resource specification` (Resource Management) | `#pod-level-resource-specification` | The UC5 golden label in the scope: it exists. |
| `### Monitoring compute & memory resource usage` | `#monitoring-compute-memory-resource-usage` | `& ` collapses into one `-`. |
| `### My Pods are pending with event message `FailedScheduling`` | `#my-pods-are-pending-with-event-message-failedscheduling` | Backticks are dropped, the code text stays. |
| `## Does the Service exist?` (Debug Services) | `#does-the-service-exist` | The trailing `?` is dropped. |
| `## {{% heading "whatsnext" %}}` | `#what-s-next` | **From the rendered text** *What's next*: the apostrophe becomes `-`. Not derivable from the Markdown without the i18n string. |

**Check over 4 full pages.** Every heading of Pod Lifecycle (35), Resource Management (33), Debug
Services (18) and Assign Pod-level resources (10) was aligned, in order, with the `id` of the
published `<h2>`–`<h6>`. The expected id was computed by a 5-line rule (explicit `{#id}`, else:
resolve `heading`, drop backticks, lowercase, runs of other characters → `-`, trim). **All 96 match.** The only extra published id is `#feedback`, the site's feedback widget. No page repeats a
heading text, so the `-1` suffix that blackfriday adds to duplicates doesn't occur in this snapshot.
The anchor builder must still handle it.

**Consequences.**
- Take the explicit `{#id}` when present. Never slugify a heading that has one. Remove `{#id}` from
  the heading text.
- Resolve shortcodes in headings (`heading`) **before** slugifying.
- Pin the slug algorithm with a test built from these published pairs. A wrong anchor invalidates
  the `page#section` labels of the golden set ([evaluation §3](03-evaluation.md#3-relevance-labels)).
- Headings go from `##` to `#####` (Pod Lifecycle line 289, `##### Restart behavior comparison`).
  The chunker has to choose a split depth.
- Debug Pods is older content with stale structure (*Debugging Replication Controllers*). Its own
  table of contents links to `#debugging-pods` and `#debugging-replication-controllers`, which match
  the automatic anchors.

## 5. Which Kubernetes version does `main` document?

**v1.38.** In `hugo.toml` at the pinned commit:

```toml
latest = "v1.38"          # line 140
version = "v1.38"         # line 142
githubbranch = "main"
docsbranch = "main"
...
[[params.versions]]
version = "v1.38"
githubbranch = "v1.38.0"
docsbranch = "main"
url = "https://kubernetes.io"

[[params.versions]]
version = "v1.37"
githubbranch = "v1.37.4"
docsbranch = "release-1.37"
url = "https://v1-37.docs.kubernetes.io"
```

`main` is the live site (kubernetes.io), documenting **1.38**. Older minors live on `release-1.xx`
branches with their own sites. Through `skew` and `param`, the version also appears in the prose
(*"For Kubernetes 1.38, pod-level resources have the following limitations"*). So a chunk's text
is true **for 1.38**: the snapshot version is a property of every chunk and belongs in `SOURCE.md`
and the manifest.

**Resolved:** the project has **one documented version**, recorded only in
[`config/kubernetes-release.yaml`](../config/kubernetes-release.yaml) (minor `1.38`, tag `v1.38.0`).
The R1 target catalog, first generated at v1.37.0, was regenerated at v1.38.0: the discovery
documents changed (new hashes), the 38 cluster-scoped types did not. The snapshot fetch fails if
`latest` in `hugo.toml` isn't that minor.

## 6. Decisions these findings force (to settle before coding)

1. **Snapshot contents: discovered, not listed. Decided.** Besides the 13 pages, the parser needs the
   data the shortcodes read. These files are not kept in a hand-written list. `python -m kube_assistant.ingestion fetch`
   fetches in two phases:
   1. the pages of `config/knowledge-base.yaml`;
   2. every file their shortcodes reference, followed recursively through Markdown files (a glossary
      term has tooltips of its own).

   Each shortcode name maps to the files it reads (`SHORTCODE_FILES` in `ingestion/snapshot.py`). An
   unknown shortcode, a referenced file that doesn't exist, a gate file whose `title` isn't the gate,
   or a `hugo.toml` that documents another release **fails the whole fetch**, and nothing is written.
   The result at the pinned commit is **117 files**:
   - 13 pages;
   - 27 examples;
   - 55 glossary terms, 13 of them only reached through another term;
   - 18 feature gates (22 uses);
   - 1 include;
   - 1 API reference page (`apps/deployment-v1`, read by `api-reference`, added in step 4.2);
   - `hugo.toml` and `i18n/en/en.toml`.

   Feature gate files and API reference pages are read only for their front matter, so their
   bodies are not scanned for shortcodes.

   All of them are in `data/snapshot/manifest.yaml`, with role, referrers and sha256.

   **The first real fetch failed, and that was the point:** three `term_id`s are capitalized
   (`StatefulSet`, `Deployment`, `CustomResourceDefinition`) while every glossary file is lowercase.
   Hugo's `GetMatch` ignores case, so the site works. The fetcher now matches terms the same way.
   A hand-written list would have hidden this.
2. **`feature_states` shape and scope. Decided (D7, D8):** keep the gate's full stage history (`stage`,
   `from_version`, `to_version`, `default_enabled`); inline states keep one stage without history.
   The phase at the user's version is computed in step 5. A state applies to its section and
   subsections; in `_overview`, to the whole page (page 13 declares its gate there). Inherited states
   add up, one per gate, and two sections declare two gates each, so a chunk keeps a list.
3. **`min_version` source.** Read `min-kubernetes-server-version` from the front matter. Never infer
   it from `version-check`.
4. **Per-shortcode policy, and an error on unknown ones. Implemented in step 4.2**
   (`PAGE_SHORTCODES` in `ingestion/parser.py`). A test keeps it equal to `SHORTCODE_FILES`, so what
   is fetched is what can be parsed.

   | Shortcode | Rendering in the section text |
   |---|---|
   | `include` | the include's body (its shortcodes expanded too) |
   | `glossary_definition` | the term's first paragraph (`short`) or all of it, with `prepend` and a lowercase first letter, as the site |
   | `heading` | the i18n string (`whatsnext` → "What's next"), then slugified for the anchor |
   | `version-check` | the site's sentence: minimum version from the front matter (if any), then "To check the version, enter `kubectl version`." |
   | `skew`, `param` | the value computed from `hugo.toml` (`params.latest` / `params.version`) |
   | `glossary_tooltip` | `text`, else the term's title |
   | `api-reference` | `text`, else `anchor`, else `api_metadata.kind` of the reference page |
   | `figure` | title and caption |
   | `note`, `caution`, `warning` | a Markdown quote labeled with the i18n string: `> **Note:** ...` |
   | `alert` | a quote labeled with its `title` |
   | `tabs` / `tab` | each tab's content under `**Tab: <name>**` |
   | `code_sample` | **the file inlined (D11)**: a line `Example file: <path>`, then the file in a ```` ```yaml ```` block; the path is also kept in the section's `examples` |
   | `feature-state` | no text: a `FeatureState` (D7) on the section where it appears (D8) |

   A shortcode outside this table stops the parse with `path:line: unknown shortcode 'x'`. Unclosed,
   mismatched or unresolvable ones (missing argument, unknown `skew` name, missing site file) fail
   the same way. **At the pinned commit, the 13 pages parse with no unknown shortcode, and none is
   ignored** (`python -m kube_assistant.ingestion parse`). `warning` doesn't appear in the 13 pages;
   it is handled because it is the third callout of the step 4.2 specification.
5. **Fence-aware parsing**, indented fences included, before any heading detection. HTML comments
   are removed outside code blocks only. Shortcodes are expanded everywhere, code blocks included,
   as Hugo does; `{{range .items}}` in a go-template is not a shortcode (no `<` or `%`).
   **Links keep only their text** outside code (373 inline links, 19,500 characters of targets;
   no reference-style links, no images). **Legacy anchors:** Service keeps seven
   `<a id="proxy-modes" />`-style tags right before `## Virtual IP addressing mechanism`, so old
   URLs land there. They are removed from the text and stored as that section's
   `alternative_anchors`. A legacy anchor that repeats a heading anchor or another one fails.
6. **Anchor algorithm.** Explicit `{#id}` first, otherwise blackfriday over the rendered heading
   text (link text only, no backticks), plus a `-N` suffix for duplicates. The 96 anchors published
   for 4 real pages are a test fixture (`tests/fixtures/ingestion/published_anchors.yaml`): the parser
   reproduces all of them.
7. **Modifications for `SOURCE.md`** (CC BY 4.0 requires saying what was changed): shortcodes expanded,
   reduced to text or turned into metadata, example files inlined as code blocks, HTML comments
   removed, pages split into chunks (`CHANGES` in `ingestion/attribution.py`).
