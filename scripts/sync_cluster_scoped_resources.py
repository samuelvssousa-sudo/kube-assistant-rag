"""Generate config/cluster-scoped-resources.yaml from the Kubernetes API discovery documents.

The L3 targets of R1 are every cluster-scoped type that can be changed. Instead of a list kept
from memory, they come from the discovery documents versioned in kubernetes/kubernetes at a
pinned release tag (the data `kubectl api-resources --namespaced=false` prints), so no cluster
is needed and anyone can reproduce the file.

The tag is the project's single documented release, config/kubernetes-release.yaml. To move to
another release, edit that file first; `--tag` only confirms it and is refused when it differs.

Usage:
    python scripts/sync_cluster_scoped_resources.py                  # (re)generate at the release tag
    python scripts/sync_cluster_scoped_resources.py --tag v1.38.0    # the same, tag stated explicitly
    python scripts/sync_cluster_scoped_resources.py --check          # CI: file == generator output

Exit codes: 0 ok, 1 check failed or the source changed under the same tag.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

from kube_assistant.rules.cluster_scope import (
    AGGREGATED_PATH,
    CORE_V1_PATH,
    EQUIVALENT_COMMAND,
    REPOSITORY,
    SELECTION,
    CatalogSource,
    ClusterScopedCatalog,
    SourceFile,
    load_catalog,
    render_catalog,
    resources_from_discovery,
)
from kube_assistant.schemas.release import load_kubernetes_release

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_ROOT / "config" / "cluster-scoped-resources.yaml"
RELEASE_PATH = REPO_ROOT / "config" / "kubernetes-release.yaml"
RAW_URL = "https://raw.githubusercontent.com/{repository}/{tag}/{path}"
TIMEOUT_SECONDS = 30


def download(tag: str, path: str) -> bytes:
    """Fetch one file of kubernetes/kubernetes at a tag. Raises on any HTTP or network error."""
    url = RAW_URL.format(repository=REPOSITORY, tag=tag, path=path)
    with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response:  # noqa: S310 (fixed https host)
        return response.read()


def build_catalog(tag: str) -> ClusterScopedCatalog:
    """Download both discovery documents at ``tag`` and extract the catalog."""
    raw = {path: download(tag, path) for path in (CORE_V1_PATH, AGGREGATED_PATH)}
    source = CatalogSource(
        repository=REPOSITORY,
        tag=tag,
        files=tuple(
            SourceFile(path=path, sha256=hashlib.sha256(content).hexdigest())
            for path, content in raw.items()
        ),
        equivalent_command=EQUIVALENT_COMMAND,
        selection=SELECTION,
    )
    resources = resources_from_discovery(
        core_v1=json.loads(raw[CORE_V1_PATH]),
        aggregated=json.loads(raw[AGGREGATED_PATH]),
    )
    return ClusterScopedCatalog(source=source, resources=tuple(resources))


def source_changed_under_same_tag(old: ClusterScopedCatalog, new: ClusterScopedCatalog) -> bool:
    """Release tags are immutable: different bytes for the same tag mean something is wrong."""
    return old.source.tag == new.source.tag and old.source.files != new.source.files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tag", help="must equal the tag in config/kubernetes-release.yaml (the default)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true", help="fail if the file differs from a fresh generation")
    args = parser.parse_args(argv)

    tag = load_kubernetes_release(RELEASE_PATH).tag
    if args.tag is not None and args.tag != tag:
        parser.error(f"--tag {args.tag} differs from {RELEASE_PATH.name} ({tag}); edit that file first")

    current = load_catalog(args.output) if args.output.exists() else None

    fresh = build_catalog(tag)
    if current is not None and source_changed_under_same_tag(current, fresh):
        print(f"error: the discovery documents changed under tag {tag}; refusing to continue", file=sys.stderr)
        return 1

    text = render_catalog(fresh)
    if args.check:
        on_disk = args.output.read_text(encoding="utf-8") if args.output.exists() else ""
        if on_disk != text:
            print(f"error: {args.output} is not the generator output for {tag}; regenerate it", file=sys.stderr)
            return 1
        print(f"ok: {args.output} matches {REPOSITORY}@{tag} ({len(fresh.resources)} types)")
        return 0

    args.output.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {args.output}: {len(fresh.resources)} cluster-scoped types from {REPOSITORY}@{tag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
