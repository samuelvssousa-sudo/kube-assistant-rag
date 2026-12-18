"""The generated catalog of cluster-scoped types (L3 targets) and its extraction from discovery.

No network here: extraction is tested on small discovery fixtures, and the committed file is
checked against the renderer, so a hand edit of the generated file fails the suite.
"""

from pathlib import Path

import pytest
import yaml

from kube_assistant.rules.cluster_scope import (
    AGGREGATED_PATH,
    CORE_V1_PATH,
    ClusterScopedCatalog,
    load_catalog,
    render_catalog,
    resources_from_discovery,
)

CORE_V1 = {
    "kind": "APIResourceList",
    "groupVersion": "v1",
    "resources": [
        {"name": "nodes", "singularName": "node", "namespaced": False, "kind": "Node",
         "verbs": ["create", "delete", "get", "list"], "shortNames": ["no"]},
        {"name": "nodes/status", "singularName": "", "namespaced": False, "kind": "Node",
         "verbs": ["get", "patch"]},
        {"name": "componentstatuses", "singularName": "componentstatus", "namespaced": False,
         "kind": "ComponentStatus", "verbs": ["get", "list"], "shortNames": ["cs"]},
        {"name": "pods", "singularName": "pod", "namespaced": True, "kind": "Pod",
         "verbs": ["create", "delete", "get"], "shortNames": ["po"]},
    ],
}
AGGREGATED = {
    "apiVersion": "apidiscovery.k8s.io/v2",
    "items": [
        {
            "metadata": {"name": "storage.k8s.io"},
            "versions": [
                {"version": "v1", "resources": [
                    {"resource": "storageclasses", "singularResource": "storageclass",
                     "scope": "Cluster", "shortNames": ["sc"], "verbs": ["create", "delete"],
                     "responseKind": {"kind": "StorageClass"}},
                    {"resource": "csistoragecapacities", "singularResource": "csistoragecapacity",
                     "scope": "Namespaced", "verbs": ["create"],
                     "responseKind": {"kind": "CSIStorageCapacity"}},
                ]},
                # The same type served again in another version must appear once.
                {"version": "v1beta1", "resources": [
                    {"resource": "storageclasses", "singularResource": "storageclass",
                     "scope": "Cluster", "shortNames": ["sc"], "verbs": ["create"],
                     "responseKind": {"kind": "StorageClass"}},
                ]},
            ],
        },
    ],
}


def test_extraction_keeps_mutable_cluster_scoped_types_only() -> None:
    resources = resources_from_discovery(CORE_V1, AGGREGATED)
    by_name = {resource.name: resource for resource in resources}

    assert set(by_name) == {"nodes", "storageclasses"}
    assert by_name["nodes"].names == ("nodes", "node", "no")
    assert by_name["storageclasses"].group == "storage.k8s.io"
    # Left out: subresources, namespaced types, read-only types (componentstatuses).
    assert "componentstatuses" not in by_name


def test_extraction_order_is_stable() -> None:
    resources = resources_from_discovery(CORE_V1, AGGREGATED)
    assert [r.name for r in resources] == ["nodes", "storageclasses"]  # core group first


# --- the committed file ----------------------------------------------------------------------

@pytest.fixture(scope="module")
def catalog_path(rules_path: Path) -> Path:
    return rules_path.parent / "cluster-scoped-resources.yaml"


@pytest.fixture(scope="module")
def catalog(catalog_path: Path) -> ClusterScopedCatalog:
    return load_catalog(catalog_path)


def test_committed_file_is_exactly_the_generator_output(catalog_path: Path) -> None:
    # Offline half of `sync_cluster_scoped_resources.py --check`: a hand edit breaks this.
    text = catalog_path.read_text(encoding="utf-8")
    assert render_catalog(load_catalog(catalog_path)) == text


def test_catalog_records_its_source(catalog: ClusterScopedCatalog) -> None:
    assert catalog.source.repository == "kubernetes/kubernetes"
    assert {file.path for file in catalog.source.files} == {CORE_V1_PATH, AGGREGATED_PATH}
    assert catalog.source.equivalent_command == "kubectl api-resources --namespaced=false"


@pytest.mark.parametrize(
    "name",
    [
        # The gaps of the old hand-written list, plus what it already had.
        "no", "node", "nodes", "ns", "namespace",
        "pv", "persistentvolume", "persistentvolumes",
        "sc", "storageclass", "pc", "priorityclass",
        "validatingwebhookconfiguration", "mutatingwebhookconfigurations",
        "clusterrole", "clusterrolebindings", "crd", "crds", "customresourcedefinition",
        "csr", "ingressclasses", "runtimeclass",
    ],
)
def test_catalog_covers_known_cluster_scoped_names(catalog: ClusterScopedCatalog, name: str) -> None:
    names = {n for resource in catalog.resources for n in resource.names}
    assert name in names


@pytest.mark.parametrize("name", ["pods", "pvc", "persistentvolumeclaims", "deployments", "roles"])
def test_catalog_has_no_namespaced_types(catalog: ClusterScopedCatalog, name: str) -> None:
    names = {n for resource in catalog.resources for n in resource.names}
    assert name not in names


def test_short_name_no_survives_yaml(catalog_path: Path) -> None:
    # In YAML 1.1 a bare `no` is the boolean false. The generated file must keep it a string.
    raw = yaml.safe_load(catalog_path.read_text(encoding="utf-8"))
    nodes = next(r for r in raw["resources"] if r["name"] == "nodes")
    assert nodes["short_names"] == ["no"]


@pytest.mark.parametrize(
    "text, reason",
    [("resources: [unclosed\n", "not valid YAML"), ("resources: []\n", "does not match its schema")],
    ids=["yaml", "schema"],
)
def test_a_broken_catalog_names_the_file(tmp_path: Path, text: str, reason: str) -> None:
    from kube_assistant.yaml_files import InvalidFileError

    path = tmp_path / "cluster-scoped-resources.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(InvalidFileError) as error:
        load_catalog(path)
    assert error.value.path == path and error.value.reason.startswith(reason)
