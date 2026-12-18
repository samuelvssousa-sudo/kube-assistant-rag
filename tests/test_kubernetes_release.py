"""The one documented Kubernetes version (config/kubernetes-release.yaml).

Every versioned artifact of the project must agree with it: the R1 target catalog is generated
at its tag, and the documentation snapshot must document its minor. A second version anywhere
in the project is a bug these tests catch.
"""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from kube_assistant.rules.cluster_scope import load_catalog
from kube_assistant.schemas.release import KubernetesRelease, load_kubernetes_release

REPO_ROOT = Path(__file__).resolve().parents[1]
RELEASE_PATH = REPO_ROOT / "config" / "kubernetes-release.yaml"
CATALOG_PATH = REPO_ROOT / "config" / "cluster-scoped-resources.yaml"


def test_the_project_documents_one_release() -> None:
    release = load_kubernetes_release(RELEASE_PATH)
    assert release.minor == "1.38"
    assert release.tag == "v1.38.0"


def test_the_l3_catalog_is_generated_at_the_documented_release() -> None:
    release = load_kubernetes_release(RELEASE_PATH)
    assert load_catalog(CATALOG_PATH).source.tag == release.tag


def test_label_for_humans() -> None:
    assert load_kubernetes_release(RELEASE_PATH).label == "Kubernetes v1.38"


@pytest.mark.parametrize(
    ("description", "change"),
    [
        ("tag of another minor", {"tag": "v1.37.0"}),
        ("minor with a v", {"minor": "v1.38"}),
        ("minor with a patch", {"minor": "1.38.0"}),
        ("tag without a v", {"tag": "1.38.0"}),
        ("tag without a patch", {"tag": "v1.38"}),
        ("pre-release tag", {"tag": "v1.38.0-rc.1"}),
        ("unknown key", {"documented": "1.38"}),
        ("unknown file version", {"version": 2}),
    ],
)
def test_invalid_release_files_are_rejected(description: str, change: dict) -> None:
    raw = yaml.safe_load(RELEASE_PATH.read_text(encoding="utf-8"))
    raw.update(change)
    with pytest.raises(ValidationError):
        KubernetesRelease.model_validate(raw)


def test_versions_compare_as_numbers() -> None:
    release = KubernetesRelease(version=1, minor="1.9", tag="v1.9.3")
    assert release.minor_tuple == (1, 9)
    assert KubernetesRelease(version=1, minor="1.10", tag="v1.10.0").minor_tuple > release.minor_tuple
