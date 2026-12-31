"""The README keeps the attribution required by docs/03-evaluation.md §5."""

from pathlib import Path

import pytest

from kube_assistant.ingestion.attribution import TRADEMARK_NOTICE
from kube_assistant.schemas.attribution import ATTRIBUTION, LICENSE_URL

README = Path(__file__).resolve().parents[1] / "README.md"


@pytest.mark.parametrize("required", [ATTRIBUTION, LICENSE_URL, TRADEMARK_NOTICE])
def test_readme_has_the_required_notices(required: str) -> None:
    assert required in README.read_text(encoding="utf-8")
