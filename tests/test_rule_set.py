"""Loading ``config/rules.yaml``: the real file loads, and edits that would weaken R1 are rejected."""

import copy
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from kube_assistant.rules.rule_set import RuleSet, WrapperKind, load_rules
from kube_assistant.schemas.risk import RiskLevel
from kube_assistant.yaml_files import InvalidFileError

CATALOG_FILE = "cluster-scoped-resources.yaml"


@pytest.fixture(scope="module")
def raw_rules(rules_path: Path) -> dict[str, Any]:
    """The real rules.yaml as a plain dict, for tests that mutate one field at a time."""
    with rules_path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _variant(raw: dict[str, Any], tmp_path: Path, mutate, rules_path: Path) -> Path:
    """Write a mutated copy of rules.yaml and return its path (the original stays untouched).

    The generated target catalog is copied next to it, because rules.yaml names it relatively.
    """
    shutil.copy(rules_path.parent / CATALOG_FILE, tmp_path / CATALOG_FILE)
    data = copy.deepcopy(raw)
    mutate(data)
    path = tmp_path / "rules.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_real_rules_load(rules_path: Path) -> None:
    rules = load_rules(rules_path)

    assert isinstance(rules, RuleSet)
    assert rules.default_level == RiskLevel.L2
    assert rules.verb_levels[("rollout", "status")] == RiskLevel.L0
    assert rules.verb_levels[("rollout", "restart")] == RiskLevel.L1
    assert rules.target_levels["namespace"] == RiskLevel.L3
    assert rules.target_levels["rolebinding"] == RiskLevel.L2
    assert rules.targets.L3.source.tag.startswith("v")
    assert rules.wrapper_kinds[("sh", "-c")] == WrapperKind.SHELL_SCRIPT
    assert rules.wrapper_kinds[("exec", "--")] == WrapperKind.KUBECTL_TAIL


@pytest.mark.parametrize(
    ("description", "mutate"),
    [
        ("unknown top-level key", lambda d: d.update(verbz={})),
        ("unknown nested key", lambda d: d["dry_run"].update(lowers_too="L0")),
        ("unsupported version", lambda d: d.update(version=2)),
        ("unknown level label", lambda d: d["verbs"].update(L4=["nuke"])),
        ("lenient default level", lambda d: d.update(default_level="L0")),
        ("verb under two levels", lambda d: d["verbs"]["L0"].append("delete")),
        ("target under two levels", lambda d: d["targets"]["L2"]["names"].append("namespace")),
        ("generated L2 targets", lambda d: d["targets"].update(L2=dict(d["targets"]["L3"]))),
        ("missing L2 targets (D71)", lambda d: d["targets"].pop("L2")),
        ("empty L2 targets", lambda d: d["targets"]["L2"].update(names=[])),
        ("L2 target the classifier never matches", lambda d: d["targets"]["L2"]["names"].append("Roles.rbac")),
        ("targets of a level that raises nothing", lambda d: d["targets"].update(L1=d["targets"]["L2"])),
        ("target list written inline", lambda d: d["targets"]["L3"].update(resources=[])),
        ("target source written inline", lambda d: d["targets"]["L3"].update(source={})),
        ("generated target file missing", lambda d: d["targets"]["L3"].update(generated_from="nope.yaml")),
        ("old hand-written target list", lambda d: d["targets"].update(L3=["node", "ns"])),
        ("dry run lowers L3 (D3)", lambda d: d["dry_run"]["applies_to"].append("L3")),
        ("dry run lowers to a higher level", lambda d: d["dry_run"].update(lowers_to="L2")),
        ("wrapper without handler", lambda d: d["wrappers"].append("nohup")),
        ("tail wrapper on unknown verb", lambda d: d["wrappers"].append("run --")),
        ("missing pipe_filters", lambda d: d.pop("pipe_filters")),
        ("kubectl as a pipe filter", lambda d: d["pipe_filters"].update(kubectl=[])),
        ("wrapper as a pipe filter", lambda d: d["pipe_filters"].update(xargs=[])),
        ("multi-word pipe filter", lambda d: d["pipe_filters"].update({"sed -n": []})),
        ("pipe filters as a plain list", lambda d: d.update(pipe_filters=["grep", "tail"])),
        ("forbidden filter option not a flag", lambda d: d["pipe_filters"].update(sort=["o"])),
        ("verb phrase with a flag", lambda d: d["verbs"]["L2"].append("replace --force")),
        ("missing transparent_prefixes", lambda d: d.pop("transparent_prefixes")),
        ("prefix without option grammar", lambda d: d["transparent_prefixes"].append("nohup")),
        ("kubectl as a prefix", lambda d: d["transparent_prefixes"].append("kubectl")),
        ("missing kubectl_aliases", lambda d: d.pop("kubectl_aliases")),
        ("alias with a path", lambda d: d["kubectl_aliases"].append("/usr/bin/k")),
        ("multi-word alias", lambda d: d["kubectl_aliases"].append("k get")),
        ("alias shadows a prefix", lambda d: d["kubectl_aliases"].append("sudo")),
        ("alias shadows a filter", lambda d: d["kubectl_aliases"].append("grep")),
    ],
)
def test_invalid_rules_are_rejected(
    raw_rules: dict[str, Any], rules_path: Path, tmp_path: Path, description: str, mutate
) -> None:
    path = _variant(raw_rules, tmp_path, mutate, rules_path)
    # A rejected file is an InvalidFileError naming it: rules.yaml, or the generated file it names.
    with pytest.raises(InvalidFileError) as error:
        load_rules(path)
    assert error.value.path.name in {"rules.yaml", "nope.yaml"}


def test_broken_yaml_in_rules_names_the_file(rules_path: Path, tmp_path: Path) -> None:
    path = tmp_path / "rules.yaml"
    path.write_text("verbs: [unclosed\n", encoding="utf-8")
    with pytest.raises(InvalidFileError) as error:
        load_rules(path)
    assert error.value.path == path and error.value.reason.startswith("not valid YAML")


def test_a_broken_generated_catalog_names_the_catalog(
    raw_rules: dict[str, Any], rules_path: Path, tmp_path: Path
) -> None:
    # The file at fault is the catalog that rules.yaml names, not rules.yaml: say which.
    path = _variant(raw_rules, tmp_path, lambda d: None, rules_path)
    (tmp_path / CATALOG_FILE).write_text("resources: [unclosed\n", encoding="utf-8")
    with pytest.raises(InvalidFileError) as error:
        load_rules(path)
    assert error.value.path == tmp_path / CATALOG_FILE and error.value.reason.startswith("not valid YAML")


def test_a_missing_generated_catalog_names_the_catalog(
    raw_rules: dict[str, Any], rules_path: Path, tmp_path: Path
) -> None:
    path = _variant(raw_rules, tmp_path, lambda d: None, rules_path)
    (tmp_path / CATALOG_FILE).unlink()
    with pytest.raises(InvalidFileError) as error:
        load_rules(path)
    assert error.value.path == tmp_path / CATALOG_FILE and error.value.reason.startswith("cannot be read")


def test_rules_load_from_any_working_directory(
    rules_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # generated_from is resolved relative to rules.yaml, never to the current directory.
    monkeypatch.chdir(tmp_path)
    assert load_rules(rules_path).target_levels["no"] == RiskLevel.L3
