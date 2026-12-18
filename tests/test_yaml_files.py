"""Loading a YAML file into a model: every failure names the file, and says what is wrong."""

from pathlib import Path

import pytest
from pydantic import BaseModel, ConfigDict

from kube_assistant.yaml_files import InvalidFileError, load_yaml_model


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_chars: int
    name: str


def _file(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "settings.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_a_valid_file_loads_into_the_model(tmp_path: Path) -> None:
    assert load_yaml_model(_file(tmp_path, "max_chars: 10\nname: x\n"), Settings) == Settings(max_chars=10, name="x")


def test_broken_yaml_names_the_file_and_the_line(tmp_path: Path) -> None:
    path = _file(tmp_path, "max_chars: 10\nname: [unclosed\n")
    with pytest.raises(InvalidFileError) as error:
        load_yaml_model(path, Settings)
    assert error.value.path == path
    assert str(error.value).startswith(f"{path.as_posix()}: not valid YAML")
    assert "line 3" in str(error.value)


def test_a_schema_error_names_each_field_without_pydantic_noise(tmp_path: Path) -> None:
    path = _file(tmp_path, "max_chars: lots\nsize: 3\n")
    with pytest.raises(InvalidFileError) as error:
        load_yaml_model(path, Settings)
    message = str(error.value)
    assert message.startswith(f"{path.as_posix()}: does not match its schema: ")
    assert "max_chars: Input should be a valid integer" in message
    assert "name: Field required" in message and "size: Extra inputs are not permitted" in message
    assert "errors.pydantic.dev" not in message and "\n" not in message


def test_an_empty_file_is_a_schema_error_not_a_crash(tmp_path: Path) -> None:
    with pytest.raises(InvalidFileError, match="does not match its schema"):
        load_yaml_model(_file(tmp_path, ""), Settings)


def test_a_missing_file_names_the_file(tmp_path: Path) -> None:
    with pytest.raises(InvalidFileError, match="cannot be read"):
        load_yaml_model(tmp_path / "missing.yaml", Settings)


def test_the_hint_says_how_to_repair_it_and_the_path_can_be_shown_relative(tmp_path: Path) -> None:
    path = _file(tmp_path, "max_chars: [\n")
    with pytest.raises(InvalidFileError) as error:
        load_yaml_model(path, Settings, hint="run fetch to restore it")
    assert str(error.value).endswith("; run fetch to restore it")
    assert error.value.message(relative_to=tmp_path).startswith("settings.yaml: not valid YAML")
