"""The JSON schema of an output, in the form that OpenAI's strict mode accepts (D91). Pure.

Pydantic writes a schema to validate with; strict mode asks for one to generate with, in a part of JSON Schema: every field
is required, no other is allowed, and a choice is an ``anyOf``. What isn't known to be accepted is an error here, in a
test, and not a 400 in a turn. The response is validated against the class all the same.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

_DROPPED = {"title", "discriminator"}           # they say nothing that the rest doesn't
_KEPT = {"type", "description", "enum", "const", "$ref", "pattern", "format", "minimum", "maximum", "exclusiveMinimum",
         "exclusiveMaximum", "multipleOf", "minItems", "maxItems", "minLength", "maxLength"}


def strict_schema(schema: type[BaseModel]) -> dict[str, Any]:
    """Raises ValueError for a type that strict mode can't have."""
    return strict(schema.model_json_schema())


def strict(node: dict[str, Any]) -> dict[str, Any]:
    made: dict[str, Any] = {}
    for key, value in node.items():
        if key in _DROPPED:
            continue
        if key in _KEPT:
            made[key] = value
        elif key in ("properties", "$defs"):
            made[key] = {name: strict(each) for name, each in value.items()}
        elif key == "items":
            made[key] = strict(value)
        elif key in ("anyOf", "oneOf"):         # each option has its own `kind`, so one at most is right anyway
            made["anyOf"] = [strict(each) for each in value]
        elif key not in ("required", "additionalProperties"):
            raise ValueError(f"strict mode can't have `{key}`")
    if node.get("type") == "object":
        if "properties" not in node or node.get("additionalProperties", False) is not False:
            raise ValueError("strict mode needs an object with known fields, and no others")
        made["required"], made["additionalProperties"] = list(node["properties"]), False
        if set(node.get("required", ())) != set(node["properties"]):
            raise ValueError("a field with a default: strict mode needs all of them. Use `type | None`, with no default")
    return made
