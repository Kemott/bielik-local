"""JSON Schema generation and lightweight argument validation."""
from __future__ import annotations

import inspect
import math
import types
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints


def schema_from_callable(function: Any) -> dict[str, Any]:
    signature = inspect.signature(function)
    try:
        hints = get_type_hints(function)
    except (NameError, TypeError):
        hints = {}

    properties: dict[str, Any] = {}
    required: list[str] = []
    for name, parameter in signature.parameters.items():
        if parameter.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            raise TypeError(f"Tool parameter '{name}' cannot use *args or **kwargs")
        annotation = hints.get(name, parameter.annotation)
        if annotation is inspect.Parameter.empty:
            raise TypeError(f"Tool parameter '{name}' must have a type annotation")
        properties[name] = annotation_to_schema(annotation)
        if parameter.default is inspect.Parameter.empty:
            required.append(name)

    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


def annotation_to_schema(annotation: Any) -> dict[str, Any]:
    origin, args = get_origin(annotation), get_args(annotation)
    if origin is Literal:
        if not args:
            raise TypeError("Literal annotations must contain values")
        return {"enum": list(args)}
    if origin in (Union, types.UnionType):
        return {"anyOf": [annotation_to_schema(item) for item in args]}

    primitives = {
        str: "string",
        bool: "boolean",
        int: "integer",
        float: "number",
        type(None): "null",
    }
    if annotation in primitives:
        return {"type": primitives[annotation]}
    if annotation is Any:
        return {}
    if origin is list:
        return {"type": "array", "items": annotation_to_schema(args[0] if args else Any)}
    if origin is dict:
        key_type, value_type = args if len(args) == 2 else (str, Any)
        if key_type is not str:
            raise TypeError("Tool dictionaries must use string keys")
        return {
            "type": "object",
            "additionalProperties": annotation_to_schema(value_type),
        }
    raise TypeError(f"Unsupported tool parameter annotation: {annotation!r}")


def validate_schema_definition(schema: dict[str, Any], path: str = "parameters") -> None:
    """Validate the JSON Schema subset supported by the tool argument validator."""
    if not isinstance(schema, dict):
        raise TypeError(f"Schema at {path} must be an object")
    supported_keys = {
        "type", "description", "title", "anyOf", "enum",
        "properties", "required", "additionalProperties", "items",
    }
    unknown_keys = set(schema) - supported_keys
    if unknown_keys:
        raise TypeError(
            f"Unsupported schema keyword(s) at {path}: {', '.join(sorted(unknown_keys))}"
        )

    if "anyOf" in schema:
        variants = schema["anyOf"]
        if not isinstance(variants, list) or not variants:
            raise TypeError(f"Schema anyOf at {path} must be a non-empty list")
        for index, variant in enumerate(variants):
            validate_schema_definition(variant, f"{path}.anyOf[{index}]")
        return

    if "enum" in schema:
        values = schema["enum"]
        if not isinstance(values, list) or not values:
            raise TypeError(f"Schema enum at {path} must be a non-empty list")
        try:
            import json
            json.dumps(values, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise TypeError(f"Schema enum at {path} must contain JSON values") from error
        return

    expected = schema.get("type")
    if expected is None:
        if set(schema).issubset({"description", "title"}):
            return
        raise TypeError(f"Unsupported schema definition at {path}")
    if expected not in {"string", "integer", "number", "boolean", "null", "object", "array"}:
        raise TypeError(f"Unsupported schema type {expected!r} at {path}")

    if expected == "object":
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        additional = schema.get("additionalProperties", True)
        if not isinstance(properties, dict) or not all(
            isinstance(key, str) for key in properties
        ):
            raise TypeError(f"Schema properties at {path} must use string keys")
        if not isinstance(required, list) or not all(
            isinstance(key, str) for key in required
        ):
            raise TypeError(f"Schema required at {path} must be a list of strings")
        if any(key not in properties for key in required):
            raise ValueError(f"Schema required at {path} references an unknown property")
        if not isinstance(additional, (bool, dict)):
            raise TypeError(f"Schema additionalProperties at {path} must be boolean or object")
        for key, value in properties.items():
            validate_schema_definition(value, f"{path}.{key}")
        if isinstance(additional, dict):
            validate_schema_definition(additional, f"{path}.additionalProperties")

    if expected == "array":
        validate_schema_definition(schema.get("items", {}), f"{path}.items")


def validate_arguments(
    schema: dict[str, Any],
    arguments: dict[str, Any],
    *,
    tool_name: str = "tool",
) -> dict[str, Any]:
    if not isinstance(arguments, dict):
        raise TypeError(f"Arguments for '{tool_name}' must be a dictionary")
    _validate_value(arguments, schema, tool_name)
    return dict(arguments)


def _validate_value(value: Any, schema: dict[str, Any], path: str) -> None:
    if not isinstance(schema, dict):
        raise TypeError(f"Invalid schema at {path}")

    if "anyOf" in schema:
        variants = schema["anyOf"]
        if not isinstance(variants, list) or not variants:
            raise TypeError(f"Invalid anyOf schema at {path}")
        for variant in variants:
            try:
                _validate_value(value, variant, path)
                return
            except (TypeError, ValueError):
                continue
        raise TypeError(f"{path} does not match any allowed type")

    if "enum" in schema:
        values = schema["enum"]
        if not isinstance(values, list) or not any(
            value == item and type(value) is type(item) for item in values
        ):
            raise ValueError(f"{path} must be one of {values!r}")
        return

    expected = schema.get("type")
    checks = {
        "string": lambda item: isinstance(item, str),
        "integer": lambda item: isinstance(item, int) and not isinstance(item, bool),
        "number": lambda item: isinstance(item, (int, float))
        and not isinstance(item, bool)
        and (not isinstance(item, float) or math.isfinite(item)),
        "boolean": lambda item: isinstance(item, bool),
        "null": lambda item: item is None,
        "object": lambda item: isinstance(item, dict),
        "array": lambda item: isinstance(item, list),
    }
    if expected in checks and not checks[expected](value):
        raise TypeError(f"{path} must be of type {expected}")

    if expected == "array":
        items_schema = schema.get("items", {})
        for index, item in enumerate(value):
            _validate_value(item, items_schema, f"{path}[{index}]")

    if expected == "object":
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        if not isinstance(properties, dict) or not isinstance(required, list):
            raise TypeError(f"Invalid object schema at {path}")
        missing = [key for key in required if key not in value]
        if missing:
            raise ValueError(
                f"Missing required argument(s) for '{path}': {', '.join(missing)}"
            )
        additional = schema.get("additionalProperties", True)
        unknown = [key for key in value if key not in properties]
        if additional is False and unknown:
            raise ValueError(f"Unknown argument(s) for '{path}': {', '.join(unknown)}")
        for key, item in value.items():
            if key in properties:
                _validate_value(item, properties[key], f"{path}.{key}")
            elif isinstance(additional, dict):
                _validate_value(item, additional, f"{path}.{key}")
