"""JSON Schema generation and lightweight argument validation."""
from __future__ import annotations
import inspect, types
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

def schema_from_callable(function: Any) -> dict[str, Any]:
    signature = inspect.signature(function)
    try: hints = get_type_hints(function)
    except (NameError, TypeError): hints = {}
    properties, required = {}, []
    for name, parameter in signature.parameters.items():
        if parameter.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            raise TypeError(f"Tool parameter '{name}' cannot use *args or **kwargs")
        annotation = hints.get(name, parameter.annotation)
        if annotation is inspect.Parameter.empty:
            raise TypeError(f"Tool parameter '{name}' must have a type annotation")
        properties[name] = annotation_to_schema(annotation)
        if parameter.default is inspect.Parameter.empty: required.append(name)
    return {"type":"object","properties":properties,"required":required,"additionalProperties":False}

def annotation_to_schema(annotation: Any) -> dict[str, Any]:
    origin, args = get_origin(annotation), get_args(annotation)
    if origin is Literal:
        if not args: raise TypeError("Literal annotations must contain values")
        return {"enum":list(args)}
    if origin in (Union, types.UnionType):
        return {"anyOf":[annotation_to_schema(item) for item in args]}
    primitives = {str:"string",bool:"boolean",int:"integer",float:"number",type(None):"null"}
    if annotation in primitives: return {"type":primitives[annotation]}
    if annotation is Any: return {}
    if origin is list: return {"type":"array","items":annotation_to_schema(args[0] if args else Any)}
    if origin is dict:
        key_type, value_type = args if len(args)==2 else (str,Any)
        if key_type is not str: raise TypeError("Tool dictionaries must use string keys")
        return {"type":"object","additionalProperties":annotation_to_schema(value_type)}
    raise TypeError(f"Unsupported tool parameter annotation: {annotation!r}")

def validate_arguments(schema: dict[str, Any], arguments: dict[str, Any], *, tool_name: str="tool") -> dict[str, Any]:
    if not isinstance(arguments,dict): raise TypeError(f"Arguments for '{tool_name}' must be a dictionary")
    props=schema.get("properties",{})
    missing=[key for key in schema.get("required",[]) if key not in arguments]
    if missing: raise ValueError(f"Missing required argument(s) for '{tool_name}': {', '.join(missing)}")
    unknown=[key for key in arguments if key not in props]
    if unknown and schema.get("additionalProperties",False) is False:
        raise ValueError(f"Unknown argument(s) for '{tool_name}': {', '.join(unknown)}")
    for key,value in arguments.items():
        if key in props: _validate_value(value,props[key],f"{tool_name}.{key}")
    return dict(arguments)

def _validate_value(value: Any, schema: dict[str, Any], path: str) -> None:
    if "anyOf" in schema:
        for variant in schema["anyOf"]:
            try: _validate_value(value,variant,path); return
            except (TypeError,ValueError): pass
        raise TypeError(f"{path} does not match any allowed type")
    if "enum" in schema:
        if not any(value==item and type(value) is type(item) for item in schema["enum"]):
            raise ValueError(f"{path} must be one of {schema['enum']!r}")
        return
    expected=schema.get("type")
    checks={"string":lambda x:isinstance(x,str),"integer":lambda x:isinstance(x,int) and not isinstance(x,bool),
      "number":lambda x:isinstance(x,(int,float)) and not isinstance(x,bool),"boolean":lambda x:isinstance(x,bool),
      "null":lambda x:x is None,"object":lambda x:isinstance(x,dict),"array":lambda x:isinstance(x,list)}
    if expected in checks and not checks[expected](value): raise TypeError(f"{path} must be of type {expected}")
    if expected=="array":
        for i,item in enumerate(value): _validate_value(item,schema.get("items",{}),f"{path}[{i}]")
    if expected=="object" and isinstance(schema.get("additionalProperties"),dict):
        for key,item in value.items(): _validate_value(item,schema["additionalProperties"],f"{path}.{key}")
