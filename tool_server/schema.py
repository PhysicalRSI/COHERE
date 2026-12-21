"""The registration, MCP and hook views of a tool's parameter schema."""
from __future__ import annotations

import inspect
import json

import jsonschema

from tools import _common

CONTEXT = ("frames", "obs", "arms", "geometry")


def tool_schema(module, *, hook=False):
    """Hide managed arguments without losing definitions or cross-field constraints."""
    spec = module.SPEC
    params = spec["params"]
    accepted = inspect.signature(module.run).parameters
    hidden = {"wait", "timeout_s", "dry_run"}
    if not hook:
        hidden.add("duration_s")
    if not spec["moves_robot"]:
        hidden.update((*CONTEXT, "return_images"))
    properties = {k: v for k, v in params.get("properties", {}).items() if k not in hidden}
    for option in ("robot", "reference"):
        if option in accepted:
            properties.setdefault(option, _common.MOVE_PARAMS[option])
    if not hook and not spec["moves_robot"]:
        properties["return_image"] = {"type": "boolean", "default": False,
                                      "description": "Attach images returned by the perception tool."}
    return {**params, "properties": properties, "additionalProperties": False,
            "required": [k for k in params.get("required", ()) if k not in hidden]}


def _required(schema):
    """Collect keys needed in every alternative of an object schema."""
    if not isinstance(schema, dict):
        return set()
    required = set(schema.get("required", ()))
    for branch in schema.get("allOf", ()):
        required.update(_required(branch))
    for keyword in ("oneOf", "anyOf"):
        choices = [_required(branch) for branch in schema.get(keyword, ()) if branch is not False]
        if choices:
            required.update(set.intersection(*choices))
    return required


def validate_tool(module, name):
    """Check both the authored schema and the arguments the server can pass to run()."""
    spec = getattr(module, "SPEC", None)
    if not isinstance(spec, dict) or not callable(getattr(module, "run", None)):
        raise ValueError("expected a SPEC dictionary and callable run()")
    if spec.get("name") != name:
        raise ValueError("SPEC.name must match the module name")
    if not isinstance(spec.get("description"), str) or not spec["description"].strip():
        raise ValueError("SPEC.description must be a nonempty string")
    if spec.get("version") is None or not isinstance(spec.get("moves_robot"), bool):
        raise ValueError("SPEC requires a version and a boolean moves_robot")
    params = spec.get("params")
    if not isinstance(params, dict) or params.get("type") != "object":
        raise ValueError("SPEC.params must be an object schema")
    json.dumps(spec, allow_nan=False)
    validator = jsonschema.validators.validator_for(params)
    validator.check_schema(params)
    missing = set(params.get("required", ())) - params.get("properties", {}).keys()
    if missing:
        raise ValueError(f"required but absent from properties: {sorted(missing)}")
    schema = tool_schema(module)
    validator.check_schema(schema)
    signature = inspect.signature(module.run)
    names = set(schema["properties"]) - {"return_image"}
    injected = {"wait"}
    if not spec["moves_robot"]:
        injected.update((*CONTEXT, "return_images"))
    supplied = injected.intersection(signature.parameters)
    signature.bind(**dict.fromkeys(names | supplied))
    signature.bind(**dict.fromkeys((names & _required(schema)) | supplied))
