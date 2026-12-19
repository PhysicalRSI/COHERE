"""Uniform LLM/VLM access for system2 / system1.

    from model_adapters import get_model, for_system, user, tool_result
    m = for_system("system1")                       # per systems.json
    m = get_model("deepseek", model="deepseek-flash")
    r = m.chat([user("hi")]); r.text, r.to_dict()

Registry: every module ``model_adapters/<name>.py`` that defines ``Adapter``
(a ``ModelAdapter`` subclass) is a model family usable as ``get_model("<name>")``.
"""
from __future__ import annotations

import importlib
import json
import os
import pkgutil
from pathlib import Path

from .base import (ERROR_KINDS, ModelAdapter, ModelError, ModelResponse, extract_json, user,
                   tool_result, validate)

__all__ = ["get_model", "for_system", "user", "tool_result", "ModelAdapter", "ModelError",
           "ModelResponse", "ERROR_KINDS", "available_adapters", "load_systems", "resolve",
           "validate", "extract_json"]

_PKG = Path(__file__).resolve().parent
SYSTEMS = ("system2", "system1")


def available_adapters() -> list[str]:
    return sorted(m.name for m in pkgutil.iter_modules([str(_PKG)])
                  if not m.name.startswith("_") and m.name != "base")


def adapter_class(name: str) -> type[ModelAdapter]:
    if name not in available_adapters():
        raise ModelError("config", f"unknown adapter {name!r}; have {available_adapters()}")
    mod = importlib.import_module(f"{__name__}.{name}")
    cls = getattr(mod, "Adapter", None)
    if cls is None:
        raise ModelError("config", f"model_adapters/{name}.py defines no `Adapter`")
    return cls


def get_model(name: str, model: str | None = None, **options) -> ModelAdapter:
    """``name`` = adapter module (e.g. "deepseek"); ``model`` = provider model id
    (default: the adapter's DEFAULT_MODEL); ``options`` go to the adapter constructor
    (base_url, proxy, timeout, max_tokens, max_retries, capabilities, extra_body)."""
    return adapter_class(name)(model, **options)


def systems_file() -> Path:
    return Path(os.environ.get("COHERE_SYSTEMS_CONFIG") or _PKG / "systems.json")


def load_systems() -> dict:
    p = systems_file()
    try:
        data = json.loads(p.read_text())
    except (OSError, ValueError) as e:
        raise ModelError("config", f"cannot read systems config {p}: {e}") from None
    if not isinstance(data, dict):
        raise ModelError("config", f"expected an object in {p}")
    systems = {k: v for k, v in data.items() if not k.startswith("_")}
    for name, cfg in systems.items():
        if (not isinstance(cfg, dict) or not isinstance(cfg.get("adapter"), str)
                or not isinstance(cfg.get("model"), (str, type(None))) or not isinstance(cfg.get("options", {}), dict)):
            raise ModelError("config", f"invalid system {name!r} in {p}")
    return systems


def for_system(system: str, **options) -> ModelAdapter:
    """Adapter configured for system2 / system1 in systems.json."""
    cfg = load_systems().get(system)
    if not cfg or "adapter" not in cfg:
        raise ModelError("config", f"{system!r} not configured in {systems_file()}")
    return get_model(cfg["adapter"], cfg.get("model"),
                     **{**cfg.get("options", {}), **options, "system": system})


def resolve(target: str, **options) -> ModelAdapter:
    """CLI helper: a system name, an adapter name, or a model id of some adapter."""
    if target in SYSTEMS or target in load_systems():
        return for_system(target, **options)
    if target in available_adapters():
        return get_model(target, **options)
    for name in available_adapters():
        if target in adapter_class(name).MODELS:
            return get_model(name, target, **options)
    raise ModelError("config", f"{target!r} is not a system, adapter or known model")
