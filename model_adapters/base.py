"""Shared pieces for all model adapters (one file per model family).

Everything here is provider-neutral and JSON-serialisable:

* neutral message format + helpers (``user``, ``tool_result``)
* ``ModelResponse`` (dataclass, ``.to_dict()``)
* ``ModelError`` with a fixed set of ``kind`` values
* API-key loading (process env first, then ``~/.config/cohere/keys.env``)
* the per-call JSON-lines log under ``.runtime/model_calls/``
* ``ModelAdapter``: the base class every ``<model>.py`` subclasses. A subclass
  implements only ``_complete()``; ``chat()`` / ``chat_json()`` live here.

Neutral messages (plain dicts)::

    {"role": "user", "content": "text"}                       # shorthand
    {"role": "user", "content": [{"type": "text", "text": "..."},
                                 {"type": "image", "path": "/x.jpg"},
                                 {"type": "image", "data_b64": "...", "media_type": "image/jpeg"}]}
    {"role": "assistant", "content": [{"type": "text", "text": "..."},
                                      {"type": "tool_call", "id": "...", "name": "...", "arguments": {...}}],
     "native": {"adapter": "deepseek", "model": "...", "message": {...provider-native...}}}
    {"role": "tool", "tool_call_id": "...", "name": "...", "content": "str" | [parts], "is_error": false}

Tools: ``[{"name": ..., "description": ..., "input_schema": {JSON Schema}}]``.
"""
from __future__ import annotations

import base64
import datetime as _dt
import json
import mimetypes
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from jsonschema import SchemaError
from jsonschema.validators import validator_for
from referencing import Registry
from referencing.exceptions import Unresolvable

PKG_DIR = Path(__file__).resolve().parent
REPO_ROOT = PKG_DIR.parent

# --------------------------------------------------------------------------- errors

ERROR_KINDS = (
    "auth",            # bad / missing-permission key
    "quota",           # balance / quota exhausted (incl. 402, 403 "quota exceeded")
    "rate_limit",      # 429 without quota wording
    "timeout",
    "connection",      # DNS, refused, TLS, proxy
    "bad_request",     # 400/404/413/422: our request is wrong
    "server",          # 5xx, malformed provider response
    "refusal",         # model refused (finish_reason content_filter) where an answer was required
    "config",          # local problem: no key, unsupported capability, bad config file
    "invalid_output",  # chat_json: model output not valid JSON / not matching schema after retry
)
RETRYABLE_KINDS = {"rate_limit", "timeout", "connection", "server"}


class ModelError(Exception):
    def __init__(self, kind: str, message: str, *, status: int | None = None,
                 retryable: bool | None = None, adapter: str | None = None,
                 model: str | None = None):
        if kind not in ERROR_KINDS:
            raise ValueError(f"unknown ModelError kind {kind!r}")
        self.kind = kind
        self.status = status
        self.message = redact(message)
        self.retryable = (kind in RETRYABLE_KINDS) if retryable is None else retryable
        self.adapter = adapter
        self.model = model
        super().__init__(f"[{kind}{'/' + str(status) if status else ''}] {self.message}")

    def to_dict(self) -> dict:
        return {"kind": self.kind, "status": self.status, "message": self.message,
                "retryable": self.retryable, "adapter": self.adapter, "model": self.model}


_QUOTA_WORDS = ("quota", "insufficient balance", "insufficient_balance", "insufficient_quota",
                "billing", "balance", "credit", "arrear", "欠费", "余额")


def classify_http_error(status: int | None, body: Any) -> str:
    """Map an HTTP status + response body (str/dict/None) to a ModelError kind.

    Provider-agnostic; adapters may special-case before calling this.
    """
    text = body if isinstance(body, str) else json.dumps(body, ensure_ascii=False) if body is not None else ""
    low = text.lower()
    quota = any(w in low for w in _QUOTA_WORDS)
    if status == 402:
        return "quota"
    if status in (401, 403):
        return "quota" if quota else "auth"
    if status == 429:
        return "quota" if quota else "rate_limit"
    if status == 408:
        return "timeout"
    if status is not None and status >= 500:
        return "server"
    if status is not None and 400 <= status < 500:
        return "bad_request"
    return "server"


# --------------------------------------------------------------------------- keys

def keys_file() -> Path:
    return Path(os.environ.get("COHERE_KEYS_FILE") or Path.home() / ".config/cohere/keys.env").expanduser()


def _read_keys_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return out
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        k, v = line.split("=", 1)
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
            v = v[1:-1]
        if k.strip() and v:
            out[k.strip()] = v
    return out


_SEEN_SECRETS: set[str] = set()


def _remember(val: str | None) -> None:
    if val and len(val) >= 8:      # short values would mangle every message
        _SEEN_SECRETS.add(val)


def load_key(env_name: str) -> str | None:
    """Process env first, then the keys file. Never print the return value."""
    val = os.environ.get(env_name) or _read_keys_file(keys_file()).get(env_name)
    _remember(val)
    return val or None


def key_present(env_name: str) -> bool:
    return bool(os.environ.get(env_name) or _read_keys_file(keys_file()).get(env_name))


_SK_RE = re.compile(r"(sk-[A-Za-z0-9_\-]{4,}|AQ\.[A-Za-z0-9_\-]{8,}|AIza[A-Za-z0-9_\-]{20,}"
                    r"|(?i:api[ _-]?key)['\"]?\s*[:=]\s*\S+|\w+://[^\s'\"<>]+)")


def redact(text: str) -> str:
    """Remove keys and URLs, which may contain proxy credentials or access tokens."""
    if not text:
        return text
    for k in _SEEN_SECRETS:
        if k and k in text:
            text = text.replace(k, "<redacted>")
    return _SK_RE.sub("<redacted>", text)


# --------------------------------------------------------------------------- messages

def user(text: str | None = None, images: list[str | os.PathLike] | None = None) -> dict:
    """Neutral user message. ``images`` are file paths (e.g. camera JPEGs)."""
    parts: list[dict] = []
    if text:
        parts.append({"type": "text", "text": text})
    for p in images or []:
        parts.append({"type": "image", "path": str(Path(p).expanduser().resolve())})
    if len(parts) == 1 and parts[0]["type"] == "text":
        return {"role": "user", "content": text}
    return {"role": "user", "content": parts}


def tool_result(tool_call_id: str, content: Any, *, name: str | None = None,
                is_error: bool = False, images: list[str | os.PathLike] | None = None) -> dict:
    """Neutral tool-result message. Non-string content is JSON-encoded."""
    if not isinstance(content, (str, list)):
        content = json.dumps(content, ensure_ascii=False)
    if images:
        parts = [{"type": "text", "text": content}] if isinstance(content, str) else list(content)
        parts += [{"type": "image", "path": str(Path(p).expanduser().resolve())} for p in images]
        content = parts
    msg = {"role": "tool", "tool_call_id": tool_call_id, "content": content, "is_error": bool(is_error)}
    if name:
        msg["name"] = name
    return msg


def content_parts(content: Any) -> list[dict]:
    """Normalise str-or-list content to a list of parts."""
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    return list(content)


def image_bytes(part: dict) -> tuple[bytes, str]:
    """(raw bytes, media_type) for a neutral image part."""
    if part.get("data_b64"):
        return base64.b64decode(part["data_b64"]), part.get("media_type") or "image/jpeg"
    path = part.get("path")
    if not path:
        raise ModelError("bad_request", "image part needs 'path' or 'data_b64'")
    try:
        data = Path(path).read_bytes()
    except OSError as e:
        raise ModelError("config", f"cannot read image {path}: {e.strerror}") from None
    mt = part.get("media_type") or mimetypes.guess_type(path)[0] or "image/jpeg"
    return data, mt


def image_data_url(part: dict) -> str:
    data, mt = image_bytes(part)
    return f"data:{mt};base64,{base64.b64encode(data).decode()}"


def count_images(messages: list[dict]) -> int:
    return sum(1 for m in messages for p in content_parts(m.get("content"))
               if isinstance(p, dict) and p.get("type") == "image")


def as_messages(messages: list[dict] | str) -> list[dict]:
    if isinstance(messages, str):
        return [{"role": "user", "content": messages}]
    return list(messages)


# --------------------------------------------------------------------------- response

@dataclass
class ModelResponse:
    text: str
    tool_calls: list[dict]                 # [{"id", "name", "arguments": {...}}]
    stop_reason: str                       # end_turn | tool_use | max_tokens | refusal
    usage: dict                            # {"input", "output", "cache_read", "cache_write", "reasoning"}
    latency_s: float
    adapter: str
    model: str
    assistant_message: dict                # neutral; append to history as-is
    cost: dict | None = None               # {"amount", "currency"} when priced
    system: str | None = None              # "system1/2" when created via for_system
    reasoning: str | None = None           # provider reasoning text (DeepSeek reasoning_content)
    raw_stop_reason: str | None = None     # provider finish_reason, unnormalised
    data: Any = None                       # chat_json: the parsed + validated object

    def to_dict(self) -> dict:
        return asdict(self)


def empty_usage() -> dict:
    return {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0, "reasoning": 0}


def compute_cost(usage: dict, price: dict | None) -> dict | None:
    """price: {"input", "output", "cache_read"?, "currency"} per million tokens.
    usage["input"] includes cache_read tokens."""
    if not price or price.get("input") is None or price.get("output") is None:
        return None
    cr = usage.get("cache_read") or 0
    cr_price = price.get("cache_read", price["input"])
    amount = ((usage.get("input", 0) - cr) * price["input"] + cr * cr_price
              + usage.get("output", 0) * price["output"]) / 1e6
    return {"amount": round(amount, 8), "currency": price.get("currency")}


# --------------------------------------------------------------------------- call log

def runtime_dir() -> Path:
    return Path(os.environ.get("COHERE_RUNTIME_DIR") or REPO_ROOT / ".runtime")


def log_call(record: dict) -> None:
    """Append one JSON line. Never contains message contents or keys. Never raises."""
    try:
        now = _dt.datetime.now().astimezone()
        d = runtime_dir() / "model_calls"
        d.mkdir(parents=True, exist_ok=True)
        rec = {"time": now.isoformat(timespec="milliseconds"), **record}
        with open(d / f"{now:%Y%m%d}.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


# --------------------------------------------------------------------------- JSON helpers

def _validator(schema):
    if not isinstance(schema, (dict, bool)):
        raise ModelError("config", "a JSON Schema must be an object or a boolean")
    cls = validator_for(schema)
    try:
        cls.check_schema(schema)
    except SchemaError as error:
        raise ModelError("config", f"invalid JSON Schema at {error.json_path}: {error.message}") from None
    return cls(schema, registry=Registry())  # Resolve local references without fetching remote schemas.


def _errors(validator, obj, path="$"):
    try:
        return [f"{path}{e.json_path[1:]}: {e.message}" for e in validator.iter_errors(obj)]
    except Unresolvable:
        raise ModelError("config", "unresolvable JSON Schema reference, use local definitions") from None


def validate(obj: Any, schema: dict, path: str = "$") -> list[str]:
    """Return JSON Schema validation errors for a candidate response."""
    return _errors(_validator(schema), obj, path)


_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def extract_json(text: str) -> Any:
    """Parse the JSON value in ``text``: whole text, a ```json fence, or the first
    decodable {...}/[...] inside prose. Raises ValueError."""
    text = (text or "").strip()
    try:
        return json.loads(text)
    except ValueError:
        pass
    for m in _FENCE_RE.finditer(text):
        try:
            return json.loads(m.group(1).strip())
        except ValueError:
            pass
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "{[":
            try:
                return dec.raw_decode(text, i)[0]
            except ValueError:
                continue
    raise ValueError("no JSON object found in model output")


def json_instruction(schema: dict) -> str:
    return ("Respond with a single JSON object only (no prose, no code fences) that conforms to "
            "this JSON Schema:\n" + json.dumps(schema, ensure_ascii=False))


# --------------------------------------------------------------------------- adapter base

class ModelAdapter:
    """Base class. Subclass per model family in ``model_adapters/<name>.py`` and expose
    it as module attribute ``Adapter``. Subclasses set the class attributes and
    implement ``_complete``; they must raise ``ModelError`` for every failure.
    """

    NAME: str = ""                  # registry name == module name
    DEFAULT_MODEL: str = ""
    MODELS: dict[str, dict] = {}    # model -> {"capabilities": {...}, "price": {...}|None, "notes": str}
    API_KEY_ENV: str | None = None
    BASE_URL: str = ""
    DEFAULT_MAX_TOKENS: int = 4096
    DEFAULT_TIMEOUT: float = 300.0
    DEFAULT_CAPABILITIES = {"vision": False, "tools": True, "json_mode": False,
                            "json_schema": False, "effort": False}

    def __init__(self, model: str | None = None, *, base_url: str | None = None,
                 proxy: str | None = None, api_key: str | None = None,
                 timeout: float | None = None, max_tokens: int | None = None,
                 max_retries: int = 2, capabilities: dict | None = None,
                 extra_body: dict | None = None, system: str | None = None):
        self.model = model or self.DEFAULT_MODEL
        self.base_url = base_url or self.BASE_URL
        self.proxy = proxy            # None = direct; env proxies are ignored either way
        self._api_key = api_key
        _remember(api_key)
        _remember(proxy)
        self.timeout = timeout or self.DEFAULT_TIMEOUT
        self.max_tokens = max_tokens or self.DEFAULT_MAX_TOKENS
        self.max_retries = max_retries
        info = self.MODELS.get(self.model, {})
        self.capabilities = {**self.DEFAULT_CAPABILITIES, **info.get("capabilities", {}),
                             **(capabilities or {})}
        self.price = info.get("price")
        self.extra_body = {**info.get("extra_body", {}), **(extra_body or {})}
        self.system = system

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.NAME}:{self.model}{' as ' + self.system if self.system else ''}>"

    # -- helpers for subclasses
    def api_key(self) -> str:
        key = self._api_key or (load_key(self.API_KEY_ENV) if self.API_KEY_ENV else None)
        if not key:
            raise self.error("config", f"{self.API_KEY_ENV} not set (env or {keys_file()})")
        _remember(key)
        return key

    def error(self, kind: str, message: str, status: int | None = None) -> ModelError:
        return ModelError(kind, message, status=status, adapter=self.NAME, model=self.model)

    def current_price(self) -> dict | None:
        """Price in effect now (adapters with time-of-day pricing override)."""
        return self.price

    def describe(self) -> dict:
        return {"adapter": self.NAME, "model": self.model,
                "base_url": self.BASE_URL if self.base_url == self.BASE_URL else "custom",
                "proxy": "configured" if self.proxy else None, "capabilities": self.capabilities, "price": self.price,
                "api_key_env": self.API_KEY_ENV,
                "key_present": bool(self._api_key) or (key_present(self.API_KEY_ENV) if self.API_KEY_ENV else None)}

    # -- to implement
    def _complete(self, messages: list[dict], *, system: str | None, tools: list[dict] | None,
                  max_tokens: int, effort: str | None, timeout: float,
                  json_schema: dict | None) -> ModelResponse:
        """One request. ``json_schema`` is set by chat_json: use native JSON mode /
        structured output if the model supports it (prompt instruction is already added)."""
        raise NotImplementedError

    # -- public API
    def chat(self, messages: list[dict] | str, system: str | None = None,
             tools: list[dict] | None = None, max_tokens: int | None = None,
             effort: str | None = None, timeout: float | None = None) -> ModelResponse:
        return self._logged("chat", as_messages(messages), system, tools, max_tokens, effort,
                            timeout, None)

    def chat_json(self, messages: list[dict] | str, schema: dict, system: str | None = None,
                  max_tokens: int | None = None, effort: str | None = None,
                  timeout: float | None = None, retries: int = 1,
                  return_response: bool = False) -> Any:
        """Ask for a JSON object matching ``schema``; parse, validate, retry with the
        validation error up to ``retries`` times. Returns the object (or the final
        ModelResponse with ``.data`` set when ``return_response=True``)."""
        validator = _validator(schema)
        msgs = as_messages(messages)
        sys_text = (system + "\n\n" if system else "") + json_instruction(schema)
        for attempt in range(retries + 1):
            r = self._logged("chat_json", msgs, sys_text, None, max_tokens, effort, timeout,
                             schema, attempt=attempt)
            if r.stop_reason == "refusal":
                raise self.error("refusal", "model refused to produce the JSON object")
            try:
                data = extract_json(r.text)
                errs = _errors(validator, data)
            except ValueError as e:
                errs = [str(e)]
            if r.stop_reason == "max_tokens":
                errs.append("output was truncated (max_tokens reached)")
            if not errs:
                r.data = data
                return r if return_response else data
            if attempt == retries:
                raise self.error("invalid_output",
                                 f"JSON output invalid after {retries + 1} attempt(s): "
                                 + "; ".join(errs[:5]))
            msgs = msgs + [r.assistant_message, {"role": "user", "content":
                    "Your previous reply was not valid: " + "; ".join(errs[:10])
                    + ". Reply again with only the corrected JSON object."}]

    def _logged(self, call, messages, system, tools, max_tokens, effort, timeout, json_schema,
                attempt=None) -> ModelResponse:
        t0 = time.monotonic()
        rec = {"call": call, "system": self.system, "adapter": self.NAME, "model": self.model,
               "n_messages": len(messages), "n_images": count_images(messages),
               "n_tools": len(tools or [])}
        if attempt is not None:
            rec["attempt"] = attempt
        try:
            r = self._complete(messages, system=system, tools=tools,
                               max_tokens=max_tokens or self.max_tokens, effort=effort,
                               timeout=timeout or self.timeout, json_schema=json_schema)
        except ModelError as e:
            log_call({**rec, "ok": False, "latency_s": round(time.monotonic() - t0, 3),
                      "error_kind": e.kind, "error_status": e.status})
            raise
        r.system = self.system
        log_call({**rec, "ok": True, "latency_s": r.latency_s, "usage": r.usage, "cost": r.cost,
                  "stop_reason": r.stop_reason, "raw_stop_reason": r.raw_stop_reason,
                  "n_tool_calls": len(r.tool_calls)})
        return r
