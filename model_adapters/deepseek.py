"""DeepSeek adapter: official ``openai`` SDK against https://api.deepseek.com.

    from model_adapters import get_model
    m = get_model("deepseek")                          # deepseek-v4-pro
    m = get_model("deepseek", model="deepseek-flash")

* Direct connection by default: HTTP(S)_PROXY / ALL_PROXY from the environment are
  ignored (``trust_env=False``); pass ``proxy="http://..."`` to use one explicitly.
* Key: ``DEEPSEEK_API_KEY`` (env, then ~/.config/cohere/keys.env).
* Images: only if the model's ``capabilities.vision`` is true, else a ``config``
  error is raised before anything is sent.
* Thinking is ON by default for both models (output tokens include reasoning, so
  keep max_tokens generous). ``effort`` maps to DeepSeek ``reasoning_effort``
  (none|low|high|max; ``none`` disables thinking).
* ``reasoning_content`` (thinking text) is returned as ``ModelResponse.reasoning`` and
  kept in ``assistant_message["native"]``. It is replayed verbatim to the same model:
  DeepSeek requires it on every later request that carries ``tools`` (400 otherwise)
  and ignores it on requests without tools. History produced by a *different* model
  has no reasoning to replay; mixing models inside one thinking+tools conversation
  may therefore be rejected by DeepSeek.
* Facts from https://api-docs.deepseek.com (2026-11-19): deepseek-flash accepts
  images, deepseek-v4-pro does not; JSON mode = response_format json_object (no
  json_schema; invalid JSON comes back as blank content -> chat_json retries);
  prices USD/M tokens, peak (weekday UTC 01-04, 06-10) = 2x off-peak.
"""
from __future__ import annotations

import datetime as _dt
import json
import time
from typing import Any

from .base import (ModelAdapter, ModelResponse, classify_http_error, compute_cost,
                   content_parts, empty_usage, image_data_url)

# Cost estimates for the registered models.
# price = OFF-PEAK USD per 1M tokens; peak hours cost PEAK_MULTIPLIER x.
MODELS: dict[str, dict] = {
    "deepseek-v4-pro": {
        "capabilities": {"vision": False, "tools": True, "json_mode": True,
                         "json_schema": False, "effort": True},
        "price": {"input": 0.66, "cache_read": 0.022, "output": 1.98, "currency": "USD"},
        "notes": "default; no vision; 1M ctx; thinking by default",
    },
    "deepseek-flash": {
        "capabilities": {"vision": True, "tools": True, "json_mode": True,
                         "json_schema": False, "effort": True},
        "price": {"input": 0.15, "cache_read": 0.003, "output": 0.6, "currency": "USD"},
        "notes": "fast/cheap; vision; 1M ctx; thinking by default",
    },
}
PEAK_MULTIPLIER = 2.0
PEAK_UTC_HOURS = ((1, 4), (6, 10))     # Mon-Fri; Chinese public holidays not modelled

_FINISH = {"stop": "end_turn", "tool_calls": "tool_use", "function_call": "tool_use",
           "length": "max_tokens", "content_filter": "refusal"}


def is_peak(now: _dt.datetime | None = None) -> bool:
    now = (now or _dt.datetime.now(_dt.timezone.utc)).astimezone(_dt.timezone.utc)
    return now.weekday() < 5 and any(a <= now.hour < b for a, b in PEAK_UTC_HOURS)


class DeepSeekAdapter(ModelAdapter):
    NAME = "deepseek"
    DEFAULT_MODEL = "deepseek-v4-pro"
    MODELS = MODELS
    API_KEY_ENV = "DEEPSEEK_API_KEY"
    BASE_URL = "https://api.deepseek.com"
    DEFAULT_MAX_TOKENS = 32768        # thinking tokens count toward this (API max 393216)

    _client_obj = None

    # ------------------------------------------------------------------ client
    def _client(self):
        if self._client_obj is None:
            try:
                import openai
            except ImportError:
                raise self.error("config", "openai SDK not installed (pip install openai)") from None
            key = self.api_key()
            try:
                http = openai.DefaultHttpxClient(trust_env=False, proxy=self.proxy)
                self._client_obj = openai.OpenAI(api_key=key, base_url=self.base_url,
                                                 http_client=http, max_retries=self.max_retries,
                                                 timeout=self.timeout)
            except (ValueError, TypeError, ImportError, openai.OpenAIError) as error:
                raise self.error("config", f"cannot initialize DeepSeek client ({type(error).__name__})") from None
        return self._client_obj

    # ------------------------------------------------------------------ neutral -> native
    def to_native(self, messages: list[dict], system: str | None) -> list[dict]:
        out: list[dict] = [{"role": "system", "content": system}] if system else []
        # index of the last user message that is a real prompt (not a tool result)
        for m in messages:
            role = m.get("role")
            if role in ("user", "system"):
                out.append({"role": role, "content": self._user_content(m.get("content"))})
            elif role == "assistant":
                out.append(self._assistant_native(m))
            elif role == "tool":
                text, imgs = [], []
                for p in content_parts(m.get("content")):
                    if p.get("type") == "image":
                        imgs.append(p)
                    else:
                        text.append(p.get("text", ""))
                body = "\n".join(text)
                if m.get("is_error"):
                    body = "ERROR: " + body
                if imgs:   # DeepSeek accepts image parts directly in tool messages
                    self._check_vision(len(imgs))
                    content: Any = ([{"type": "text", "text": body}] if body else []) + [
                        {"type": "image_url", "image_url": {"url": image_data_url(p)}} for p in imgs]
                else:
                    content = body
                out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": content})
            else:
                raise self.error("bad_request", f"unknown message role {role!r}")
        return out

    def _check_vision(self, n: int):
        if n and not self.capabilities.get("vision"):
            raise self.error("config", f"{self.model} does not accept images "
                             f"(capabilities.vision=false); {n} image(s) in request")

    def _user_content(self, content: Any) -> Any:
        parts = content_parts(content)
        imgs = [p for p in parts if p.get("type") == "image"]
        self._check_vision(len(imgs))
        if not imgs:   # plain string: maximally compatible
            return "\n".join(p.get("text", "") for p in parts)
        native = []
        for p in parts:
            if p.get("type") == "image":
                native.append({"type": "image_url", "image_url": {"url": image_data_url(p)}})
            else:
                native.append({"type": "text", "text": p.get("text", "")})
        return native

    def _assistant_native(self, m: dict) -> dict:
        nat = m.get("native") or {}
        if nat.get("adapter") == self.NAME and nat.get("model") == self.model and nat.get("message"):
            return dict(nat["message"])
        text, calls = [], []
        for p in content_parts(m.get("content")):
            if p.get("type") == "tool_call":
                calls.append({"id": p["id"], "type": "function",
                              "function": {"name": p["name"],
                                           "arguments": json.dumps(p.get("arguments", {}),
                                                                   ensure_ascii=False)}})
            elif p.get("type") == "text":
                text.append(p.get("text", ""))
        msg: dict = {"role": "assistant", "content": "\n".join(text) or None}
        if calls:
            msg["tool_calls"] = calls
        return msg

    def current_price(self) -> dict | None:
        if not self.price:
            return None
        if not is_peak():
            return self.price
        return {k: (v * PEAK_MULTIPLIER if isinstance(v, (int, float)) else v)
                for k, v in self.price.items()}

    @staticmethod
    def tools_native(tools: list[dict] | None) -> list[dict] | None:
        if not tools:
            return None
        return [{"type": "function", "function": {
            "name": t["name"], "description": t.get("description", ""),
            "parameters": t.get("input_schema") or {"type": "object", "properties": {}}}}
            for t in tools]

    # ------------------------------------------------------------------ request
    def _complete(self, messages, *, system, tools, max_tokens, effort, timeout, json_schema):
        native_msgs = self.to_native(messages, system)
        kwargs: dict = {"model": self.model, "messages": native_msgs, "max_tokens": max_tokens,
                        "timeout": timeout}
        if tools:
            if not self.capabilities.get("tools"):
                raise self.error("config", f"{self.model} does not support tools")
            kwargs["tools"] = self.tools_native(tools)
        if json_schema is not None:
            if self.capabilities.get("json_schema"):
                kwargs["response_format"] = {"type": "json_schema", "json_schema": {
                    "name": "output", "schema": json_schema}}
            elif self.capabilities.get("json_mode"):
                kwargs["response_format"] = {"type": "json_object"}
        if effort and self.capabilities.get("effort"):
            kwargs["reasoning_effort"] = effort      # otherwise ignored (documented)
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body

        client = self._client()
        import openai
        t0 = time.monotonic()
        try:
            resp = client.chat.completions.create(**kwargs)
        except openai.APITimeoutError as e:
            raise self.error("timeout", f"request timed out: {e}") from None
        except openai.APIConnectionError as e:
            cause = e.__cause__ or e.__context__
            raise self.error("connection", f"{e}{': ' + repr(cause) if cause else ''}") from None
        except openai.APIStatusError as e:
            body = e.body if e.body is not None else _safe_text(e.response)
            raise self.error(classify_http_error(e.status_code, body),
                             _err_text(body) or str(e), status=e.status_code) from None
        except openai.OpenAIError as e:
            raise self.error("server", f"{type(e).__name__}: {e}") from None
        latency = round(time.monotonic() - t0, 3)
        return self._parse(resp, latency)

    # ------------------------------------------------------------------ native -> neutral
    def _parse(self, resp, latency: float) -> ModelResponse:
        if not getattr(resp, "choices", None):
            raise self.error("server", "response has no choices")
        choice = resp.choices[0]
        msg = choice.message
        finish = choice.finish_reason
        if finish in ("insufficient_system_resource", "aborted"):  # generation cut short
            raise self.error("server", f"DeepSeek finish_reason={finish}")
        stop = _FINISH.get(finish, "end_turn")
        if getattr(msg, "refusal", None):
            stop = "refusal"
        text = msg.content or ""
        reasoning = getattr(msg, "reasoning_content", None)
        if reasoning is None and getattr(msg, "model_extra", None):
            reasoning = msg.model_extra.get("reasoning_content")

        tool_calls, native_calls = [], []
        for tc in msg.tool_calls or []:
            raw = tc.function.arguments or ""
            try:
                args = json.loads(raw) if raw.strip() else {}
                if not isinstance(args, dict):
                    args = {"_value": args}
            except ValueError:
                args = {"_unparsed": raw}
            tool_calls.append({"id": tc.id, "name": tc.function.name, "arguments": args})
            native_calls.append({"id": tc.id, "type": "function",
                                 "function": {"name": tc.function.name, "arguments": raw}})
        if tool_calls and stop == "end_turn":
            stop = "tool_use"

        native_msg: dict = {"role": "assistant", "content": msg.content}
        if native_calls:
            native_msg["tool_calls"] = native_calls
        if reasoning:
            native_msg["reasoning_content"] = reasoning
        neutral = [{"type": "text", "text": text}] if text else []
        neutral += [{"type": "tool_call", **tc} for tc in tool_calls]
        assistant = {"role": "assistant", "content": neutral,
                     "native": {"adapter": self.NAME, "model": self.model, "message": native_msg}}

        usage = empty_usage()
        u = getattr(resp, "usage", None)
        if u is not None:
            extra = getattr(u, "model_extra", None) or {}
            usage["input"] = u.prompt_tokens or 0
            usage["output"] = u.completion_tokens or 0
            ptd = getattr(u, "prompt_tokens_details", None)
            usage["cache_read"] = (extra.get("prompt_cache_hit_tokens")
                                   or (getattr(ptd, "cached_tokens", 0) if ptd else 0) or 0)
            ctd = getattr(u, "completion_tokens_details", None)
            usage["reasoning"] = (getattr(ctd, "reasoning_tokens", 0) if ctd else 0) or 0
        return ModelResponse(text=text, tool_calls=tool_calls, stop_reason=stop, usage=usage,
                             latency_s=latency, adapter=self.NAME,
                             model=self.model,
                             assistant_message=assistant, cost=compute_cost(usage, self.current_price()),
                             reasoning=reasoning, raw_stop_reason=finish)


def _safe_text(response) -> str:
    try:
        return response.text
    except Exception:
        return ""


def _err_text(body: Any) -> str:
    if isinstance(body, dict):
        err = body.get("error", body)
        if isinstance(err, dict):
            return str(err.get("message") or err)
        return str(err)
    return str(body or "")[:500]


Adapter = DeepSeekAdapter
