"""Closed-set Gemini decisions over a shared input using the google-genai SDK.

Use decide(), yes_no() or choose() for classification. The adapter accepts text,
structured parts and files. A proxy can be set per adapter or via COHERE_GEMINI_PROXY.
"""
from __future__ import annotations

import base64
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .base import (ModelAdapter, ModelError, classify_http_error, content_parts, image_bytes,
                   log_call, redact)

MODELS: dict[str, dict] = {
    "gemini-decision-1": {
        "capabilities": {"vision": True, "tools": False, "json_mode": False, "json_schema": False,
                         "effort": False, "chat": False, "decide": True},
        "price": {"input": 0.10, "output": 0.0, "currency": "USD"},
        "notes": "closed-set decisions only (noul/choice/score); launched 2026-11-11",
    },
}

QID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
_BLOCK_CODES = ("prohibited_content", "image_safety", "content_blocked", "blocklist", "safety")
_MEDIA_TYPES = ("image", "audio", "video", "document")
_IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".heic", ".heif"}


@dataclass
class DecisionResponse:
    answers: dict              # {qid: {"type", "value", "probabilities", "confidence", "legend"?}}
    usage: dict                # {"input", "output", "total", "by_modality": {modality: tokens}}
    cost_usd: float | None
    latency_s: float
    model: str
    adapter: str = "gemini"
    blocked: bool = False
    block_reason: str | None = None
    system: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class GeminiDecisionAdapter(ModelAdapter):
    NAME = "gemini"
    DEFAULT_MODEL = "gemini-decision-1"
    MODELS = MODELS
    API_KEY_ENV = "GEMINI_API_KEY"
    BASE_URL = "https://generativelanguage.googleapis.com"
    API_VERSION = "v1beta"
    DEFAULT_TIMEOUT = 30.0

    def __init__(self, model: str | None = None, *, proxy: str | None = None,
                 max_retries: int = 1, **kw):
        if proxy is None:
            proxy = os.environ.get("COHERE_GEMINI_PROXY") or "direct"
        super().__init__(model, max_retries=max_retries,
                         proxy=None if proxy.lower() in ("", "direct", "none") else proxy, **kw)
        self._client_obj = None

    # ------------------------------------------------------------------ not a chat model
    def _not_chat(self):
        return self.error("config", f"{self.model} only answers closed-set questions; use decide()")

    def chat(self, *a, **kw):
        raise self._not_chat()

    def chat_json(self, *a, **kw):
        raise self._not_chat()

    def _complete(self, *a, **kw):
        raise self._not_chat()

    # ------------------------------------------------------------------ client
    def _client(self):
        if self._client_obj is None:
            try:
                import httpx2
                from google import genai
                from google.genai import types
            except ImportError:
                raise self.error("config", "google-genai SDK not installed "
                                 "(pip install 'google-genai>=3.2')") from None
            http = httpx2.Client(trust_env=False, proxy=self.proxy, timeout=self.timeout,
                                 follow_redirects=True)
            self._client_obj = genai.Client(api_key=self.api_key(), http_options=types.HttpOptions(
                api_version=self.API_VERSION, base_url=self.base_url, httpx_client=http,
                timeout=int(self.timeout * 1000),
                retry_options=types.HttpRetryOptions(attempts=self.max_retries + 1,
                                                     initial_delay=0.3, max_delay=2.0)))
        return self._client_obj

    # ------------------------------------------------------------------ conversion + validation
    def to_native_input(self, inp: Any) -> Any:
        """Neutral input -> list of Decisions content blocks (adjacent text joined by "\\n")."""
        if isinstance(inp, dict) and "role" in inp:
            inp = inp.get("content")
        if isinstance(inp, (str, Path, dict)):
            inp = [inp]
        parts: list[dict] = []
        for x in inp or []:
            if isinstance(x, Path) or (isinstance(x, str) and Path(x).suffix.lower() in _IMAGE_EXT
                                       and Path(x).is_file()):
                parts.append({"type": "image", "path": str(x)})
            elif isinstance(x, str):
                parts.append({"type": "text", "text": x})
            elif isinstance(x, dict):
                parts += content_parts([x])
            else:
                raise self.error("bad_request", f"unsupported input element {type(x).__name__}")
        blocks: list[dict] = []
        for p in parts:
            t = p.get("type")
            if t == "text":
                text = p.get("text") or ""
                if not text:
                    continue
                if blocks and blocks[-1]["type"] == "text":
                    blocks[-1]["text"] += "\n" + text
                else:
                    blocks.append({"type": "text", "text": text})
            elif t in _MEDIA_TYPES:
                data, mt = image_bytes(p)
                b = {"type": t, "data": base64.b64encode(data).decode(), "mime_type": mt}
                if t == "image" and p.get("resolution"):
                    b["resolution"] = p["resolution"]
                blocks.append(b)
            else:
                raise self.error("bad_request", f"unsupported input part type {t!r}")
        if not blocks:
            raise self.error("bad_request", "decide() input is empty")
        return blocks

    def validate_questions(self, questions: dict) -> dict:
        def bad(msg):
            return self.error("bad_request", msg)
        if not isinstance(questions, dict) or not 1 <= len(questions) <= 1000:
            raise bad("questions must be a dict with 1..1000 entries")
        out = {}
        for qid, q in questions.items():
            if not isinstance(qid, str) or not QID_RE.match(qid):
                raise bad(f"question id {qid!r} must match [A-Za-z0-9_-]{{1,64}}")
            if not isinstance(q, dict):
                raise bad(f"{qid}: question must be a dict")
            t, instr, crit = q.get("type"), q.get("instructions"), q.get("criteria")
            if not isinstance(instr, str) or not instr.strip():
                raise bad(f"{qid}: 'instructions' must be a non-empty string (the model never sees the id)")
            if t == "noul":
                if crit is not None:
                    if not isinstance(crit, dict) or not set(crit) <= {"true_description",
                                                                      "false_description"}:
                        raise bad(f"{qid}: noul criteria may only have true_description/false_description")
                    crit = {k: v for k, v in crit.items() if v}
            elif t == "choice":
                if not isinstance(crit, dict) or not 2 <= len(crit) <= 255:
                    raise bad(f"{qid}: choice criteria must be a dict of 2..255 options")
                for oid, desc in crit.items():
                    if (not isinstance(oid, str) or not oid or oid != oid.strip()
                            or _CTRL_RE.search(oid)):
                        raise bad(f"{qid}: invalid option id {oid!r}")
                    if not isinstance(desc, str):
                        raise bad(f"{qid}: option {oid!r} description must be a string")
            elif t == "score":
                if (not isinstance(crit, list) or not 2 <= len(crit) <= 255
                        or not all(isinstance(c, str) and c.strip() for c in crit)):
                    raise bad(f"{qid}: score criteria must be a list of 2..255 non-empty level descriptions")
            else:
                raise bad(f"{qid}: type must be noul | choice | score, got {t!r}")
            nq = {"type": t, "instructions": instr}
            if crit:
                nq["criteria"] = crit
            out[qid] = nq
        return out

    # ------------------------------------------------------------------ errors
    def _map_exception(self, e: Exception) -> ModelError:
        names = {c.__name__ for c in type(e).__mro__}
        status = getattr(e, "status_code", None)
        if "APITimeoutError" in names or "TimeoutException" in names:
            return self.error("timeout", f"request timed out: {e}")
        if status is None and ("APIConnectionError" in names or "HTTPError" in names):
            return self.error("connection", f"{type(e).__name__}: {e}")
        if status is None:
            if "ValidationError" in names:
                return self.error("bad_request", f"{type(e).__name__}: {str(e)[:300]}")
            return self.error("server", f"{type(e).__name__}: {str(e)[:300]}")
        body = getattr(e, "body", None)
        text = redact(str(body if body is not None else e))
        low = text.lower()
        msg = text[:500]
        if isinstance(body, dict) and isinstance(body.get("error"), dict):
            err = body["error"]
            msg = redact(f"{err.get('status', '')} {err.get('message', '')}".strip())
        if "location is not supported" in low:
            return self.error("config", msg, status)
        if "api key not valid" in low or "api_key_invalid" in low:
            return self.error("auth", msg, status)
        if status == 400 and any(c in low for c in _BLOCK_CODES):
            return self.error("refusal", "input blocked: " + msg, status)
        return self.error(classify_http_error(status, body if body is not None else text), msg, status)

    # ------------------------------------------------------------------ API
    def decide(self, input: Any, questions: dict, *, timeout: float | None = None
               ) -> DecisionResponse:
        qs = self.validate_questions(questions)
        blocks = self.to_native_input(input)
        rec = {"call": "decide", "system": self.system, "adapter": self.NAME, "model": self.model,
               "n_questions": len(qs), "n_images": sum(b["type"] == "image" for b in blocks)}
        t0 = time.monotonic()
        try:
            client = self._client()
            kwargs = {"model": self.model, "input": blocks, "questions": qs}
            if timeout:
                kwargs["timeout"] = timeout
            resp = client.decisions.create(**kwargs)
        except ModelError as e:
            log_call({**rec, "ok": False, "latency_s": round(time.monotonic() - t0, 3),
                      "error_kind": e.kind, "error_status": e.status})
            raise
        except Exception as e:  # SDK / transport errors -> ModelError
            me = self._map_exception(e)
            log_call({**rec, "ok": False, "latency_s": round(time.monotonic() - t0, 3),
                      "error_kind": me.kind, "error_status": me.status})
            raise me from None
        latency = round(time.monotonic() - t0, 3)
        r = self._parse(resp, latency)
        log_call({**rec, "ok": True, "latency_s": latency, "usage": r.usage,
                  "cost": {"amount": r.cost_usd, "currency": "USD"} if r.cost_usd is not None else None,
                  "blocked": r.blocked, "block_reason": r.block_reason})
        return r

    def _parse(self, resp: Any, latency: float) -> DecisionResponse:
        d = resp.model_dump() if hasattr(resp, "model_dump") else dict(resp)
        answers = {}
        for qid, a in (d.get("answers") or {}).items():
            t = a.get("type")
            if t == "noul":
                p = a.get("noul")
                ans = {"type": t, "value": p, "confidence": a.get("confidence"),
                       "probabilities": {"true": p, "false": round(1 - p, 6)} if p is not None else None}
            elif t == "choice":
                ans = {"type": t, "value": a.get("choice"), "confidence": a.get("confidence"),
                       "probabilities": a.get("probabilities")}
            elif t == "score":
                ans = {"type": t, "value": a.get("score"), "confidence": a.get("confidence"),
                       "probabilities": a.get("probabilities"), "legend": a.get("legend")}
            else:
                ans = {"type": t, "value": None, "confidence": a.get("confidence"),
                       "probabilities": a.get("probabilities"), "raw": a}
            answers[qid] = ans
        u = d.get("usage") or {}
        usage = {"input": u.get("total_input_tokens") or 0, "output": u.get("total_output_tokens") or 0,
                 "total": u.get("total_tokens") or 0,
                 "by_modality": {m.get("modality"): m.get("tokens")
                                 for m in (u.get("input_tokens_by_modality") or [])}}
        price = self.current_price() or {}
        cost = None
        if price.get("input") is not None:
            cost = round((usage["input"] * price["input"]
                          + usage["output"] * (price.get("output") or 0)) / 1e6, 10)
        pf = d.get("prompt_feedback") or {}
        reason = pf.get("block_reason")
        reason = getattr(reason, "value", reason)
        return DecisionResponse(answers=answers, usage=usage, cost_usd=cost, latency_s=latency,
                                model=self.model, adapter=self.NAME, blocked=bool(reason),
                                block_reason=str(reason) if reason else None, system=self.system)

    # ------------------------------------------------------------------ convenience
    def _one(self, input, q: dict, timeout) -> dict:
        r = self.decide(input, {"q": q}, timeout=timeout)
        if r.blocked or "q" not in r.answers:
            raise self.error("refusal", f"input blocked ({r.block_reason or 'no answer returned'})")
        return r.answers["q"]

    def yes_no(self, input: Any, question: str, true_description: str | None = None,
               false_description: str | None = None, *, timeout: float | None = None) -> float:
        """P(yes) in [0.01, 0.99]."""
        q: dict = {"type": "noul", "instructions": question}
        crit = {k: v for k, v in (("true_description", true_description),
                                  ("false_description", false_description)) if v}
        if crit:
            q["criteria"] = crit
        return self._one(input, q, timeout)["value"]

    def choose(self, input: Any, question: str, options: dict[str, str], *,
               timeout: float | None = None) -> tuple[str, dict]:
        """(winning option id, {option: probability})."""
        a = self._one(input, {"type": "choice", "instructions": question, "criteria": options}, timeout)
        return a["value"], a["probabilities"]

    def score(self, input: Any, question: str, levels: list[str], *,
              timeout: float | None = None) -> tuple[float, dict]:
        """(expected level sum k*p_k, {"0": p0, ...}); levels ordered low -> high."""
        a = self._one(input, {"type": "score", "instructions": question, "criteria": levels}, timeout)
        return a["value"], a["probabilities"]


Adapter = GeminiDecisionAdapter
