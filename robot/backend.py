"""The device contract and its standard-library loopback HTTP implementation."""
from __future__ import annotations

from abc import ABC, abstractmethod
import json
import os
from pathlib import Path
import re
import urllib.error
import urllib.request
from urllib.parse import urlsplit

MONITOR_HEADER = "X-COHERE-Role"          # "monitor": a read that must not count as agent activity


class RobotError(Exception):
    """``code``: the stable rejection code of the reply body (station/daemon guard: ``COLLISION_RISK``, ``FENCE``,
    ``GRIPPER_FLOOR`` ...), else None; ``detail``: its structured ``detail`` (a dict), else None."""

    def __init__(self, status, message, code=None, detail=None):
        super().__init__(f"{status}: {message}" if status else message)
        self.status = status
        self.message = message
        self.code = code
        self.detail = detail


def require_ack(reply, operation):
    """A successful request returns a JSON object. An explicit refusal always wins."""
    if not isinstance(reply, dict):
        raise RobotError(502, f"Invalid {operation} response")
    if reply.get("ok", True) is not True:
        raise RobotError(502, reply.get("error") or f"{operation} refused", reply.get("code"))


def run_refusal(robot):
    """Limit a worker to its assigned device, including calls made outside the tool queue."""
    if robot is not None and (not isinstance(robot, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", robot)):
        return "invalid robot identifier"
    run = os.environ.get("COHERE_ROBOT")
    return f"this run controls {run} only (got robot={robot!r}): leave robot out" if robot and run and robot != run \
        else None


def _settings(robot):
    if refusal := run_refusal(robot):
        raise RobotError(0, refusal, "INVALID_ARGS")
    inline = os.environ.get("COHERE_BACKEND_JSON")
    file = os.environ.get("COHERE_BACKENDS_FILE")
    if not inline and not file:
        return {}
    try:
        entries = json.loads(inline or Path(file).expanduser().read_text())
        entry = entries.get(robot, {})
        if not isinstance(entry, dict):
            raise ValueError
        return entry
    except (OSError, ValueError, AttributeError) as error:
        raise RobotError(0, "Invalid COHERE backend configuration", "CONFIG") from error


def geometry_input(robot, settings=None):
    """Read the geometry associated with this backend only."""
    data = (_settings(robot) if settings is None else settings).get("geometry")
    if not isinstance(data, dict):
        raise RobotError(0, f"No geometry configured for {robot!r}", "GEOMETRY_UNAVAILABLE")
    return {k: data[k] for k in ("arm_bases", "table", "cameras") if k in data}


def arm_type(robot, settings=None):
    """Offline geometry also works without a configured transport."""
    arm = (_settings(robot) if settings is None else settings).get("arm")
    if arm is not None and arm not in ("piper", "piper_x", "arx_x5"):
        raise RobotError(0, "Unsupported arm model", "CONFIG")
    return arm


def _local_url(url):
    try:
        parsed = urlsplit(url)
        if (parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "::1")
                and parsed.port and not parsed.username and parsed.password is None
                and parsed.path in ("", "/") and not parsed.query and not parsed.fragment):
            return url.rstrip("/")
    except (ValueError, TypeError, AttributeError):
        pass
    raise RobotError(0, "A loopback HTTP URL with explicit port is required", "CONFIG")


def _transport(robot, settings):
    url, token_file = settings.get("url"), settings.get("token_file")
    if not url or not isinstance(token_file, str) or not token_file.strip():
        raise RobotError(0, f"No backend configured for {robot!r}. Set COHERE_BACKENDS_FILE.", "CONFIG")
    return {"url": _local_url(url), "token_file": str(Path(token_file).expanduser().resolve())}


def endpoints(robot):
    """Resolve transport independently so an emergency stop remains available without geometry."""
    config = _transport(robot, _settings(robot))
    return {"bridge_url": config["url"], "token_file": config["token_file"]}


def backend_config(robot):
    """Provide a worker with one robot's transport, capabilities and geometry."""
    settings = _settings(robot)
    config = _transport(robot, settings)
    arm = arm_type(robot, settings)
    if arm is None:
        raise RobotError(0, f"Missing arm model for {robot!r}", "CONFIG")
    return {**config, "arm": arm, "audio": settings.get("audio") is True, "geometry": geometry_input(robot, settings)}


class RobotBackend(ABC):
    """Thread-safe device interface. Endpoint fields and units are defined in robot/README.md."""

    @abstractmethod
    def request(self, method: str, path: str, body: dict | None = None,
                timeout: float | None = None, raw: bool = False) -> dict | bytes:
        """Return JSON or binary data. Raise RobotError on refusal or transport failure."""

    def state(self, timeout=5.0):
        return self.request("GET", "/state", timeout=timeout)

    def session(self, owner, action, **fields):
        return self.request("POST", "/session", {"owner": owner, "action": action, **fields}, timeout=5.0)

    def heartbeat(self, owner):
        return self.request("POST", "/heartbeat", {"owner": owner}, timeout=4.0)

    def target(self, command):
        return self.request("POST", "/target", command, timeout=5.0)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


def read_token(token_file):
    path = Path(token_file)
    try:
        token = path.read_text().strip()
    except OSError as error:
        raise RobotError(0, f"station token file not readable: {path} ({error.strerror})") from None
    if not token:
        raise RobotError(0, f"station token file is empty: {path}")
    return token


def http_request(base, method, path, body=None, *, token, timeout=10.0, monitor=False, raw=False):
    """One loopback HTTP call with ``Authorization: Bearer <token>``.  -> parsed JSON (or bytes with ``raw``).

    HTTP errors raise RobotError(status, the body's ``error`` text, its ``code``, its ``detail``); transport failures
    RobotError(0, ...).
    """
    base = _local_url(base)
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
    headers = {"Authorization": "Bearer " + token}
    if data is not None:
        headers["Content-Type"] = "application/json"
    if monitor:
        headers[MONITOR_HEADER] = "monitor"
    request = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    try:
        with _OPENER.open(request, timeout=timeout) as response:
            payload, content_type = response.read(), response.headers.get("Content-Type", "")
    except urllib.error.HTTPError as error:
        text = error.read()
        code = detail = None
        try:
            reply = json.loads(text)
            message, code, detail = reply.get("error") or f"HTTP {error.code}", reply.get("code"), reply.get("detail")
        except (ValueError, AttributeError):
            message = text.decode("utf-8", "replace").strip() or f"HTTP {error.code}"
        raise RobotError(error.code, message, code if isinstance(code, str) else None,
                         detail if isinstance(detail, dict) else None) from None
    except urllib.error.URLError as error:
        raise RobotError(0, f"{base} unreachable: {error.reason}") from None
    except (TimeoutError, OSError) as error:
        raise RobotError(0, f"{base} timed out: {error}") from None
    if raw:
        return payload
    if "application/json" not in content_type:
        raise RobotError(502, f"{base}{path} did not return JSON")
    try:
        reply = json.loads(payload)
    except ValueError:
        raise RobotError(502, "Invalid JSON from the backend") from None
    if not isinstance(reply, dict):
        raise RobotError(502, "The backend must return a JSON object")
    return reply


class HTTPBackend(RobotBackend):
    """Reference adapter for an explicitly configured local controller."""

    def __init__(self, url, token_file, timeout=10.0):
        self.url = _local_url(url)
        self.token_file = Path(token_file)
        self.timeout = float(timeout)

    def request(self, method, path, body=None, timeout=None, raw=False):
        return http_request(self.url, method, path, body, token=read_token(self.token_file),
                            timeout=self.timeout if timeout is None else timeout, raw=raw)
