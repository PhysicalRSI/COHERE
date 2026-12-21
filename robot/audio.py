"""Optional on-demand mono audio. Acquisition and clip lifetime belong to the backend."""
import io
import wave

from .backend import _settings, RobotError
from .motion import RequestError

RATE = 48000
MIN_SECONDS, MAX_SECONDS = 0.25, 30
START_TIMEOUT = 10


def supported(robot):
    try:
        return _settings(robot).get("audio") is True
    except RobotError:
        return False


def listen(robot, backend, body):
    if not supported(robot):
        raise RequestError(503, "No configured microphone", "AUDIO_UNAVAILABLE")
    if "clip_id" in body:
        if len(body) != 1 or not isinstance(body["clip_id"], str):
            raise RequestError(400, "Read with clip_id alone", "INVALID_ARGS")
    else:
        seconds = body.get("duration_s", 3)
        if (body.keys() - {"duration_s", "background"} or type(body.get("background", False)) is not bool
                or type(seconds) not in (int, float) or not MIN_SECONDS <= seconds <= MAX_SECONDS):
            raise RequestError(400, "Invalid recording request", "INVALID_ARGS")
    try:
        return backend.request("POST", "/audio", body, timeout=MAX_SECONDS + START_TIMEOUT)
    except RobotError as error:
        raise RequestError(error.status or 503, error.message, error.code or "AUDIO_UNAVAILABLE") from None


def wav_bytes(pcm):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as writer:
        writer.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        writer.writeframes(pcm)
    return buf.getvalue()
