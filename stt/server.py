"""Local speech-to-text service.

Accepts base64-encoded audio, normalizes it to 16 kHz mono WAV with ffmpeg,
and transcribes it with faster-whisper. Audio duration and request sizes are
bounded to keep malformed or excessive requests from exhausting the service.

Endpoints:
    GET  /health      -> {"ok": true, "model": "..."}
    POST /transcribe  -> {"text": "...", "language": "...", "duration": 1.2}
                        Accepts optional "max_duration" (seconds). If omitted,
                        the server default is enforced; callers cannot disable
                        the server-side safety cap.
"""

import asyncio
import base64
import binascii
import logging
import math
import os
import subprocess
import sys
import tempfile
import threading
import wave

from aiohttp import web
from faster_whisper import WhisperModel

# Allow direct `python stt/server.py` execution as well as package imports.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from observability import configure_logging, message_id_var

configure_logging()
logger = logging.getLogger("stt")

MODEL_NAME = os.getenv("WHISPER_MODEL", "small")
COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "auto")
MAX_AUDIO_BYTES = int(os.getenv("MAX_AUDIO_BYTES", str(25 * 1024 * 1024)))
MAX_REQUEST_BYTES = max(1024 * 1024, (MAX_AUDIO_BYTES * 4 // 3) + 1024 * 1024)
DEFAULT_MAX_AUDIO_SECONDS = float(os.getenv("MAX_AUDIO_SECONDS", "120"))
HARD_MAX_AUDIO_SECONDS = float(os.getenv("MAX_AUDIO_SECONDS_LIMIT", "300"))
if not math.isfinite(DEFAULT_MAX_AUDIO_SECONDS) or DEFAULT_MAX_AUDIO_SECONDS <= 0:
    DEFAULT_MAX_AUDIO_SECONDS = 120.0
if not math.isfinite(HARD_MAX_AUDIO_SECONDS) or HARD_MAX_AUDIO_SECONDS <= 0:
    HARD_MAX_AUDIO_SECONDS = 300.0
DEFAULT_MAX_AUDIO_SECONDS = min(DEFAULT_MAX_AUDIO_SECONDS, HARD_MAX_AUDIO_SECONDS)
MAX_WAV_BYTES = int(os.getenv("MAX_WAV_BYTES", str(256 * 1024 * 1024)))
MAX_CONCURRENT_TRANSCRIPTIONS = max(
    1, int(os.getenv("MAX_CONCURRENT_TRANSCRIPTIONS", "2"))
)
TRANSCRIPTION_QUEUE_TIMEOUT_SECONDS = float(
    os.getenv("TRANSCRIPTION_QUEUE_TIMEOUT_SECONDS", "30")
)
_TRANSCRIPTION_SLOTS_KEY = web.AppKey(
    "transcription_slots", asyncio.Semaphore
)

_model: WhisperModel | None = None
# Whisper inference is CPU-bound; serialize model loading and inference while
# keeping the aiohttp event loop responsive.
_infer_lock = threading.Lock()


def _get_model() -> WhisperModel:
    global _model
    if _model is None:
        logger.info("Loading Whisper model '%s' (compute_type=%s)...", MODEL_NAME, COMPUTE_TYPE)
        _model = WhisperModel(MODEL_NAME, device="auto", compute_type=COMPUTE_TYPE)
        logger.info("Whisper model loaded.")
    return _model


def _remove_file(path: str | None) -> None:
    if not path:
        return
    try:
        os.remove(path)
    except OSError:
        pass


def _to_wav(
    raw: bytes,
    max_duration_seconds: float = DEFAULT_MAX_AUDIO_SECONDS,
) -> str:
    """Decode at most ``max_duration_seconds`` of audio to a bounded WAV.

    ffmpeg enforces duration and output-size limits during decoding, so a
    compressed input cannot expand into an arbitrarily large temporary file
    before the WAV duration check runs.
    """
    out_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".input", delete=True) as fin:
            fin.write(raw)
            fin.flush()
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fout:
                out_path = fout.name
            proc = subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-i", fin.name,
                    # Decode one extra second so rounding does not truncate a
                    # valid note at the exact limit.
                    "-t", f"{max_duration_seconds + 1.0:.3f}",
                    "-fs", str(MAX_WAV_BYTES),
                    "-ac", "1", "-ar", "16000", out_path,
                ],
                capture_output=True,
                timeout=60,
            )
            if proc.returncode != 0:
                raise ValueError(f"ffmpeg failed: {proc.stderr.decode(errors='replace')}")
        if os.path.getsize(out_path) >= MAX_WAV_BYTES:
            raise ValueError("decoded audio is too large")
        return out_path
    except Exception:
        _remove_file(out_path)
        raise


def _probe_duration(raw: bytes) -> float | None:
    """Return duration in seconds via ffprobe, or None when unavailable."""
    try:
        with tempfile.NamedTemporaryFile(suffix=".input", delete=True) as fin:
            fin.write(raw)
            fin.flush()
            proc = subprocess.run(
                [
                    "ffprobe", "-v", "error", "-show_entries", "format=duration",
                    "-of", "default=noprint_wrappers=1:nokey=1", fin.name,
                ],
                capture_output=True,
                timeout=30,
            )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    try:
        duration = float(proc.stdout.decode().strip())
    except ValueError:
        return None
    return duration if math.isfinite(duration) and duration >= 0 else None


def _wav_duration(wav_path: str) -> float | None:
    """Read normalized WAV duration as a fallback when ffprobe is inconclusive."""
    try:
        with wave.open(wav_path, "rb") as wav:
            rate = wav.getframerate()
            return wav.getnframes() / rate if rate else None
    except (OSError, EOFError, wave.Error):
        return None


def _transcribe_wav(wav_path: str) -> tuple[str, float, str]:
    """Run Whisper on a WAV file in the serialized inference worker."""
    with _infer_lock:
        model = _get_model()
        segments, info = model.transcribe(wav_path, beam_size=5, vad_filter=True)
        text = " ".join(seg.text.strip() for seg in segments).strip()
    return text, info.duration, info.language


def _too_long_response(duration: float, limit: float) -> web.Response:
    logger.info("Rejected %.1fs audio (max %.0fs)", duration, limit)
    return web.json_response({
        "text": "",
        "language": "",
        "duration": round(duration, 2),
        "too_long": True,
    })


async def health(_request: web.Request) -> web.Response:
    return web.json_response({"ok": True, "model": MODEL_NAME})


async def transcribe(request: web.Request) -> web.Response:
    try:
        payload = await request.json()
        if not isinstance(payload, dict):
            return web.json_response({"error": "expected a JSON object"}, status=400)
        b64 = payload.get("audio")
        if not isinstance(b64, str) or not b64:
            return web.json_response({"error": "missing 'audio'"}, status=400)
        raw = base64.b64decode(b64, validate=True)
        if not raw:
            return web.json_response({"error": "audio must not be empty"}, status=400)
        if len(raw) > MAX_AUDIO_BYTES:
            return web.json_response({"error": "audio is too large"}, status=413)
        max_duration = payload.get("max_duration")
        if max_duration is None:
            # Callers cannot disable the server's safety limit by omission.
            limit = min(DEFAULT_MAX_AUDIO_SECONDS, HARD_MAX_AUDIO_SECONDS)
        else:
            limit = float(max_duration)
            if not math.isfinite(limit) or limit <= 0:
                return web.json_response(
                    {"error": "max_duration must be a finite, positive number"}, status=400
                )
            if limit > HARD_MAX_AUDIO_SECONDS:
                return web.json_response(
                    {
                        "error": (
                            f"max_duration exceeds the server limit of "
                            f"{HARD_MAX_AUDIO_SECONDS:g}s"
                        )
                    },
                    status=400,
                )
    except (binascii.Error, UnicodeDecodeError, ValueError, TypeError) as exc:
        return web.json_response({"error": f"invalid request: {exc}"}, status=400)

    slots = request.app[_TRANSCRIPTION_SLOTS_KEY]
    try:
        await asyncio.wait_for(
            slots.acquire(), timeout=TRANSCRIPTION_QUEUE_TIMEOUT_SECONDS
        )
    except asyncio.TimeoutError:
        return web.json_response(
            {"error": "STT is busy; try again shortly"}, status=503
        )

    try:
        wav_path = None
        try:
            duration = await asyncio.to_thread(_probe_duration, raw)
            if duration is not None and duration > limit:
                return _too_long_response(duration, limit)

            wav_path = await asyncio.to_thread(_to_wav, raw, limit)
            # Some containers have no reliable format duration. Check the decoded
            # WAV before Whisper so this cannot bypass the processing cap.
            duration = await asyncio.to_thread(_wav_duration, wav_path)
            if duration is not None and duration > limit:
                return _too_long_response(duration, limit)

            text, duration, language = await asyncio.to_thread(_transcribe_wav, wav_path)
            logger.info(
                "Transcribed %.1fs audio -> %d chars (%s)",
                duration, len(text), language,
            )
            return web.json_response({
                "text": text,
                "language": language,
                "duration": round(duration, 2),
            })
        except Exception as exc:
            logger.error("Transcription failed: %s", exc)
            return web.json_response({"error": str(exc)}, status=500)
        finally:
            _remove_file(wav_path)
    finally:
        slots.release()


@web.middleware
async def _message_id_middleware(request, handler):
    token = message_id_var.set(request.headers.get("X-Message-ID", "-"))
    try:
        return await handler(request)
    finally:
        message_id_var.reset(token)


def create_app() -> web.Application:
    app = web.Application(
        client_max_size=MAX_REQUEST_BYTES,
        middlewares=[_message_id_middleware],
    )
    app[_TRANSCRIPTION_SLOTS_KEY] = asyncio.Semaphore(
        MAX_CONCURRENT_TRANSCRIPTIONS
    )
    app.router.add_get("/health", health)
    app.router.add_post("/transcribe", transcribe)
    return app


def main() -> None:
    _get_model()  # Warm the model so the first request is not slow.
    web.run_app(create_app(), host="0.0.0.0", port=int(os.getenv("STT_PORT", "8090")))


if __name__ == "__main__":
    main()
