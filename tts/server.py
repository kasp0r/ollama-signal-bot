"""Local text-to-speech service.

A small HTTP wrapper around Piper with bounded request sizes, concurrent
process count, synthesis time, and generated audio size. Audio is returned as
a base64-encoded WAV.
"""

import asyncio
import base64
import functools
import json
import logging
import os
import shutil
import struct
import sys

from aiohttp import web

# Allow direct `python tts/server.py` execution as well as package imports.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from observability import configure_logging, message_id_var

configure_logging()
logger = logging.getLogger("tts")

PIPER_BIN = os.getenv("PIPER_BIN", "/opt/piper/piper")
VOICE = os.getenv("PIPER_VOICE", "/opt/piper/voices/en_US-lessac-medium.onnx")
LENGTH_SCALE = os.getenv("PIPER_LENGTH_SCALE", "1.0")
PIPER_TIMEOUT_SECONDS = float(os.getenv("PIPER_TIMEOUT_SECONDS", "120"))
MAX_TEXT_CHARS = 4000
MAX_AUDIO_BYTES = int(os.getenv("MAX_TTS_AUDIO_BYTES", str(50 * 1024 * 1024)))
MAX_REQUEST_BYTES = 64 * 1024
MAX_CONCURRENT_SYNTHESIS = max(1, int(os.getenv("MAX_CONCURRENT_SYNTHESIS", "2")))
SYNTHESIS_QUEUE_TIMEOUT_SECONDS = float(os.getenv("SYNTHESIS_QUEUE_TIMEOUT_SECONDS", "30"))

VOICE_BY_LANGUAGE = {
    "en": VOICE,
    "en-us": VOICE,
    "en-gb": VOICE,
}

_SYNTHESIS_SLOTS_KEY = web.AppKey("synthesis_slots", asyncio.Semaphore)


class _PiperOutputLimitExceeded(RuntimeError):
    pass


def _voice_for(language: str) -> str:
    """Pick a voice by exact language, primary subtag, then default English."""
    lang = (language or "en").lower()
    return VOICE_BY_LANGUAGE.get(lang) or VOICE_BY_LANGUAGE.get(lang.split("-")[0]) or VOICE


@functools.lru_cache(maxsize=16)
def _voice_sample_rate(voice: str) -> int:
    """Read a Piper voice's native rate instead of assuming 22.05 kHz."""
    default = 22050  # Bundled en_US-lessac-medium voice.
    try:
        with open(voice + ".json", encoding="utf-8") as file:
            config = json.load(file)
    except FileNotFoundError:
        return default
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        logger.warning("Could not read Piper voice config for %s: %s", voice, exc)
        return default
    if not isinstance(config, dict):
        return default
    audio = config.get("audio")
    audio = audio if isinstance(audio, dict) else {}
    rate = audio.get("sample_rate", config.get("sample_rate", default))
    if isinstance(rate, bool) or not isinstance(rate, int) or not 8000 <= rate <= 48000:
        logger.warning("Invalid sample rate in Piper voice config for %s", voice)
        return default
    return rate


async def health(_request: web.Request) -> web.Response:
    if os.path.dirname(PIPER_BIN):
        piper_ready = os.path.isfile(PIPER_BIN) and os.access(PIPER_BIN, os.X_OK)
    else:
        piper_ready = shutil.which(PIPER_BIN) is not None
    ready = piper_ready and os.path.isfile(VOICE)
    return web.json_response(
        {"ok": ready, "voice": os.path.basename(VOICE)},
        status=200 if ready else 503,
    )


async def _read_stdout_bounded(stream) -> bytes:
    """Read PCM output, aborting as soon as the byte limit is exceeded."""
    data = bytearray()
    while True:
        chunk = await stream.read(64 * 1024)
        if not chunk:
            return bytes(data)
        if len(data) + len(chunk) > MAX_AUDIO_BYTES:
            raise _PiperOutputLimitExceeded(
                f"Piper output exceeded {MAX_AUDIO_BYTES} bytes"
            )
        data.extend(chunk)


async def _read_stderr_tail(stream, keep: int = 4000) -> bytes:
    """Drain stderr without retaining more than the final ``keep`` bytes."""
    tail = bytearray()
    while True:
        chunk = await stream.read(64 * 1024)
        if not chunk:
            return bytes(tail)
        tail.extend(chunk)
        if len(tail) > keep:
            del tail[:-keep]


async def _collect_process(proc, input_bytes: bytes) -> tuple[bytes, bytes, int]:
    """Run a Piper subprocess while draining its pipes with bounded memory."""
    if proc.stdin is not None:
        try:
            proc.stdin.write(input_bytes)
            await proc.stdin.drain()
            proc.stdin.close()
        except (BrokenPipeError, ConnectionResetError):
            # The process may have exited early; stderr still explains why.
            pass

    tasks = (
        asyncio.create_task(_read_stdout_bounded(proc.stdout)),
        asyncio.create_task(_read_stderr_tail(proc.stderr)),
        asyncio.create_task(proc.wait()),
    )
    try:
        return await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def _abort_piper(proc) -> None:
    if proc.returncode is None:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
    try:
        await asyncio.wait_for(proc.wait(), timeout=5.0)
    except Exception:
        pass


async def _run_piper(text: str, voice: str) -> bytes:
    """Run Piper with hard time and output bounds, cleaning up on failure."""
    proc = await asyncio.create_subprocess_exec(
        PIPER_BIN,
        "--model", voice,
        "--output-raw",
        "--length-scale", LENGTH_SCALE,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        raw, stderr, returncode = await asyncio.wait_for(
            _collect_process(proc, text.encode("utf-8")),
            timeout=PIPER_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        await _abort_piper(proc)
        raise RuntimeError(f"Piper exceeded {PIPER_TIMEOUT_SECONDS:g}s timeout")
    except _PiperOutputLimitExceeded as exc:
        await _abort_piper(proc)
        raise RuntimeError(str(exc))
    except asyncio.CancelledError:
        await _abort_piper(proc)
        raise
    except Exception:
        await _abort_piper(proc)
        raise

    if returncode != 0:
        detail = stderr.decode(errors="replace")[-4000:]
        raise RuntimeError(f"Piper failed: {detail}")
    if not raw:
        raise RuntimeError("Piper returned no audio")
    return raw


async def synthesize(request: web.Request) -> web.Response:
    try:
        payload = await request.json()
        if not isinstance(payload, dict):
            return web.json_response({"error": "expected a JSON object"}, status=400)
        text_value = payload.get("text")
        if not isinstance(text_value, str) or not text_value.strip():
            return web.json_response({"error": "missing 'text'"}, status=400)
        text = text_value.strip()[:MAX_TEXT_CHARS]
        language = payload.get("language", "en")
        if language is None or language == "":
            language = "en"
        if not isinstance(language, str):
            return web.json_response({"error": "language must be a string"}, status=400)
    except (UnicodeDecodeError, ValueError, TypeError) as exc:
        return web.json_response({"error": f"invalid request: {exc}"}, status=400)

    slots = request.app[_SYNTHESIS_SLOTS_KEY]
    try:
        await asyncio.wait_for(
            slots.acquire(), timeout=SYNTHESIS_QUEUE_TIMEOUT_SECONDS
        )
    except asyncio.TimeoutError:
        return web.json_response(
            {"error": "TTS is busy; try again shortly"}, status=503
        )

    try:
        voice = _voice_for(language)
        raw = await _run_piper(text, voice)
        # --output-raw yields 16-bit mono PCM; use the model's native rate.
        wav = _wav_header(raw, sample_rate=_voice_sample_rate(voice))
        logger.info("Synthesized %d chars -> %d bytes wav", len(text), len(wav))
        return web.json_response({"audio": base64.b64encode(wav).decode("ascii"), "format": "wav"})
    except Exception as exc:
        logger.error("Synthesis failed: %s", exc)
        return web.json_response({"error": str(exc)}, status=500)
    finally:
        slots.release()


def _wav_header(pcm: bytes, sample_rate: int = 22050) -> bytes:
    byte_rate = sample_rate * 2
    data_len = len(pcm)
    header = b"RIFF" + struct.pack("<I", 36 + data_len) + b"WAVEfmt "
    header += struct.pack("<IHHIIHH", 16, 1, 1, sample_rate, byte_rate, 2, 16)
    header += b"data" + struct.pack("<I", data_len)
    return header + pcm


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
    app[_SYNTHESIS_SLOTS_KEY] = asyncio.Semaphore(MAX_CONCURRENT_SYNTHESIS)
    app.router.add_get("/health", health)
    app.router.add_post("/synthesize", synthesize)
    return app


def main() -> None:
    web.run_app(create_app(), host="0.0.0.0", port=int(os.getenv("TTS_PORT", "8091")))


if __name__ == "__main__":
    main()
