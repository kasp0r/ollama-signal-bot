"""Local speech-to-text service.

A tiny HTTP wrapper around faster-whisper. Accepts a base64-encoded audio
blob (Signal voice notes arrive as OGG/Opus, M4A/AAC, etc.), normalizes it to
16 kHz mono WAV with ffmpeg, and returns the transcript.

Endpoints:
    GET  /health      -> {"ok": true, "model": "...", "device": "..."}
    POST /transcribe  -> {"text": "...", "language": "...", "duration": 1.2}
"""

import base64
import logging
import os
import subprocess
import tempfile

from aiohttp import web
from faster_whisper import WhisperModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("stt")

MODEL_NAME = os.getenv("WHISPER_MODEL", "small")
COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "auto")  # auto | float16 | int8
# device: auto picks cuda if available, else cpu.
_model: WhisperModel | None = None


def _get_model() -> WhisperModel:
    global _model
    if _model is None:
        logger.info(f"Loading Whisper model '{MODEL_NAME}' (compute_type={COMPUTE_TYPE})...")
        _model = WhisperModel(MODEL_NAME, device="auto", compute_type=COMPUTE_TYPE)
        logger.info("Whisper model loaded.")
    return _model


def _to_wav(raw: bytes) -> str:
    """Decode arbitrary audio bytes to a 16 kHz mono WAV via ffmpeg."""
    with tempfile.NamedTemporaryFile(suffix=".input", delete=True) as fin:
        fin.write(raw)
        fin.flush()
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fout:
            out_path = fout.name
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", fin.name,
            "-ac", "1", "-ar", "16000",
            out_path,
        ]
        proc = subprocess.run(cmd, capture_output=True, timeout=60)
        if proc.returncode != 0:
            raise ValueError(f"ffmpeg failed: {proc.stderr.decode(errors='replace')}")
    return out_path


async def health(_request: web.Request) -> web.Response:
    return web.json_response({"ok": True, "model": MODEL_NAME})


async def transcribe(request: web.Request) -> web.Response:
    try:
        payload = await request.json()
        b64 = payload.get("audio")
        if not b64:
            return web.json_response({"error": "missing 'audio'"}, status=400)
        raw = base64.b64decode(b64)
    except Exception as exc:
        return web.json_response({"error": f"invalid request: {exc}"}, status=400)

    try:
        wav_path = _to_wav(raw)
        model = _get_model()
        segments, info = model.transcribe(wav_path, beam_size=5, vad_filter=True)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        logger.info(f"Transcribed {info.duration:.1f}s audio -> {len(text)} chars ({info.language})")
        return web.json_response({
            "text": text,
            "language": info.language,
            "duration": round(info.duration, 2),
        })
    except Exception as exc:
        logger.error(f"Transcription failed: {exc}")
        return web.json_response({"error": str(exc)}, status=500)
    finally:
        try:
            os.remove(wav_path)
        except (OSError, UnboundLocalError):
            pass


def main() -> None:
    app = web.Application()
    app.router.add_get("/health", health)
    app.router.add_post("/transcribe", transcribe)
    # Warm the model at startup so the first request isn't slow.
    _get_model()
    web.run_app(app, host="0.0.0.0", port=int(os.getenv("STT_PORT", "8090")))


if __name__ == "__main__":
    main()
