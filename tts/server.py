"""Local text-to-speech service.

A tiny HTTP wrapper around the piper TTS binary. Accepts text, synthesizes a
WAV, and returns it base64-encoded so the bot can attach it to a Signal reply.

Endpoints:
    GET  /health     -> {"ok": true, "voice": "..."}
    POST /synthesize -> {"audio": "<base64 wav>", "format": "wav", "duration": 1.2}
"""

import asyncio
import base64
import logging
import os

from aiohttp import web

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("tts")

PIPER_BIN = os.getenv("PIPER_BIN", "/opt/piper/piper")
VOICE = os.getenv("PIPER_VOICE", "/opt/piper/voices/en_US-lessac-medium.onnx")
LENGTH_SCALE = os.getenv("PIPER_LENGTH_SCALE", "1.0")  # >1 = slower, <1 = faster

# Map a language code (from Whisper's detection) to a Piper voice model file.
# Only voices actually downloaded in the image will work; unknown languages
# fall back to the default English voice. Extend this dict and add the matching
# voice models in the Dockerfile to support more languages.
VOICE_BY_LANGUAGE = {
    "en": VOICE,
    "en-us": VOICE,
    "en-gb": VOICE,
}


def _voice_for(language: str) -> str:
    """Pick the Piper voice model for a detected language code."""
    lang = (language or "en").lower()
    # Try exact match, then primary subtag (e.g. 'en' from 'en-US').
    return (
        VOICE_BY_LANGUAGE.get(lang)
        or VOICE_BY_LANGUAGE.get(lang.split("-")[0])
        or VOICE
    )


async def health(_request: web.Request) -> web.Response:
    return web.json_response({"ok": True, "voice": os.path.basename(VOICE)})


async def synthesize(request: web.Request) -> web.Response:
    try:
        payload = await request.json()
        text = (payload.get("text") or "").strip()
        if not text:
            return web.json_response({"error": "missing 'text'"}, status=400)
        # Cap length to bound synthesis time; callers should split long replies.
        text = text[:4000]
        language = payload.get("language") or "en"
    except Exception as exc:
        return web.json_response({"error": f"invalid request: {exc}"}, status=400)

    voice = _voice_for(language)
    try:
        proc = await asyncio.create_subprocess_exec(
            PIPER_BIN,
            "--model", voice,
            "--output-raw",
            "--length-scale", LENGTH_SCALE,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        raw, stderr = await proc.communicate(input=text.encode("utf-8"))
        if proc.returncode != 0:
            raise RuntimeError(stderr.decode(errors="replace"))

        # --output-raw yields 16-bit 22.05kHz mono PCM; wrap in a WAV header.
        wav = _wav_header(raw, sample_rate=22050)
        logger.info(f"Synthesized {len(text)} chars -> {len(wav)} bytes wav")
        return web.json_response({
            "audio": base64.b64encode(wav).decode("ascii"),
            "format": "wav",
        })
    except Exception as exc:
        logger.error(f"Synthesis failed: {exc}")
        return web.json_response({"error": str(exc)}, status=500)


def _wav_header(pcm: bytes, sample_rate: int = 22050) -> bytes:
    import struct
    byte_rate = sample_rate * 2
    data_len = len(pcm)
    header = b"RIFF" + struct.pack("<I", 36 + data_len) + b"WAVEfmt "
    header += struct.pack("<IHHIIHH", 16, 1, 1, sample_rate, byte_rate, 2, 16)
    header += b"data" + struct.pack("<I", data_len)
    return header + pcm


def main() -> None:
    app = web.Application()
    app.router.add_get("/health", health)
    app.router.add_post("/synthesize", synthesize)
    web.run_app(app, host="0.0.0.0", port=int(os.getenv("TTS_PORT", "8091")))


if __name__ == "__main__":
    main()
