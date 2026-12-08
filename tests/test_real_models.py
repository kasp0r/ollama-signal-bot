"""Optional real-model integration test for local STT/TTS services.

Run with:
    RUN_REAL_MODEL_TESTS=1 STT_URL=http://127.0.0.1:8090 \
    TTS_URL=http://127.0.0.1:8091 pytest -q tests/test_real_models.py

This test is skipped by default because it downloads models and needs the
voice profile running. It sends real synthesized speech through Whisper and
checks that the services produce playable audio and a non-empty transcript.
"""

import base64
import io
import os
import wave

import httpx
import pytest

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_REAL_MODEL_TESTS") != "1"
    or not os.getenv("STT_URL")
    or not os.getenv("TTS_URL"),
    reason="set RUN_REAL_MODEL_TESTS=1, STT_URL, and TTS_URL to run",
)


def test_real_piper_to_whisper_round_trip():
    tts_url = os.environ["TTS_URL"].rstrip("/")
    stt_url = os.environ["STT_URL"].rstrip("/")

    response = httpx.post(
        f"{tts_url}/synthesize",
        json={"text": "Hello world, this is a real speech test.", "language": "en"},
        timeout=180.0,
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    audio = base64.b64decode(payload["audio"])
    with wave.open(io.BytesIO(audio), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getnframes() > 0

    response = httpx.post(
        f"{stt_url}/transcribe",
        json={
            "audio": base64.b64encode(audio).decode("ascii"),
            "max_duration": 30,
        },
        timeout=180.0,
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["duration"] > 0
    assert isinstance(result["text"], str)
    assert result["text"].strip(), result
