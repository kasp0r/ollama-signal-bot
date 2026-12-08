"""End-to-end pipeline tests with real ffmpeg and service HTTP stacks.

The STT/TTS HTTP services, ffmpeg conversion, subprocess synthesis, Signal
attachment transport, and bot routing all run for real. Only model inference
(Whisper/Piper) and the external Signal/Ollama servers are stubbed.
"""

import asyncio
import base64
import io
import math
import shutil
import struct
import sys
import types
import wave

import httpx
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

if "faster_whisper" not in sys.modules:
    fake_whisper = types.ModuleType("faster_whisper")
    fake_whisper.WhisperModel = object
    sys.modules["faster_whisper"] = fake_whisper

import main
import webui
from stt import server as stt_server
from tts import server as tts_server

def _requires_ffmpeg():
    return pytest.mark.skipif(
        shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
        reason="ffmpeg/ffprobe are required for the audio pipeline test",
    )


def _wav_bytes(seconds: float = 1.0, rate: int = 16000) -> bytes:
    """Generate a real mono 16-bit PCM WAV containing a sine wave."""
    frames = bytearray()
    for i in range(int(seconds * rate)):
        sample = int(12000 * math.sin(2 * math.pi * 440 * i / rate))
        frames.extend(struct.pack("<h", sample))
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(bytes(frames))
    return buffer.getvalue()


class _SignalState:
    def __init__(self, attachment: bytes):
        self.attachment = attachment
        self.sent = []
        self.linked = False
        self.qr = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
            "+A8AAQUBAScY42YAAAAASUVORK5CYII="
        )

    async def attachment_handler(self, _request):
        return web.Response(body=self.attachment, content_type="audio/wav")

    async def send_handler(self, request):
        self.sent.append(await request.json())
        return web.json_response({})

    async def typing_handler(self, _request):
        return web.json_response({})

    async def about_handler(self, _request):
        return web.json_response({"version": "0.101"})

    async def accounts_handler(self, _request):
        return web.json_response(["+15551234567"] if self.linked else [])

    async def qr_handler(self, _request):
        return web.Response(body=self.qr, content_type="image/png")


class _OllamaState:
    def __init__(self):
        self.chat_payloads = []

    async def chat_handler(self, request):
        self.chat_payloads.append(await request.json())
        return web.json_response({
            "message": {"content": "Hello from the integration test."},
            "prompt_eval_count": 3,
            "eval_count": 4,
        })


async def _start(app: web.Application) -> TestServer:
    server = TestServer(app)
    await server.start_server()
    return server


def _url(server: TestServer) -> str:
    return str(server.make_url("")).rstrip("/")


@_requires_ffmpeg()
def test_voice_note_end_to_end_pipeline(tmp_path, monkeypatch):
    """Real ffmpeg + STT/TTS services; stubbed model inference and providers."""
    input_wav = _wav_bytes()

    # Real ffmpeg conversion, stub only Whisper inference.
    def fake_whisper(wav_path):
        with wave.open(wav_path, "rb") as wav:
            assert wav.getframerate() == 16000
            assert wav.getnchannels() == 1
        return "hello from voice", 1.0, "en"

    monkeypatch.setattr(stt_server, "_transcribe_wav", fake_whisper)

    # Real TTS subprocess path, with a deterministic fake Piper executable.
    fake_piper = tmp_path / "fake-piper.py"
    fake_piper.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "sys.stdin.read()\n"
        "sys.stdout.buffer.write(b'\\x01\\x00' * 2205)\n"
    )
    fake_piper.chmod(0o755)
    voice_model = tmp_path / "voice.onnx"
    voice_model.write_bytes(b"fake voice")
    monkeypatch.setattr(tts_server, "PIPER_BIN", str(fake_piper))
    monkeypatch.setattr(tts_server, "VOICE", str(voice_model))

    signal_state = _SignalState(input_wav)
    ollama_state = _OllamaState()

    async def run():
        stt_app = stt_server.create_app()
        tts_app = tts_server.create_app()

        signal_app = web.Application()
        signal_app.router.add_get("/v1/attachments/a1", signal_state.attachment_handler)
        signal_app.router.add_post("/v2/send", signal_state.send_handler)
        signal_app.router.add_route("*", "/v1/typing-indicator/{tail:.*}", signal_state.typing_handler)
        signal_app.router.add_get("/v1/about", signal_state.about_handler)
        signal_app.router.add_get("/v1/accounts", signal_state.accounts_handler)
        signal_app.router.add_get("/v1/qrcodelink", signal_state.qr_handler)

        ollama_app = web.Application()
        ollama_app.router.add_post("/api/chat", ollama_state.chat_handler)

        servers = [
            await _start(stt_app),
            await _start(tts_app),
            await _start(signal_app),
            await _start(ollama_app),
        ]
        stt_srv, tts_srv, signal_srv, ollama_srv = servers
        bot = main.OllamaSignalBot(
            phone_number="+15551234567",
            signal_api_url=_url(signal_srv),
            ollama_url=_url(ollama_srv),
            stt_url=_url(stt_srv),
            tts_url=_url(tts_srv),
            history_db_file=str(tmp_path / "history.db"),
            config_file=str(tmp_path / "config.json"),
        )
        bot.client = httpx.AsyncClient(timeout=30.0)
        try:
            await bot.handle_message({
                "source": "+15550001111",
                "dataMessage": {
                    "attachments": [{"contentType": "audio/wav", "id": "a1"}]
                },
            })
        finally:
            await bot.client.aclose()
            for server in servers:
                await server.close()

    asyncio.run(run())

    assert ollama_state.chat_payloads
    assert ollama_state.chat_payloads[0]["messages"][-1]["content"] == "hello from voice"
    assert len(signal_state.sent) == 1
    sent = signal_state.sent[0]
    assert sent["message"] == "Hello from the integration test."
    assert sent["recipients"] == ["+15550001111"]
    assert len(sent["base64_attachments"]) == 1

    attachment = sent["base64_attachments"][0]
    assert attachment.startswith("data:audio/wav;base64,")
    wav_bytes = base64.b64decode(attachment.split(",", 1)[1])
    with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getnframes() > 0


def test_qr_linking_and_account_detection(tmp_path):
    signal_state = _SignalState(_wav_bytes())

    async def run():
        signal_app = web.Application()
        signal_app.router.add_get("/v1/about", signal_state.about_handler)
        signal_app.router.add_get("/v1/accounts", signal_state.accounts_handler)
        signal_app.router.add_get("/v1/qrcodelink", signal_state.qr_handler)
        signal_srv = await _start(signal_app)

        bot = main.OllamaSignalBot(
            phone_number="",
            signal_api_url=_url(signal_srv),
            history_db_file=":memory:",
            config_file=str(tmp_path / "config.json"),
        )
        bot.client = httpx.AsyncClient(timeout=30.0)
        try:
            # The QR endpoint is authenticated, but the Web UI page is public.
            client = TestClient(TestServer(webui.create_app(bot, token="secret")))
            await client.start_server()
            try:
                response = await client.get(
                    "/api/link/qr", headers={"Authorization": "Bearer secret"}
                )
                assert response.status == 200
                assert response.headers["Content-Type"] == "image/png"
                assert await response.read() == signal_state.qr
            finally:
                await client.close()

            assert (await bot.check_dependencies())["account"]["linked"] is False
            signal_state.linked = True
            status = await bot.check_dependencies()
            assert status["account"]["linked"] is True
            assert status["account"]["phone_number"] == "+15551234567"
        finally:
            await bot.client.aclose()
            await signal_srv.close()

    asyncio.run(run())
