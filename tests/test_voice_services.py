"""Unit tests for the STT and TTS HTTP services with external tools mocked."""

import asyncio
import base64
import io
import json
import sys
import types
import wave
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

# The development test environment intentionally does not install faster-whisper.
if "faster_whisper" not in sys.modules:
    fake_whisper = types.ModuleType("faster_whisper")
    fake_whisper.WhisperModel = object
    sys.modules["faster_whisper"] = fake_whisper

from stt import server as stt_server
from tts import server as tts_server


def _run(coro):
    return asyncio.run(coro)


async def _client(app):
    client = TestClient(TestServer(app))
    await client.start_server()
    return client


def test_stt_rejects_invalid_requests():
    async def run():
        client = await _client(stt_server.create_app())
        try:
            assert (await client.post("/transcribe", json=[])).status == 400
            assert (await client.post("/transcribe", json={"audio": "***"})).status == 400
            assert (await client.post("/transcribe", json={"audio": ""})).status == 400
            audio = base64.b64encode(b"audio").decode()
            resp = await client.post("/transcribe", json={"audio": audio, "max_duration": "nan"})
            assert resp.status == 400
        finally:
            await client.close()

    _run(run())


def test_stt_rejects_oversized_audio(monkeypatch):
    monkeypatch.setattr(stt_server, "MAX_AUDIO_BYTES", 4)

    async def run():
        client = await _client(stt_server.create_app())
        try:
            audio = base64.b64encode(b"12345").decode()
            resp = await client.post("/transcribe", json={"audio": audio})
            assert resp.status == 413
        finally:
            await client.close()

    _run(run())


def test_stt_rejects_long_audio_before_ffmpeg(monkeypatch):
    monkeypatch.setattr(stt_server, "_probe_duration", lambda raw: 121.0)

    def unexpected_ffmpeg(raw, max_duration_seconds):
        raise AssertionError("ffmpeg must not run for an already over-limit input")

    monkeypatch.setattr(stt_server, "_to_wav", unexpected_ffmpeg)

    async def run():
        client = await _client(stt_server.create_app())
        try:
            audio = base64.b64encode(b"audio").decode()
            resp = await client.post("/transcribe", json={"audio": audio, "max_duration": 120})
            assert resp.status == 200
            data = await resp.json()
            assert data["too_long"] is True
            assert data["duration"] == 121.0
        finally:
            await client.close()

    _run(run())


def test_stt_wav_duration_fallback_and_cleanup(monkeypatch, tmp_path):
    wav_path = tmp_path / "normalized.wav"
    wav_path.write_bytes(b"wav")
    monkeypatch.setattr(stt_server, "_probe_duration", lambda raw: None)
    monkeypatch.setattr(stt_server, "_to_wav", lambda raw, max_duration_seconds: str(wav_path))
    monkeypatch.setattr(stt_server, "_wav_duration", lambda path: 121.0)

    def unexpected_whisper(path):
        raise AssertionError("Whisper must not run for over-limit WAV audio")

    monkeypatch.setattr(stt_server, "_transcribe_wav", unexpected_whisper)

    async def run():
        client = await _client(stt_server.create_app())
        try:
            audio = base64.b64encode(b"audio").decode()
            resp = await client.post("/transcribe", json={"audio": audio, "max_duration": 120})
            assert resp.status == 200
            assert (await resp.json())["too_long"] is True
        finally:
            await client.close()

    _run(run())
    assert not wav_path.exists()


def test_stt_success_and_cleanup(monkeypatch, tmp_path):
    wav_path = tmp_path / "normalized.wav"
    wav_path.write_bytes(b"wav")
    monkeypatch.setattr(stt_server, "_probe_duration", lambda raw: 1.5)
    monkeypatch.setattr(stt_server, "_to_wav", lambda raw, max_duration_seconds: str(wav_path))
    monkeypatch.setattr(stt_server, "_wav_duration", lambda path: 1.5)
    monkeypatch.setattr(stt_server, "_transcribe_wav", lambda path: ("hello", 1.5, "en"))

    async def run():
        client = await _client(stt_server.create_app())
        try:
            audio = base64.b64encode(b"audio").decode()
            resp = await client.post("/transcribe", json={"audio": audio, "max_duration": 120})
            assert resp.status == 200
            assert await resp.json() == {"text": "hello", "language": "en", "duration": 1.5}
        finally:
            await client.close()

    _run(run())
    assert not wav_path.exists()


def test_stt_ffmpeg_failure_removes_partial_wav(monkeypatch):
    output_paths = []

    def failed_ffmpeg(cmd, capture_output, timeout):
        output_paths.append(cmd[-1])
        Path(cmd[-1]).write_bytes(b"partial")
        return types.SimpleNamespace(returncode=1, stderr=b"bad audio")

    monkeypatch.setattr(stt_server.subprocess, "run", failed_ffmpeg)
    with pytest.raises(ValueError, match="ffmpeg failed"):
        stt_server._to_wav(b"bad", 120)
    assert len(output_paths) == 1
    assert not Path(output_paths[0]).exists()


def test_stt_applies_server_default_duration_when_client_omits_it(monkeypatch):
    monkeypatch.setattr(stt_server, "DEFAULT_MAX_AUDIO_SECONDS", 120.0)
    monkeypatch.setattr(stt_server, "_probe_duration", lambda raw: 121.0)

    def unexpected_ffmpeg(raw, max_duration_seconds):
        raise AssertionError("over-limit audio should be rejected before ffmpeg")

    monkeypatch.setattr(stt_server, "_to_wav", unexpected_ffmpeg)

    async def run():
        client = await _client(stt_server.create_app())
        try:
            audio = base64.b64encode(b"audio").decode()
            resp = await client.post("/transcribe", json={"audio": audio})
            assert resp.status == 200
            data = await resp.json()
            assert data["too_long"] is True
            assert data["duration"] == 121.0
        finally:
            await client.close()

    _run(run())


def test_stt_limits_concurrent_transcriptions(monkeypatch, tmp_path):
    import threading

    started = threading.Event()
    release = threading.Event()
    wav_path = tmp_path / "audio.wav"
    wav_path.write_bytes(b"wav")

    def blocking_probe(raw):
        started.set()
        release.wait(2)
        return 1.0

    monkeypatch.setattr(stt_server, "_probe_duration", blocking_probe)
    monkeypatch.setattr(stt_server, "_to_wav", lambda raw, limit: str(wav_path))
    monkeypatch.setattr(stt_server, "_wav_duration", lambda path: 1.0)
    monkeypatch.setattr(stt_server, "_transcribe_wav", lambda path: ("ok", 1.0, "en"))
    monkeypatch.setattr(stt_server, "MAX_CONCURRENT_TRANSCRIPTIONS", 1)
    monkeypatch.setattr(stt_server, "TRANSCRIPTION_QUEUE_TIMEOUT_SECONDS", 0.01)

    async def run():
        client = await _client(stt_server.create_app())
        try:
            audio = base64.b64encode(b"audio").decode()
            first = asyncio.create_task(
                client.post("/transcribe", json={"audio": audio})
            )
            await asyncio.to_thread(started.wait, 1)
            second = await client.post("/transcribe", json={"audio": audio})
            assert second.status == 503
            release.set()
            first_response = await asyncio.wait_for(first, timeout=2)
            assert first_response.status == 200
        finally:
            release.set()
            await client.close()

    _run(run())


def test_stt_rejects_client_limit_above_server_hard_cap():
    async def run():
        client = await _client(stt_server.create_app())
        try:
            audio = base64.b64encode(b"audio").decode()
            resp = await client.post(
                "/transcribe", json={"audio": audio, "max_duration": 99999}
            )
            assert resp.status == 400
            assert "server limit" in (await resp.json())["error"]
        finally:
            await client.close()

    _run(run())


def test_stt_ffmpeg_command_bounds_decode(monkeypatch):
    commands = []

    def fake_ffmpeg(cmd, capture_output, timeout):
        commands.append(cmd)
        Path(cmd[-1]).write_bytes(b"small wav")
        return types.SimpleNamespace(returncode=0, stderr=b"")

    monkeypatch.setattr(stt_server.subprocess, "run", fake_ffmpeg)
    path = stt_server._to_wav(b"audio", 120)
    try:
        command = commands[0]
        assert command[command.index("-t") + 1] == "121.000"
        assert command[command.index("-fs") + 1] == str(stt_server.MAX_WAV_BYTES)
    finally:
        Path(path).unlink()


def test_tts_voice_selection_and_wav_header():
    assert tts_server._voice_for("en-US") == tts_server.VOICE
    assert tts_server._voice_for("unknown") == tts_server.VOICE
    pcm = b"\x01\x00\x02\x00"
    with wave.open(io.BytesIO(tts_server._wav_header(pcm)), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getframerate() == 22050
        assert wav.getsampwidth() == 2
        assert wav.readframes(2) == pcm


def test_tts_uses_custom_voice_sample_rate(monkeypatch, tmp_path):
    voice = tmp_path / "voice.onnx"
    voice.write_bytes(b"model")
    voice.with_suffix(".onnx.json").write_text(
        json.dumps({"audio": {"sample_rate": 16000}})
    )
    monkeypatch.setattr(tts_server, "VOICE", str(voice))
    monkeypatch.setattr(
        tts_server, "VOICE_BY_LANGUAGE", {"en": str(voice)}
    )

    async def fake_piper(text, selected_voice):
        assert selected_voice == str(voice)
        return b"\x01\x00\x02\x00"

    monkeypatch.setattr(tts_server, "_run_piper", fake_piper)

    async def run():
        client = await _client(tts_server.create_app())
        try:
            resp = await client.post(
                "/synthesize", json={"text": "hello", "language": "en"}
            )
            assert resp.status == 200
            wav_bytes = base64.b64decode((await resp.json())["audio"])
            with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
                assert wav.getframerate() == 16000
        finally:
            await client.close()

    _run(run())


def test_tts_synthesize_success(monkeypatch):
    async def fake_piper(text, voice):
        assert text == "hello"
        return b"\x01\x00\x02\x00"

    monkeypatch.setattr(tts_server, "_run_piper", fake_piper)

    async def run():
        client = await _client(tts_server.create_app())
        try:
            resp = await client.post("/synthesize", json={"text": "hello", "language": "en"})
            assert resp.status == 200
            data = await resp.json()
            wav = base64.b64decode(data["audio"])
            assert wav.startswith(b"RIFF")
            assert data["format"] == "wav"
        finally:
            await client.close()

    _run(run())


def test_tts_rejects_invalid_requests():
    async def run():
        client = await _client(tts_server.create_app())
        try:
            assert (await client.post("/synthesize", json=[])).status == 400
            assert (await client.post("/synthesize", json={"text": 123})).status == 400
            assert (await client.post("/synthesize", json={"text": "hello", "language": []})).status == 400
        finally:
            await client.close()

    _run(run())


class _FakePipe:
    def __init__(self, data=b"", delay=0):
        self._data = data
        self._delay = delay

    async def read(self, size=-1):
        if self._delay:
            delay, self._delay = self._delay, 0
            await asyncio.sleep(delay)
        await asyncio.sleep(0)
        if not self._data:
            return b""
        if size is None or size < 0:
            chunk, self._data = self._data, b""
        else:
            chunk, self._data = self._data[:size], self._data[size:]
        return chunk

    def write(self, data):
        pass

    async def drain(self):
        pass

    def close(self):
        pass


class _FakeProcess:
    def __init__(
        self, result=b"pcm", delay=0, exit_code=0, error=b"",
        block_until_killed=False,
    ):
        self.result = result
        self.delay = delay
        self.exit_code = exit_code
        self.error = error
        self.returncode = None
        self.killed = False
        self.block_until_killed = block_until_killed
        self.killed_event = asyncio.Event()
        self.stdin = _FakePipe()
        self.stdout = _FakePipe(result, delay=delay)
        self.stderr = _FakePipe(error)

    async def wait(self):
        if self.returncode is not None:
            return self.returncode
        if self.block_until_killed:
            await self.killed_event.wait()
            return self.returncode
        if self.delay:
            delay, self.delay = self.delay, 0
            await asyncio.sleep(delay)
        self.returncode = self.exit_code
        return self.returncode

    def kill(self):
        self.killed = True
        self.returncode = -9
        self.killed_event.set()


def test_tts_rejects_excessive_process_output(monkeypatch):
    proc = _FakeProcess(result=b"12345", block_until_killed=True)

    async def fake_exec(*args, **kwargs):
        return proc

    monkeypatch.setattr(tts_server.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(tts_server, "MAX_AUDIO_BYTES", 4)
    with pytest.raises(RuntimeError, match="exceeded"):
        _run(tts_server._run_piper("hello", "voice"))
    assert proc.killed is True


def test_tts_kills_process_on_timeout(monkeypatch):
    proc = _FakeProcess(delay=10)

    async def fake_exec(*args, **kwargs):
        return proc

    monkeypatch.setattr(tts_server.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(tts_server, "PIPER_TIMEOUT_SECONDS", 0.001)
    with pytest.raises(RuntimeError, match="timeout"):
        _run(tts_server._run_piper("hello", "voice"))
    assert proc.killed is True


def test_tts_health_reports_missing_runtime(monkeypatch, tmp_path):
    monkeypatch.setattr(tts_server, "PIPER_BIN", str(tmp_path / "missing-piper"))
    monkeypatch.setattr(tts_server, "VOICE", str(tmp_path / "missing-voice.onnx"))
    response = _run(tts_server.health(None))
    assert response.status == 503


def test_tts_limits_concurrent_synthesis(monkeypatch):
    monkeypatch.setattr(tts_server, "MAX_CONCURRENT_SYNTHESIS", 1)
    monkeypatch.setattr(tts_server, "SYNTHESIS_QUEUE_TIMEOUT_SECONDS", 0.01)

    async def run():
        entered = asyncio.Event()
        release = asyncio.Event()

        async def slow_piper(text, voice):
            entered.set()
            await release.wait()
            return b"\x01\x00"

        monkeypatch.setattr(tts_server, "_run_piper", slow_piper)
        client = await _client(tts_server.create_app())
        try:
            first = asyncio.create_task(
                client.post("/synthesize", json={"text": "first"})
            )
            await asyncio.wait_for(entered.wait(), timeout=1)
            second = await client.post("/synthesize", json={"text": "second"})
            assert second.status == 503
            release.set()
            first_response = await asyncio.wait_for(first, timeout=1)
            assert first_response.status == 200
        finally:
            release.set()
            await client.close()

    _run(run())


def test_tts_reports_process_failure(monkeypatch):
    proc = _FakeProcess(exit_code=1, error=b"piper boom")

    async def fake_exec(*args, **kwargs):
        return proc

    monkeypatch.setattr(tts_server.asyncio, "create_subprocess_exec", fake_exec)
    with pytest.raises(RuntimeError, match="piper boom"):
        _run(tts_server._run_piper("hello", "voice"))
