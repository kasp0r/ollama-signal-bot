"""Regression tests for runtime security and reliability hardening."""

import asyncio

import httpx
import pytest

import main
from http_utils import ResponseTooLarge, get_json_limited, post_json_limited


def _make_bot(allowed_senders="*", allowed_admins="*", stt_url="", tts_url=""):
    return main.OllamaSignalBot(
        phone_number="+15551234567",
        signal_api_url="http://signal-api:8080",
        ollama_url="http://ollama:11434",
        allowed_senders=allowed_senders,
        allowed_admins=allowed_admins,
        config_file="/tmp/osb-security-test-config.json",
        history_db_file=":memory:",
        stt_url=stt_url,
        tts_url=tts_url,
    )


def _voice_bot():
    return _make_bot(stt_url="http://stt:8090", tts_url="http://tts:8091")


def test_bounded_json_helpers_accept_valid_and_reject_oversized():
    async def run():
        def handler(request):
            if request.url.path == "/small":
                return httpx.Response(200, json={"ok": True})
            return httpx.Response(200, json={"data": "x" * 100})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            assert await get_json_limited(
                client, "http://test/small", timeout=1, max_bytes=100
            ) == {"ok": True}
            with pytest.raises(ResponseTooLarge):
                await get_json_limited(
                    client, "http://test/large", timeout=1, max_bytes=10
                )
            with pytest.raises(ResponseTooLarge):
                await post_json_limited(
                    client, "http://test/large", {"x": 1}, timeout=1, max_bytes=10
                )
        finally:
            await client.aclose()

    asyncio.run(run())


def test_attachment_id_is_url_escaped():
    seen = {}

    def handler(request):
        seen["raw_path"] = request.url.raw_path
        return httpx.Response(200, content=b"audio")

    bot = _voice_bot()
    bot.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    assert asyncio.run(bot.download_attachment("folder/a?b")) == b"audio"
    assert seen["raw_path"].endswith(b"/v1/attachments/folder%2Fa%3Fb")


def test_malformed_attachment_entries_are_ignored():
    bot = _voice_bot()
    assert bot._find_audio_attachment({"attachments": None}) is None
    assert bot._find_audio_attachment({"attachments": {}}) is None
    assert bot._find_audio_attachment({"attachments": [None, "x", 3]}) is None


def test_stt_response_shape_is_validated():
    def handler(request):
        return httpx.Response(200, json={"text": [], "language": "en", "duration": 1})

    bot = _voice_bot()
    bot.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    assert asyncio.run(bot.transcribe_audio(b"audio")) is None


def test_stt_oversized_response_is_rejected():
    def handler(request):
        return httpx.Response(200, json={"text": "x" * 1000, "language": "en", "duration": 1})

    bot = _voice_bot()
    bot.max_stt_response_bytes = 64
    bot.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    assert asyncio.run(bot.transcribe_audio(b"audio")) is None


def test_tts_oversized_response_is_rejected_before_caching(tmp_path):
    bot = _voice_bot()
    bot.history_db_file = str(tmp_path / "history.db")
    bot.max_tts_response_bytes = 64

    def handler(request):
        return httpx.Response(200, json={"audio": "A" * 1000})

    bot.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    assert asyncio.run(bot.synthesize_audio("hello")) is None
    assert list((tmp_path / "tts-cache").glob("*.wav")) == []


def test_tts_non_wav_payload_is_rejected():
    def handler(request):
        return httpx.Response(200, json={"audio": "UklGRg=="})  # "RIFF" only

    bot = _voice_bot()
    bot.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    assert asyncio.run(bot.synthesize_audio("hello")) is None


def test_unauthorized_senders_get_at_most_one_denial_per_window():
    bot = _make_bot(allowed_senders="+111")
    sent = []

    async def fake_send(recipient, message):
        sent.append(message)

    bot.send_message = fake_send
    envelope = {"source": "+999", "dataMessage": {"message": "hello"}}
    for _ in range(12):
        asyncio.run(bot.handle_message(envelope))

    assert len(sent) == 1
    assert "Access denied" in sent[0]
    assert bot.last_message_sender is None
    assert bot.last_message_at is None


def test_internal_errors_are_not_exposed_to_users():
    bot = _make_bot()
    sent = []

    async def failing_query(sender, prompt, voice=False):
        raise RuntimeError("secret internal detail")

    async def fake_send(recipient, message):
        sent.append(message)

    async def fake_typing(recipient, stop=False):
        return

    bot.query_ollama = failing_query
    bot.send_message = fake_send
    bot.send_typing = fake_typing
    asyncio.run(bot.handle_message({
        "source": "+123", "dataMessage": {"message": "hello"}
    }))
    assert sent == ["⚠️ Sorry, I encountered an internal error. Please try again."]
    assert "secret" not in sent[0]


def test_ollama_error_does_not_leak_internal_url():
    bot = _make_bot()
    bot.client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(500))
    )
    response = asyncio.run(bot.query_ollama("+123", "hi"))
    assert "http://" not in response
    assert "500" not in response


class _ConcurrentTransport(httpx.AsyncBaseTransport):
    def __init__(self):
        self.active = 0
        self.max_active = 0

    async def handle_async_request(self, request):
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        await asyncio.sleep(0.02)
        self.active -= 1
        path = request.url.path
        if path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "a"}]})
        if path == "/api/version":
            return httpx.Response(200, json={"version": "1"})
        if path == "/v1/about":
            return httpx.Response(200, json={"version": "1"})
        if path == "/v1/accounts":
            return httpx.Response(200, json=["+15551234567"])
        return httpx.Response(200, json={"ok": True})


def test_dependency_checks_run_concurrently():
    bot = _voice_bot()
    transport = _ConcurrentTransport()
    bot.client = httpx.AsyncClient(transport=transport)
    status = asyncio.run(bot.check_dependencies())
    assert transport.max_active >= 3
    assert status["signal_api"]["ok"] is True
    assert status["ollama"]["ok"] is True
    assert status["stt"]["ok"] is True
    assert status["tts"]["ok"] is True


def test_receive_reports_poll_success_and_failure():
    async def run():
        bot = _make_bot()
        bot.client = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json=[]))
        )
        messages, ok = await bot._receive_messages_result()
        assert messages == [] and ok is True

        bot.client = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda request: httpx.Response(500))
        )
        messages, ok = await bot._receive_messages_result()
        assert messages == [] and ok is False

    asyncio.run(run())


def test_signal_receive_response_is_bounded(monkeypatch):
    import signal_transport

    monkeypatch.setattr(signal_transport, "MAX_DEPENDENCY_RESPONSE_BYTES", 32)
    bot = _make_bot()
    bot.client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=[{"data": "x" * 100}])
        )
    )
    messages, ok = asyncio.run(bot._receive_messages_result())
    assert messages == []
    assert ok is False


def test_ollama_json_response_is_bounded(monkeypatch):
    import ollama_client

    monkeypatch.setattr(ollama_client, "MAX_DEPENDENCY_RESPONSE_BYTES", 32)
    bot = _make_bot()
    bot.client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"data": "x" * 100})
        )
    )
    assert asyncio.run(bot.ollama_get("/api/tags")) is None
    assert asyncio.run(bot.query_ollama("+1", "hello")).startswith("⚠️")


def test_polling_backoff_is_bounded():
    assert main._polling_delay(0) == 1.0
    assert main._polling_delay(1) == 1.0
    assert main._polling_delay(2) == 2.0
    assert main._polling_delay(3) == 4.0
    assert main._polling_delay(10) == 30.0
