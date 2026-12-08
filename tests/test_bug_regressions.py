"""Regression tests for bugs found during the runtime audit."""

import asyncio

import httpx

import main
from dispatcher import MessageDispatcher


def _make_bot(**kwargs):
    values = {
        "phone_number": "+15551234567",
        "signal_api_url": "http://signal-api:8080",
        "ollama_url": "http://ollama:11434",
        "history_db_file": ":memory:",
        "config_file": "/tmp/osb-bug-regression-config.json",
    }
    values.update(kwargs)
    return main.OllamaSignalBot(**values)


def _voice_bot():
    return _make_bot(stt_url="http://stt:8090", tts_url="http://tts:8091")


def test_auto_detect_validates_configured_model():
    bot = _make_bot(ollama_model="missing")
    calls = []

    async def fake_get(path):
        calls.append(path)
        return {"models": [{"name": "available:latest"}]}

    bot.ollama_get = fake_get
    asyncio.run(bot.auto_detect_model())
    assert bot.ollama_model == "available:latest"
    assert calls == ["/api/tags"]


def test_auto_detect_accepts_latest_alias():
    bot = _make_bot(ollama_model="llama3.2")

    async def fake_get(path):
        return {"models": [{"name": "llama3.2:latest"}]}

    bot.ollama_get = fake_get
    asyncio.run(bot.auto_detect_model())
    assert bot.ollama_model == "llama3.2:latest"


def test_cmd_model_accepts_latest_alias():
    bot = _make_bot()
    bot.config_file = "/tmp/osb-alias-config.json"

    async def fake_get(path):
        return {"models": [{"name": "llama3.2:latest"}]}

    bot.ollama_get = fake_get
    result = asyncio.run(bot.cmd_model("+1", "llama3.2"))
    assert "llama3.2:latest" in result
    assert bot.ollama_model == "llama3.2:latest"


def test_auto_detect_malformed_response_keeps_configured_model():
    bot = _make_bot(ollama_model="configured")

    async def fake_get(path):
        return ["not", "an", "object"]

    bot.ollama_get = fake_get
    asyncio.run(bot.auto_detect_model())
    assert bot.ollama_model == "configured"


def test_auto_detect_malformed_response_without_model_does_not_crash():
    bot = _make_bot(ollama_model="")

    async def fake_get(path):
        return {"models": [None, "bad", {"name": None}]}

    bot.ollama_get = fake_get
    asyncio.run(bot.auto_detect_model())
    assert bot.ollama_model == ""


def test_cmd_list_handles_malformed_model_entries():
    bot = _make_bot()

    async def fake_get(path):
        return {"models": [None, {"name": "a", "size": "bad", "details": None}]}

    bot.ollama_get = fake_get
    result = asyncio.run(bot.cmd_list("+1"))
    assert "a" in result
    assert "0.0 GB" in result


def test_query_ollama_handles_malformed_chat_response():
    def handler(request):
        return httpx.Response(200, json=[])

    bot = _make_bot()
    bot.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    result = asyncio.run(bot.query_ollama("+1", "hi"))
    assert "Unexpected error" in result


def test_query_ollama_handles_malformed_token_counts():
    def handler(request):
        return httpx.Response(200, json={
            "message": {"content": "ok"},
            "prompt_eval_count": "bad",
            "eval_count": None,
        })

    bot = _make_bot()
    bot.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    assert asyncio.run(bot.query_ollama("+1", "hi")) == "ok"
    assert bot.total_prompt_tokens == 0
    assert bot.total_completion_tokens == 0


def test_query_ollama_rejects_non_finite_and_negative_token_counts():
    def handler(request):
        # Python's JSON parser accepts NaN/Infinity even though they are not
        # standard JSON; malformed internal services must not poison SQLite.
        return httpx.Response(
            200,
            content=(
                b'{"message":{"content":"ok"},"prompt_eval_count":NaN,'
                b'"eval_count":-5}'
            ),
        )

    bot = _make_bot()
    bot.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    assert asyncio.run(bot.query_ollama("+1", "hi")) == "ok"
    assert bot.total_prompt_tokens == 0
    assert bot.total_completion_tokens == 0


def test_clear_sender_history_invalidates_in_flight_ollama_result(tmp_path):
    async def run():
        entered = asyncio.Event()
        release = asyncio.Event()

        async def handler(request):
            entered.set()
            await release.wait()
            return httpx.Response(200, json={"message": {"content": "late"}})

        bot = _make_bot(
            history_db_file=str(tmp_path / "history.db"),
            config_file=str(tmp_path / "config.json"),
        )
        bot.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        query = asyncio.create_task(bot.query_ollama("+1", "question"))
        await entered.wait()
        assert bot.clear_sender_history("+1") == 1
        release.set()
        assert await query == "late"
        assert bot.conversations["+1"] == []
        assert bot.db.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 0
        await bot.client.aclose()

    asyncio.run(run())


def test_dispatcher_pause_rejects_submissions_until_resume():
    async def run():
        async def handler(envelope):
            return None

        dispatcher = MessageDispatcher(handler, workers=1, queue_size=2)
        await dispatcher.start()
        try:
            dispatcher.pause()
            assert await dispatcher.submit({"source": "+1"}) is False
            dispatcher.resume()
            assert await dispatcher.submit({"source": "+1"}) is True
            await asyncio.wait_for(dispatcher.drain(), timeout=1)
        finally:
            await dispatcher.stop()

    asyncio.run(run())


def test_voice_too_long_flag_is_handled_even_with_zero_duration():
    bot = _voice_bot()
    sent = []

    async def fake_download(attachment_id):
        return b"audio"

    async def fake_transcribe(audio):
        return {"text": "", "language": "en", "duration": 0, "too_long": True}

    async def fake_send(recipient, message):
        sent.append(message)

    async def fake_typing(recipient, stop=False):
        return None

    async def fail_query(*args, **kwargs):
        raise AssertionError("Ollama must not be called")

    bot.download_attachment = fake_download
    bot.transcribe_audio = fake_transcribe
    bot.send_message = fake_send
    bot.send_typing = fake_typing
    bot.query_ollama = fail_query

    envelope = {
        "source": "+1",
        "dataMessage": {"attachments": [{"contentType": "audio/ogg", "id": "a"}]},
    }
    asyncio.run(bot.handle_message(envelope))
    assert any("too long" in message for message in sent)


def test_bot_audio_limit_is_clamped_to_server_hard_limit(monkeypatch):
    monkeypatch.setattr(main, "MAX_AUDIO_SECONDS", 600)
    monkeypatch.setattr(main, "MAX_AUDIO_SECONDS_LIMIT", 300)
    bot = _make_bot()
    assert bot.max_audio_seconds == 300


def test_dependency_status_rejects_malformed_shapes():
    def handler(request):
        if request.url.path == "/v1/about":
            return httpx.Response(200, json=["bad"])
        if request.url.path == "/api/tags":
            return httpx.Response(200, json=["bad"])
        if request.url.path == "/v1/accounts":
            return httpx.Response(200, json=[123])
        return httpx.Response(200, json={"version": "1"})

    bot = _make_bot()
    bot.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    status = asyncio.run(bot.check_dependencies())
    assert status["signal_api"]["ok"] is False
    assert status["ollama"]["ok"] is False
    assert status["account"]["linked"] is False
