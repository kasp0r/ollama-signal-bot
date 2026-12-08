"""Tests for model failure detection, fallback, and retry."""

import asyncio
import json

import httpx

import main


def _bot(**kwargs):
    values = {
        "phone_number": "+15551234567",
        "history_db_file": ":memory:",
        "config_file": "/tmp/osb-model-recovery-config.json",
    }
    values.update(kwargs)
    return main.OllamaSignalBot(**values)


def test_auto_detect_records_error_and_fallback():
    bot = _bot(ollama_model="missing")
    bot.metrics.reset()

    async def fake_get(path):
        return {"models": [{"name": "available:latest"}]}

    bot.ollama_get = fake_get
    asyncio.run(bot.auto_detect_model())
    assert bot.ollama_model == "available:latest"
    assert bot.model_error is None
    assert bot.model_needs_revalidation is False
    assert bot.metrics.snapshot()["counters"]["model_fallbacks_total"] == 1


def test_auto_detect_unavailable_marks_recovery_state():
    bot = _bot(ollama_model="configured")

    async def fake_get(path):
        return None

    bot.ollama_get = fake_get
    asyncio.run(bot.auto_detect_model())
    assert bot.ollama_model == "configured"
    assert bot.model_needs_revalidation is True
    assert "unavailable" in bot.model_error


def test_auto_detect_malformed_model_list_keeps_configured_model():
    bot = _bot(ollama_model="configured")

    async def fake_get(path):
        return {"models": None}

    bot.ollama_get = fake_get
    asyncio.run(bot.auto_detect_model())
    assert bot.ollama_model == "configured"
    assert bot.model_needs_revalidation is True


def test_query_retries_once_after_model_not_found():
    calls = {"chat": 0, "tags": 0}

    def handler(request):
        if request.url.path == "/api/tags":
            calls["tags"] += 1
            return httpx.Response(200, json={"models": [{"name": "new:latest"}]})
        if request.url.path == "/api/chat":
            calls["chat"] += 1
            payload = json.loads(request.content)
            if calls["chat"] == 1:
                assert payload["model"] == "old:latest"
                return httpx.Response(400, json={"error": "model 'old:latest' not found"})
            assert payload["model"] == "new:latest"
            return httpx.Response(200, json={"message": {"content": "recovered"}})
        return httpx.Response(404)

    bot = _bot(ollama_model="old:latest")
    bot.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    result = asyncio.run(bot.query_ollama("+1", "hello"))

    assert result == "recovered"
    assert calls["chat"] == 2
    assert calls["tags"] == 1
    assert bot.ollama_model == "new:latest"
    assert bot.model_error is None


def test_query_http_error_sets_recovery_state():
    def handler(request):
        return httpx.Response(500, json={"error": "boom"})

    bot = _bot()
    bot.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    result = asyncio.run(bot.query_ollama("+1", "hello"))

    assert "Error communicating" in result
    assert bot.model_needs_revalidation is True
    assert bot.model_error == "Ollama request failed (HTTP 500)"


def test_revalidate_model_if_needed_recovers():
    bot = _bot(ollama_model="")
    bot.model_needs_revalidation = True

    async def fake_get(path):
        return {"models": [{"name": "recovered:latest"}]}

    bot.ollama_get = fake_get
    asyncio.run(bot._revalidate_model_if_needed())
    assert bot.ollama_model == "recovered:latest"
    assert bot.model_needs_revalidation is False
    assert bot.get_status()["model_error"] is None
