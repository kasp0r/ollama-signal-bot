"""Tests for metrics, health endpoints, and structured logging."""

import asyncio
import json
import logging

from aiohttp.test_utils import TestClient, TestServer

import main
import webui
from metrics import Metrics
from observability import _JsonFormatter, message_id_var


def _bot(**kwargs):
    values = {
        "phone_number": "+15551234567",
        "history_db_file": ":memory:",
        "config_file": "/tmp/osb-observability-config.json",
    }
    values.update(kwargs)
    return main.OllamaSignalBot(**values)


def test_metrics_snapshot_counters_gauges_and_histograms():
    metrics = Metrics()
    metrics.inc("requests", 2)
    metrics.gauge("queue_depth", 3)
    for value in (10, 20, 30, 40):
        metrics.observe("latency_ms", value)

    snapshot = metrics.snapshot()
    assert snapshot["counters"]["requests"] == 2
    assert snapshot["gauges"]["queue_depth"] == 3
    hist = snapshot["histograms"]["latency_ms"]
    assert hist["count"] == 4
    assert hist["min"] == 10
    assert hist["max"] == 40
    assert hist["avg"] == 25
    assert hist["p95"] == 38.5
    json.dumps(snapshot)


def test_json_formatter_includes_message_id():
    token = message_id_var.set("msg-123")
    try:
        record = logging.LogRecord(
            "test", logging.INFO, __file__, 1, "hello %s", ("world",), None
        )
        record.message_id = message_id_var.get()
        payload = json.loads(_JsonFormatter().format(record))
    finally:
        message_id_var.reset(token)
    assert payload["message"] == "hello world"
    assert payload["message_id"] == "msg-123"
    assert payload["level"] == "INFO"


def test_health_and_metrics_endpoints():
    bot = _bot()

    async def run():
        client = TestClient(TestServer(webui.create_app(bot, token="secret")))
        await client.start_server()
        try:
            health = await client.get("/healthz")
            assert health.status == 200
            assert (await health.json())["ok"] is True

            ready = await client.get("/readyz")
            assert ready.status in (200, 503)
            assert "ready" in await ready.json()

            assert (await client.get("/api/metrics")).status == 401
            response = await client.get(
                "/api/metrics", headers={"Authorization": "Bearer secret"}
            )
            assert response.status == 200
            data = await response.json()
            assert "counters" in data and "histograms" in data
            assert "model_error" in data
        finally:
            await client.close()

    asyncio.run(run())


def test_webui_stats_pagination_and_validation():
    bot = _bot()
    for i in range(5):
        bot.conversations[f"+{i}"] = [{"role": "user", "content": "x"}]

    async def run():
        client = TestClient(TestServer(webui.create_app(bot)))
        await client.start_server()
        try:
            response = await client.get("/api/stats?limit=2&offset=1")
            assert response.status == 200
            data = await response.json()
            assert data["per_user_total"] == 5
            assert data["total_messages"] == 5
            assert list(data["per_user"]) == ["+1", "+2"]

            assert (await client.get("/api/stats?limit=0")).status == 400
            assert (await client.get("/api/stats?offset=-1")).status == 400
        finally:
            await client.close()

    asyncio.run(run())


def test_message_metrics_are_recorded():
    bot = _bot()
    bot.metrics.reset()

    async def fake_query(sender, prompt, voice=False):
        return "ok"

    async def fake_send(recipient, message):
        return None

    async def fake_typing(recipient, stop=False):
        return None

    bot.query_ollama = fake_query
    bot.send_message = fake_send
    bot.send_typing = fake_typing
    asyncio.run(bot.handle_message({
        "source": "+1", "dataMessage": {"message": "hello"}
    }))
    snapshot = bot.metrics.snapshot()
    assert snapshot["counters"]["messages_received_total"] == 1
    assert snapshot["counters"]["messages_text_total"] == 1
    assert snapshot["histograms"]["message_processing_ms"]["count"] == 1
