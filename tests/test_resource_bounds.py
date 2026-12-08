"""Tests for bounded resource usage and cleanup."""

import asyncio
import io
import time
import wave

import httpx

import main
import voice as voice_module
from dispatcher import MessageDispatcher
from metrics import metrics


def _voice_bot():
    return main.OllamaSignalBot(
        phone_number="+15551234567",
        history_db_file=":memory:",
        config_file="/tmp/osb-resource-config.json",
        stt_url="http://stt:8090",
        tts_url="http://tts:8091",
    )


def _wav_bytes(pcm=b"\x01\x00\x02\x00"):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(22050)
        wav.writeframes(pcm)
    return buffer.getvalue()


def test_sender_locks_are_reclaimed_after_processing():
    async def run():
        async def handler(envelope):
            await asyncio.sleep(0)

        dispatcher = MessageDispatcher(handler, workers=3, queue_size=32)
        await dispatcher.start()
        try:
            for i in range(20):
                assert await dispatcher.submit({"source": f"+{i}"})
            await asyncio.wait_for(dispatcher.drain(), timeout=2)
            assert dispatcher._sender_locks == {}
            snapshot = metrics.snapshot()
            assert snapshot["gauges"]["active_workers"] == 0
            assert snapshot["gauges"]["queue_depth"] == 0
        finally:
            await dispatcher.stop()

    asyncio.run(run())


def test_rate_limiter_prunes_stale_senders():
    bot = main.OllamaSignalBot(
        history_db_file=":memory:", config_file="/tmp/osb-resource-config.json"
    )
    stale = time.monotonic() - 120
    for i in range(1200):
        bot._message_times[f"stale-{i}"] = [stale]
    bot._rate_limit_ops = 99

    bot.is_rate_limited("+current")
    assert len(bot._message_times) < 1200
    assert "+current" in bot._message_times
    assert not any(key.startswith("stale-") for key in bot._message_times)


def test_tts_cache_index_avoids_repeated_directory_scans(tmp_path, monkeypatch):
    import base64 as b64

    bot = _voice_bot()
    bot.history_db_file = str(tmp_path / "history.db")
    real_scandir = voice_module.os.scandir
    scans = {"n": 0}

    def counting_scandir(path):
        scans["n"] += 1
        return real_scandir(path)

    monkeypatch.setattr(voice_module.os, "scandir", counting_scandir)

    def handler(request):
        return httpx.Response(200, json={
            "audio": b64.b64encode(_wav_bytes(b"xy")).decode()
        })

    bot.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    asyncio.run(bot.synthesize_audio("one"))
    assert scans["n"] == 1
    asyncio.run(bot.synthesize_audio("two"))
    assert scans["n"] == 1
