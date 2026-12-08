"""Tests for persistent preferences, usage counters, and paginated stats."""

import asyncio

import httpx

import main


def _bot(tmp_path, **kwargs):
    values = {
        "phone_number": "+15551234567",
        "history_db_file": str(tmp_path / "history.db"),
        "config_file": str(tmp_path / "config.json"),
    }
    values.update(kwargs)
    return main.OllamaSignalBot(**values)


def test_verbose_and_voice_preferences_survive_restart(tmp_path):
    bot = _bot(tmp_path, stt_url="http://stt:8090", tts_url="http://tts:8091")
    asyncio.run(bot.handle_command("+1", "/verbose"))
    asyncio.run(bot.handle_command("+1", "/voice always"))
    asyncio.run(bot.handle_command("+2", "/verbose"))
    asyncio.run(bot.handle_command("+2", "/voice off"))

    restarted = _bot(tmp_path, stt_url="http://stt:8090", tts_url="http://tts:8091")
    assert "+1" in restarted.verbose_users
    assert restarted.voice_users.get("+1") == "always"
    assert "+2" in restarted.verbose_users
    assert restarted.voice_users.get("+2") == "off"


def test_token_counts_and_all_time_messages_persist(tmp_path):
    def handler(request):
        return httpx.Response(200, json={
            "message": {"content": "ok"},
            "prompt_eval_count": 10,
            "eval_count": 5,
        })

    bot = _bot(tmp_path)
    bot.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    asyncio.run(bot.query_ollama("+1", "hello"))
    assert bot.get_stats()["all_time_messages"] == 2

    restarted = _bot(tmp_path)
    stats = restarted.get_stats()
    assert stats["total_tokens_in"] == 10
    assert stats["total_tokens_out"] == 5
    assert stats["all_time_messages"] == 2


def test_clear_history_keeps_all_time_count(tmp_path):
    def handler(request):
        return httpx.Response(200, json={"message": {"content": "ok"}})

    bot = _bot(tmp_path)
    bot.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    asyncio.run(bot.query_ollama("+1", "hello"))
    bot.clear_sender_history("+1")

    stats = bot.get_stats()
    assert stats["total_messages"] == 0
    assert stats["all_time_messages"] == 2


def test_stats_pagination_is_stable(tmp_path):
    bot = _bot(tmp_path)
    for i in range(5):
        bot.conversations[f"+{i}"] = [
            {"role": "user", "content": "x"} for _ in range(i + 1)
        ]

    first = bot.get_stats(limit=2, offset=0)
    second = bot.get_stats(limit=2, offset=2)
    assert first["per_user_total"] == 5
    assert first["total_messages"] == 15
    assert list(first["per_user"]) == ["+0", "+1"]
    assert list(second["per_user"]) == ["+2", "+3"]
    assert first["limit"] == 2
    assert first["offset"] == 0


def test_stats_pagination_uses_database(tmp_path):
    bot = _bot(tmp_path)
    for i in range(5):
        for _ in range(i + 1):
            bot._persist_message(f"+{i}", "user", "x")

    page = bot.get_stats(limit=2, offset=1)
    assert page["per_user_total"] == 5
    assert page["total_messages"] == 15
    assert list(page["per_user"]) == ["+1", "+2"]
    assert page["all_time_messages"] == 15


def test_corrupt_usage_counter_does_not_hide_other_metadata(tmp_path):
    bot = _bot(tmp_path)
    bot._set_metadata("total_prompt_tokens", "nan")
    bot._set_metadata("total_completion_tokens", "7")
    bot._set_metadata("all_time_messages", "9")
    bot.db.commit()

    restarted = _bot(tmp_path)
    stats = restarted.get_stats()
    assert stats["total_tokens_in"] == 0
    assert stats["total_tokens_out"] == 7
    assert stats["all_time_messages"] == 9


def test_reset_all_clears_preferences_and_usage(tmp_path):
    bot = _bot(tmp_path)
    bot.verbose_users.add("+1")
    bot.voice_users["+1"] = "always"
    bot._save_user_preferences("+1")
    bot.total_prompt_tokens = 10
    bot.total_completion_tokens = 5
    bot.all_time_messages = 3
    bot._persist_token_counts()

    bot.phone_number = ""
    bot.client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"models": []})
        )
    )
    asyncio.run(bot.reset_all())

    restarted = _bot(tmp_path)
    assert restarted.verbose_users == set()
    assert restarted.voice_users == {}
    assert restarted.get_stats()["total_tokens_in"] == 0
    assert restarted.get_stats()["all_time_messages"] == 0
