"""Tests for the Ollama Signal Bot.

Pure logic is tested directly; network calls are mocked via httpx.MockTransport.
"""

import asyncio
import json
import os
import tempfile

import httpx
import pytest
from aiohttp.test_utils import TestClient, TestServer

import main
import webui


# ── format_for_signal (Markdown → plain text) ─────────────────────

def test_bold():
    assert main.format_for_signal("**hello**") == "hello"


def test_italic():
    assert main.format_for_signal("*hello*") == "hello"


def test_bold_italic():
    assert main.format_for_signal("***hello***") == "hello"


def test_inline_code():
    assert main.format_for_signal("use `ls -la` here") == "use ls -la here"


def test_code_block():
    result = main.format_for_signal("```python\nprint('hi')\n```")
    assert "print('hi')" in result
    assert "```" not in result


def test_header():
    assert main.format_for_signal("## Heading") == "HEADING"


def test_link():
    assert main.format_for_signal("[text](https://example.com)") == "text (https://example.com)"


def test_image():
    assert main.format_for_signal("![alt](https://x/y.png)") == "[Image: alt]"


def test_unordered_list():
    assert main.format_for_signal("- item") == "• item"


def test_ordered_list():
    assert main.format_for_signal("1. first") == "first"


def test_blockquote():
    assert main.format_for_signal("> quote") == "│ quote"


def test_strikethrough():
    assert main.format_for_signal("~~gone~~") == "gone"


def test_horizontal_rule():
    assert "─" in main.format_for_signal("---")


def test_snake_case_not_italicized():
    # Underscores between word characters must not be treated as italics.
    assert "snake_case" in main.format_for_signal("snake_case")


# ── sender allowlist ──────────────────────────────────────────────

def _make_bot(allowed_senders="*", allowed_admins="*", temperature=main.DEFAULT_TEMPERATURE, config_file=None, history_db_file=":memory:", stt_url="", tts_url=""):
    if config_file is None:
        config_file = os.path.join(
            tempfile.mkdtemp(prefix="osb-test-"), "config.json"
        )
    return main.OllamaSignalBot(
        phone_number="+15551234567",
        signal_api_url="http://signal-api:8080",
        ollama_url="http://ollama:11434",
        allowed_senders=allowed_senders,
        allowed_admins=allowed_admins,
        temperature=temperature,
        config_file=config_file,
        history_db_file=history_db_file,
        stt_url=stt_url,
        tts_url=tts_url,
    )


def _voice_bot():
    """A bot with STT/TTS configured so voice is enabled."""
    return _make_bot(stt_url="http://stt:8090", tts_url="http://tts:8091")


def _wav_bytes(pcm: bytes = b"\x01\x00\x02\x00") -> bytes:
    """Build a valid 16-bit mono WAV for mocked TTS responses."""
    import io
    import wave

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(22050)
        wav.writeframes(pcm)
    return buffer.getvalue()


def test_allowlist_open():
    bot = _make_bot("*")
    assert bot.is_sender_allowed("+19998887777") is True


def test_allowlist_empty_defaults_to_open():
    bot = _make_bot("")
    assert bot.is_sender_allowed("+19998887777") is True


def test_allowlist_specific():
    bot = _make_bot("+11111111111,+22222222222")
    assert bot.is_sender_allowed("+11111111111") is True
    assert bot.is_sender_allowed("+22222222222") is True
    assert bot.is_sender_allowed("+99999999999") is False


# ── telemetry formatting ──────────────────────────────────────────

def test_telemetry_format():
    bot = _make_bot()
    result = {
        "model": "gemma4:latest",
        "total_duration": 1_610_000_000,
        "load_duration": 20_000_000,
        "prompt_eval_count": 142,
        "prompt_eval_duration": 350_000_000,
        "eval_count": 87,
        "eval_duration": 1_240_000_000,
    }
    telemetry = bot._format_telemetry(result)
    assert "gemma4:latest" in telemetry
    assert "Input tokens: 142" in telemetry
    assert "Output tokens: 87" in telemetry


# ── offline slash commands ────────────────────────────────────────

def test_cmd_help():
    bot = _make_bot()
    resp = asyncio.run(bot.handle_command("+123", "/help"))
    assert "/help" in resp
    assert "/reset" in resp
    assert "/verbose" in resp
    assert "/recent" in resp
    assert "/config" in resp


def test_cmd_reset():
    bot = _make_bot()
    resp = asyncio.run(bot.handle_command("+123", "/reset"))
    assert "cleared" in resp


def test_cmd_maxhistory_no_args():
    bot = _make_bot()
    resp = asyncio.run(bot.handle_command("+123", "/maxhistory"))
    assert "50" in resp  # default MAX_HISTORY


def test_unknown_command():
    bot = _make_bot()
    resp = asyncio.run(bot.handle_command("+123", "/nope"))
    assert "Unknown command" in resp


# ── Ollama query flow (mocked network) ────────────────────────────

def _mock_bot(handler):
    """Create a bot whose httpx client uses a mocked transport."""
    bot = _make_bot()
    bot.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return bot


def _ollama_ok(request):
    return httpx.Response(200, json={
        "model": "gemma4:latest",
        "message": {"content": "Hi there!"},
        "total_duration": 1_000_000_000,
        "load_duration": 10_000_000,
        "prompt_eval_count": 5,
        "prompt_eval_duration": 100_000_000,
        "eval_count": 3,
        "eval_duration": 200_000_000,
    })


def test_query_ollama_success():
    bot = _mock_bot(_ollama_ok)
    resp = asyncio.run(bot.query_ollama("+123", "hello"))
    assert resp == "Hi there!"
    assert [m["role"] for m in bot.conversations["+123"]] == ["user", "assistant"]


def test_query_ollama_no_model():
    bot = _make_bot()
    bot.ollama_model = ""
    resp = asyncio.run(bot.query_ollama("+123", "hi"))
    assert "No model is currently loaded" in resp


def test_query_ollama_http_error():
    def handler(request):
        return httpx.Response(500, json={"error": "boom"})

    bot = _mock_bot(handler)
    resp = asyncio.run(bot.query_ollama("+123", "hi"))
    assert "Error communicating with Ollama" in resp


def test_query_ollama_history_bounded():
    bot = _mock_bot(_ollama_ok)
    bot.max_history = 1
    for msg in ["first", "second", "third", "fourth"]:
        asyncio.run(bot.query_ollama("+123", msg))
    history = bot.conversations["+123"]
    assert len(history) <= 3  # bounded to roughly max_history pairs
    assert history[-2]["content"] == "fourth"  # latest user message retained


# ── Signal messaging (mocked network) ─────────────────────────────

def test_send_message_chunks_long_messages():
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={})

    bot = _mock_bot(handler)
    asyncio.run(bot.send_message("+123", "x" * 5000))

    assert len(sent) == 2
    assert all(len(m["message"]) <= 4096 for m in sent)
    assert all(m["recipients"] == ["+123"] for m in sent)
    assert all(m["number"] == "+15551234567" for m in sent)


def test_receive_messages_account_not_registered():
    def handler(request):
        return httpx.Response(400, json={})

    bot = _mock_bot(handler)
    assert asyncio.run(bot.receive_messages()) == []


def test_send_typing_stop_uses_delete_with_body():
    requests = []

    def handler(request):
        requests.append((request.method, request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={})

    bot = _mock_bot(handler)
    asyncio.run(bot.send_typing("+123", stop=True))
    assert requests == [
        ("DELETE", "/v1/typing-indicator/+15551234567", {"recipient": "+123"})
    ]


def test_receive_messages_timeout():
    def handler(request):
        raise httpx.TimeoutException("timed out")

    bot = _mock_bot(handler)
    assert asyncio.run(bot.receive_messages()) == []


def test_send_voice_caps_caption_to_signal_limit():
    captured = {}

    def handler(request):
        captured.update(json.loads(request.content))
        return httpx.Response(200, json={})

    bot = _mock_bot(handler)
    sent = asyncio.run(bot.send_voice("+123", "x" * 5000, b"audio"))
    assert sent is True
    assert len(captured["message"]) <= main.MAX_SIGNAL_MESSAGE_LENGTH
    assert captured["message"].endswith("…")


# ── slash-command argument validation ─────────────────────────────

def test_maxhistory_invalid_number():
    bot = _make_bot()
    resp = asyncio.run(bot.handle_command("+123", "/maxhistory abc"))
    assert "valid integer" in resp


def test_maxhistory_too_low():
    bot = _make_bot()
    resp = asyncio.run(bot.handle_command("+123", "/maxhistory 0"))
    assert "at least 1" in resp


def test_maxhistory_too_high():
    bot = _make_bot()
    resp = asyncio.run(bot.handle_command("+123", "/maxhistory 10001"))
    assert "cannot exceed" in resp


def test_maxhistory_set():
    bot = _make_bot()
    resp = asyncio.run(bot.handle_command("+123", "/maxhistory 25"))
    assert "25" in resp
    assert bot.max_history == 25


def test_verbose_toggle():
    bot = _make_bot()
    resp_on = asyncio.run(bot.handle_command("+123", "/verbose"))
    assert "enabled" in resp_on
    assert "+123" in bot.verbose_users
    resp_off = asyncio.run(bot.handle_command("+123", "/verbose"))
    assert "disabled" in resp_off
    assert "+123" not in bot.verbose_users


def test_history_empty():
    bot = _make_bot()
    resp = asyncio.run(bot.handle_command("+123", "/history"))
    assert "No conversation history" in resp


def test_model_no_args():
    bot = _make_bot()
    resp = asyncio.run(bot.handle_command("+123", "/model"))
    assert "gemma4:latest" in resp


# ── format_for_signal edge cases ──────────────────────────────────

def test_format_empty():
    assert main.format_for_signal("") == ""


def test_format_collapses_blank_lines():
    assert main.format_for_signal("a\n\n\n\nb") == "a\n\nb"


def test_image_no_alt():
    assert main.format_for_signal("![](https://x/y.png)") == "[Image: ]"


# ── /recent and /config commands ──────────────────────────────────

def test_recent_empty():
    bot = _make_bot()
    resp = asyncio.run(bot.handle_command("+123", "/recent"))
    assert "No conversation yet" in resp


def test_recent_shows_history():
    bot = _make_bot()
    bot.conversations["+123"] = [
        {"role": "user", "content": "hello there"},
        {"role": "assistant", "content": "hi, how can I help?"},
    ]
    resp = asyncio.run(bot.handle_command("+123", "/recent"))
    assert "hello there" in resp
    assert "how can I help" in resp
    assert "You" in resp
    assert "Bot" in resp


def test_recent_invalid_number():
    bot = _make_bot()
    bot.conversations["+123"] = [{"role": "user", "content": "x"}]
    resp = asyncio.run(bot.handle_command("+123", "/recent abc"))
    assert "valid number" in resp


def test_recent_too_low():
    bot = _make_bot()
    bot.conversations["+123"] = [{"role": "user", "content": "x"}]
    resp = asyncio.run(bot.handle_command("+123", "/recent 0"))
    assert "at least 1" in resp


def test_recent_caps_at_20():
    bot = _make_bot()
    bot.conversations["+123"] = [
        {"role": "user", "content": f"message number {i}"} for i in range(25)
    ]
    resp = asyncio.run(bot.handle_command("+123", "/recent 999"))
    assert "message number 24" in resp
    assert "message number 0" not in resp


def test_config():
    bot = _make_bot()
    resp = asyncio.run(bot.handle_command("+123", "/config"))
    assert "gemma4:latest" in resp
    assert "OPEN" in resp
    assert "50 pairs" in resp


# ── security controls ─────────────────────────────────────────────

def test_admin_open_default():
    bot = _make_bot()
    assert bot.is_admin("+123") is True


def test_admin_specific():
    bot = _make_bot(allowed_admins="+111")
    assert bot.is_admin("+111") is True
    assert bot.is_admin("+222") is False


def test_model_change_requires_admin():
    bot = _make_bot(allowed_admins="+111")
    resp = asyncio.run(bot.handle_command("+222", "/model gemma4:latest"))
    assert "admin" in resp


def test_model_show_allowed_for_non_admin():
    bot = _make_bot(allowed_admins="+111")
    resp = asyncio.run(bot.handle_command("+222", "/model"))
    assert "gemma4:latest" in resp


def test_maxhistory_change_requires_admin():
    bot = _make_bot(allowed_admins="+111")
    resp = asyncio.run(bot.handle_command("+222", "/maxhistory 25"))
    assert "admin" in resp


def test_config_requires_admin():
    bot = _make_bot(allowed_admins="+111")
    resp = asyncio.run(bot.handle_command("+222", "/config"))
    assert "admin" in resp


def test_rate_limiting():
    bot = _make_bot()
    for _ in range(main.RATE_LIMIT_MESSAGES):
        assert bot.is_rate_limited("+123") is False
    assert bot.is_rate_limited("+123") is True


def test_query_ollama_caps_output():
    def handler(request):
        return httpx.Response(200, json={"message": {"content": "x" * 5000}})

    bot = _mock_bot(handler)
    resp = asyncio.run(bot.query_ollama("+123", "hi"))
    assert len(resp) == main.MAX_OUTPUT_LENGTH + 1  # +1 for the ellipsis
    assert resp.endswith("…")


def test_handle_message_caps_input():
    chat_payloads = []

    def handler(request):
        if request.url.path == "/api/chat":
            chat_payloads.append(json.loads(request.content))
            return httpx.Response(200, json={"message": {"content": "ok"}})
        return httpx.Response(200, json={})

    bot = _mock_bot(handler)
    envelope = {"source": "+123", "dataMessage": {"message": "y" * 6000}}
    asyncio.run(bot.handle_message(envelope))
    assert len(chat_payloads[0]["messages"][-1]["content"]) == main.MAX_INPUT_LENGTH


# ── group handling and generation options ────────────────────────

def test_handle_message_ignores_group():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={})

    bot = _mock_bot(handler)
    envelope = {
        "source": "+123",
        "dataMessage": {"message": "hello", "groupInfo": {"groupId": "abc"}},
    }
    asyncio.run(bot.handle_message(envelope))
    assert requests == []  # no typing, no send, no Ollama query


def test_query_ollama_sends_generation_options():
    payloads = []

    def handler(request):
        payloads.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": "ok"}})

    bot = _mock_bot(handler)
    asyncio.run(bot.query_ollama("+123", "hi"))
    options = payloads[0].get("options", {})
    assert options["num_predict"] == main.MAX_OUTPUT_TOKENS
    assert options["temperature"] == main.DEFAULT_TEMPERATURE
    assert options["top_p"] == main.DEFAULT_TOP_P
    assert options["top_k"] == main.DEFAULT_TOP_K


def test_temperature_configurable():
    bot = _make_bot(temperature=0.3)
    assert bot.temperature == 0.3


# ── runtime config (web UI) ───────────────────────────────────────

def test_get_runtime_config():
    bot = _make_bot()
    cfg = bot.get_runtime_config()
    assert cfg["ollama_model"] == "gemma4:latest"
    assert cfg["signal_api_url"] == "http://signal-api:8080"
    assert cfg["ollama_url"] == "http://ollama:11434"
    assert cfg["temperature"] == 0.7
    assert cfg["num_predict"] == 1024
    assert cfg["top_p"] == 0.9
    assert cfg["top_k"] == 40
    assert cfg["allowed_senders"] == "*"
    assert cfg["max_history"] == 50


def test_senders_roundtrip():
    bot = _make_bot()
    bot.allowed_senders = {"+111", "+222"}
    assert bot._senders_to_str(bot.allowed_senders) == "+111,+222"
    assert bot._str_to_senders("+111,+222") == {"+111", "+222"}
    assert bot._str_to_senders("*") is None


def test_apply_runtime_config():
    bot = _make_bot()
    bot.apply_runtime_config({
        "ollama_model": "llama3.2:latest",
        "temperature": 0.3,
        "max_history": 100,
        "allowed_senders": "+111",
    })
    assert bot.ollama_model == "llama3.2:latest"
    assert bot.temperature == 0.3
    assert bot.max_history == 100
    assert bot.allowed_senders == {"+111"}


def test_apply_runtime_config_validation():
    bot = _make_bot()
    with pytest.raises(ValueError):
        bot.apply_runtime_config({"temperature": 5.0})
    with pytest.raises(ValueError):
        bot.apply_runtime_config({"max_history": 0})
    with pytest.raises(ValueError):
        bot.apply_runtime_config({"num_predict": 0})
    with pytest.raises(ValueError):
        bot.apply_runtime_config({"top_p": 1.5})
    with pytest.raises(ValueError):
        bot.apply_runtime_config({"top_k": 0})


def test_apply_runtime_config_ollama_url():
    bot = _make_bot()
    bot.apply_runtime_config({"ollama_url": "http://192.168.1.50:11434"})
    assert bot.ollama_url == "http://192.168.1.50:11434"


def test_apply_runtime_config_invalid_ollama_url():
    bot = _make_bot()
    with pytest.raises(ValueError):
        bot.apply_runtime_config({"ollama_url": "not-a-url"})


def test_apply_runtime_config_signal_api_url():
    bot = _make_bot()
    bot.apply_runtime_config({"signal_api_url": "http://192.168.1.60:8080"})
    assert bot.signal_api_url == "http://192.168.1.60:8080"


def test_apply_runtime_config_invalid_signal_api_url():
    bot = _make_bot()
    with pytest.raises(ValueError):
        bot.apply_runtime_config({"signal_api_url": "not-a-url"})


def test_get_available_models():
    def handler(request):
        return httpx.Response(200, json={
            "models": [
                {"name": "a", "size": 1024 ** 3, "details": {"quantization_level": "Q4_K_M", "parameter_size": "7B"}},
                {"name": "b", "size": 2 * 1024 ** 3, "details": {}},
            ]
        })

    bot = _mock_bot(handler)
    models = asyncio.run(bot.get_available_models())
    assert models[0]["name"] == "a"
    assert models[0]["size_gb"] == 1.0
    assert models[0]["quantization"] == "Q4_K_M"
    assert models[1]["name"] == "b"


def test_reset_runtime_config(tmp_path):
    cfg = tmp_path / "config.json"
    bot = _make_bot(config_file=str(cfg))
    bot.apply_runtime_config({"temperature": 0.3, "ollama_model": "custom"})
    assert bot.temperature == 0.3
    assert bot.ollama_model == "custom"

    bot.reset_runtime_config()
    assert bot.temperature == 0.7  # default
    assert bot.ollama_model == "gemma4:latest"  # default
    assert not cfg.exists()  # persisted config removed


def test_reset_runtime_config_and_detect_model(tmp_path):
    bot = _make_bot(config_file=str(tmp_path / "config.json"))
    bot.ollama_model = ""
    bot._initial_config["ollama_model"] = ""

    async def fake_get(path):
        if path == "/api/tags":
            return {"models": [{"name": "detected:latest"}]}
        return None

    bot.ollama_get = fake_get
    asyncio.run(bot.reset_runtime_config_and_detect_model())
    assert bot.ollama_model == "detected:latest"


# ── web UI token ──────────────────────────────────────────────────

def test_resolve_webui_token_from_env(monkeypatch):
    monkeypatch.setenv("WEBUI_TOKEN", "mysecret")
    assert main._resolve_webui_token() == "mysecret"


def test_resolve_webui_token_generates_and_persists(monkeypatch, tmp_path):
    monkeypatch.delenv("WEBUI_TOKEN", raising=False)
    token_file = tmp_path / "webui-token"
    monkeypatch.setattr(main, "WEBUI_TOKEN_FILE", str(token_file))
    token = main._resolve_webui_token()
    assert token and len(token) >= 32
    assert token_file.read_text().strip() == token
    assert token_file.stat().st_mode & 0o777 == 0o600


def test_resolve_webui_token_loads_existing(monkeypatch, tmp_path):
    monkeypatch.delenv("WEBUI_TOKEN", raising=False)
    token_file = tmp_path / "webui-token"
    token_file.write_text("persistedtoken123")
    token_file.chmod(0o644)
    monkeypatch.setattr(main, "WEBUI_TOKEN_FILE", str(token_file))
    assert main._resolve_webui_token() == "persistedtoken123"
    assert token_file.stat().st_mode & 0o777 == 0o600


# ── SQLite history & stats ────────────────────────────────────────

def test_history_persistence(tmp_path):
    db = tmp_path / "history.db"

    def handler(request):
        return httpx.Response(200, json={
            "message": {"content": "hi there"},
            "prompt_eval_count": 5,
            "eval_count": 3,
        })

    bot = _make_bot(history_db_file=str(db))
    bot.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    asyncio.run(bot.query_ollama("+123", "hello"))
    assert [m["content"] for m in bot.conversations["+123"]] == ["hello", "hi there"]

    # A new bot reading the same DB should load the history.
    bot2 = _make_bot(history_db_file=str(db))
    assert [m["content"] for m in bot2.conversations["+123"]] == ["hello", "hi there"]


def test_clear_sender_history(tmp_path):
    db = tmp_path / "history.db"
    bot = _make_bot(history_db_file=str(db))
    bot.conversations["+123"] = [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
    ]
    bot._persist_message("+123", "user", "a")
    bot._persist_message("+123", "assistant", "b")

    assert bot.clear_sender_history("+123") == 2
    assert bot.conversations["+123"] == []
    assert bot.get_stats()["total_messages"] == 0


def test_stats_tracks_tokens():
    def handler(request):
        return httpx.Response(200, json={
            "message": {"content": "ok"},
            "prompt_eval_count": 10,
            "eval_count": 5,
        })

    bot = _mock_bot(handler)
    asyncio.run(bot.query_ollama("+123", "hi"))
    stats = bot.get_stats()
    assert stats["total_tokens_in"] == 10
    assert stats["total_tokens_out"] == 5
    assert stats["total_messages"] == 2


def test_unlink_account():
    def handler(request):
        assert request.method == "POST"
        assert "/v1/unregister/" in str(request.url)
        return httpx.Response(204)

    bot = _mock_bot(handler)
    bot.phone_number = "+15551234567"
    assert asyncio.run(bot.unlink_account()) is True
    assert bot.phone_number == ""


def test_unlink_account_already_unlinked():
    bot = _make_bot()
    bot.phone_number = ""
    assert asyncio.run(bot.unlink_account()) is True


def test_reset_all(tmp_path):
    def handler(request):
        return httpx.Response(200)

    cfg = tmp_path / "config.json"
    db = tmp_path / "history.db"
    bot = _make_bot(config_file=str(cfg), history_db_file=str(db))
    bot.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    bot.phone_number = "+15551234567"
    bot.conversations["+123"] = [{"role": "user", "content": "a"}]
    bot._persist_message("+123", "user", "a")
    bot.apply_runtime_config({"temperature": 0.3})
    bot.total_prompt_tokens = 10

    asyncio.run(bot.reset_all())
    assert bot.phone_number == ""
    assert bot.conversations == {}
    assert bot.get_stats()["total_messages"] == 0
    assert bot.temperature == 0.7  # reset to default
    assert bot.total_prompt_tokens == 0
    assert not cfg.exists()  # persisted config removed


def test_config_persistence(tmp_path):
    cfg = tmp_path / "config.json"
    bot = _make_bot(config_file=str(cfg))
    bot.apply_runtime_config({"ollama_model": "custom", "temperature": 0.2, "max_history": 42})

    bot2 = _make_bot(config_file=str(cfg))
    bot2.load_runtime_config()
    assert bot2.ollama_model == "custom"
    assert bot2.temperature == 0.2
    assert bot2.max_history == 42


def test_load_runtime_config_honors_blank_values(tmp_path):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"ollama_model": "", "system_prompt": "", "temperature": 0.3}))
    bot = _make_bot(config_file=str(cfg))
    bot.load_runtime_config()
    # Empty values deliberately select model auto-detection and an empty prompt.
    assert bot.ollama_model == ""
    assert bot.system_prompt == ""
    assert bot.temperature == 0.3


def test_get_status():
    bot = _make_bot()
    status = bot.get_status()
    assert status["model"] == "gemma4:latest"
    assert "uptime_seconds" in status
    assert status["active_chats"] == 0
    assert status["last_message_at"] is None
    assert status["last_message_sender"] is None


def test_last_message_tracking():
    def handler(request):
        return httpx.Response(200, json={"message": {"content": "ok"}})

    bot = _mock_bot(handler)
    assert bot.last_message_at is None
    envelope = {"source": "+123", "dataMessage": {"message": "hi"}}
    asyncio.run(bot.handle_message(envelope))
    assert bot.last_message_at is not None
    assert bot.last_message_sender == "+123"


def test_webui_get_config():
    bot = _make_bot()

    async def run():
        server = TestServer(webui.create_app(bot))
        client = TestClient(server)
        await client.start_server()
        try:
            resp = await client.get("/api/config")
            assert resp.status == 200
            data = await resp.json()
            assert data["ollama_model"] == "gemma4:latest"
        finally:
            await client.close()

    asyncio.run(run())


def test_webui_put_config():
    bot = _make_bot()

    async def run():
        server = TestServer(webui.create_app(bot))
        client = TestClient(server)
        await client.start_server()
        try:
            resp = await client.put("/api/config", json={"temperature": 0.5})
            assert resp.status == 200
            assert (await resp.json())["temperature"] == 0.5
            assert bot.temperature == 0.5
        finally:
            await client.close()

    asyncio.run(run())


def test_webui_reset_config_redetects_model():
    bot = _make_bot()
    bot.ollama_model = ""
    bot._initial_config["ollama_model"] = ""

    def handler(request):
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "detected:latest"}]})
        return httpx.Response(404)

    bot.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    async def run():
        client = TestClient(TestServer(webui.create_app(bot)))
        await client.start_server()
        try:
            resp = await client.post("/api/config/reset")
            assert resp.status == 200
            assert (await resp.json())["ollama_model"] == "detected:latest"
        finally:
            await client.close()

    asyncio.run(run())


def test_webui_auth():
    bot = _make_bot()

    async def run():
        server = TestServer(webui.create_app(bot, token="secret"))
        client = TestClient(server)
        await client.start_server()
        try:
            assert (await client.get("/api/config")).status == 401
            assert (await client.get("/api/config?token=secret")).status == 401
            non_ascii = await client.get(
                "/api/config", headers={"Authorization": "Bearer café"}
            )
            assert non_ascii.status == 401
            # The HTML page must be public so first-time users can enter a token.
            index = await client.get("/")
            assert index.status == 200
            assert "Access token" in await index.text()
            assert index.headers["X-Frame-Options"] == "DENY"
            assert "default-src 'self'" in index.headers["Content-Security-Policy"]
            ok = await client.get("/api/config", headers={"Authorization": "Bearer secret"})
            assert ok.status == 200
        finally:
            await client.close()

    asyncio.run(run())


# ── dependency checks ────────────────────────────────────────────

def test_check_dependencies():
    def handler(request):
        if request.url.path == "/v1/about":
            return httpx.Response(200, json={"version": "0.101"})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "a"}, {"name": "b"}]})
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.9"})
        if request.url.path == "/v1/accounts":
            return httpx.Response(200, json=["+15551234567"])
        return httpx.Response(404)

    bot = _mock_bot(handler)
    deps = asyncio.run(bot.check_dependencies())
    assert deps["signal_api"]["ok"] is True
    assert deps["signal_api"]["version"] == "0.101"
    assert deps["ollama"]["ok"] is True
    assert deps["ollama"]["models"] == 2
    assert deps["ollama"]["version"] == "0.40.9"
    assert deps["account"]["linked"] is True
    assert deps["account"]["phone_number"] == "+15551234567"


def test_check_dependencies_offline():
    def handler(request):
        return httpx.Response(500)

    bot = _mock_bot(handler)
    deps = asyncio.run(bot.check_dependencies())
    assert deps["signal_api"]["ok"] is False
    assert deps["ollama"]["ok"] is False
    assert deps["account"]["linked"] is False


def test_webui_status():
    def handler(request):
        if request.url.path == "/v1/about":
            return httpx.Response(200, json={"version": "0.101"})
        return httpx.Response(200, json=[])

    bot = _mock_bot(handler)

    async def run():
        server = TestServer(webui.create_app(bot))
        client = TestClient(server)
        await client.start_server()
        try:
            resp = await client.get("/api/status")
            assert resp.status == 200
            data = await resp.json()
            assert data["dependencies"]["signal_api"]["ok"] is True
            assert data["dependencies"]["account"]["linked"] is False
        finally:
            await client.close()

    asyncio.run(run())


# ── voice interaction ──────────────────────────────────────────────

def test_voice_disabled_by_default():
    bot = _make_bot()
    assert bot._voice_enabled() is False


def test_voice_enabled_with_urls():
    bot = _voice_bot()
    assert bot._voice_enabled() is True


def test_find_audio_attachment_none():
    bot = _voice_bot()
    assert bot._find_audio_attachment({"message": "hi"}) is None
    assert bot._find_audio_attachment({}) is None


def test_find_audio_attachment_audio():
    bot = _voice_bot()
    dm = {"attachments": [{"contentType": "audio/ogg", "id": "abc"}]}
    att = bot._find_audio_attachment(dm)
    assert att is not None and att["id"] == "abc"


def test_find_audio_attachment_ignores_images():
    bot = _voice_bot()
    dm = {"attachments": [{"contentType": "image/jpeg", "id": "img"}]}
    assert bot._find_audio_attachment(dm) is None


def test_find_audio_attachment_content_type_with_parameters():
    """Signal often sends 'audio/ogg; codecs=opus' — parameters must be stripped."""
    bot = _voice_bot()
    dm = {"attachments": [{"contentType": "audio/ogg; codecs=opus", "id": "abc"}]}
    att = bot._find_audio_attachment(dm)
    assert att is not None and att["id"] == "abc"


def test_find_audio_attachment_ignores_video_with_parameters():
    bot = _voice_bot()
    dm = {"attachments": [{"contentType": "video/mp4; codecs=avc1", "id": "v"}]}
    assert bot._find_audio_attachment(dm) is None


def test_should_reply_voice_echo():
    bot = _voice_bot()
    # echo: voice in -> voice out; text in -> text out
    assert bot._should_reply_voice("+1", is_voice=True) is True
    assert bot._should_reply_voice("+1", is_voice=False) is False


def test_should_reply_voice_off():
    bot = _voice_bot()
    bot.voice_users["+1"] = "off"
    assert bot._should_reply_voice("+1", is_voice=True) is False


def test_should_reply_voice_always():
    bot = _voice_bot()
    bot.voice_users["+1"] = "always"
    assert bot._should_reply_voice("+1", is_voice=False) is True


def test_should_reply_voice_disabled():
    bot = _make_bot()  # no STT/TTS
    assert bot._should_reply_voice("+1", is_voice=True) is False


def test_cmd_voice_disabled():
    bot = _make_bot()
    resp = asyncio.run(bot.handle_command("+1", "/voice"))
    assert "disabled" in resp


def test_cmd_voice_show_default():
    bot = _voice_bot()
    resp = asyncio.run(bot.handle_command("+1", "/voice"))
    assert "echo" in resp


def test_cmd_voice_set_off_and_back():
    bot = _voice_bot()
    resp = asyncio.run(bot.handle_command("+1", "/voice off"))
    assert "off" in resp and bot.voice_users["+1"] == "off"
    resp = asyncio.run(bot.handle_command("+1", "/voice always"))
    assert bot.voice_users["+1"] == "always"
    # echo resets to default (key removed)
    asyncio.run(bot.handle_command("+1", "/voice echo"))
    assert "+1" not in bot.voice_users


def test_cmd_voice_invalid():
    bot = _voice_bot()
    resp = asyncio.run(bot.handle_command("+1", "/voice bogus"))
    assert "Usage" in resp


def test_transcribe_audio_mock():
    bot = _voice_bot()

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/transcribe"
        payload = json.loads(request.content)
        assert "audio" in payload
        # The bot asks STT to pre-reject over-long notes (saves Whisper CPU).
        assert payload["max_duration"] == bot.max_audio_seconds
        return httpx.Response(200, json={"text": "hello world", "language": "en", "duration": 1.0})

    bot.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    result = asyncio.run(bot.transcribe_audio(b"rawbytes"))
    assert result["text"] == "hello world"
    assert result["language"] == "en"


def test_synthesize_audio_mock(tmp_path):
    bot = _voice_bot()
    bot.history_db_file = str(tmp_path / "history.db")
    import base64 as b64
    wav = _wav_bytes(b"data")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/synthesize"
        return httpx.Response(200, json={"audio": b64.b64encode(wav).decode(), "format": "wav"})

    bot.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    audio = asyncio.run(bot.synthesize_audio("hi"))
    assert audio == wav


def test_transcribe_audio_disabled():
    bot = _make_bot()
    assert asyncio.run(bot.transcribe_audio(b"x")) is None


def test_handle_voice_message_end_to_end():
    """A voice note is transcribed, answered by Ollama, and spoken back."""
    bot = _voice_bot()

    calls = {"send_voice": 0, "send_message": 0}

    async def fake_download(att_id):
        return b"audio-bytes"

    async def fake_transcribe(audio):
        return {"text": "what time is it", "language": "en", "duration": 1.5}

    async def fake_query(sender, prompt, voice=False):
        assert prompt == "what time is it"
        return "It is noon."

    async def fake_synthesize(text, language="en"):
        return b"RIFFaudio"

    async def fake_send_voice(recipient, text, audio):
        calls["send_voice"] += 1
        return True

    async def fake_send_message(recipient, message):
        calls["send_message"] += 1

    async def fake_typing(recipient, stop=False):
        return

    bot.download_attachment = fake_download
    bot.transcribe_audio = fake_transcribe
    bot.query_ollama = fake_query
    bot.synthesize_audio = fake_synthesize
    bot.send_voice = fake_send_voice
    bot.send_message = fake_send_message
    bot.send_typing = fake_typing

    envelope = {
        "source": "+1999",
        "dataMessage": {
            "attachments": [{"contentType": "audio/ogg", "id": "a1"}],
        },
    }
    asyncio.run(bot.handle_message(envelope))
    assert calls["send_voice"] == 1
    assert calls["send_message"] == 0


def test_handle_voice_unintelligible():
    bot = _voice_bot()

    async def fake_download(att_id):
        return b"audio"

    async def fake_transcribe(audio):
        return None

    sent = []

    async def fake_send_message(recipient, message):
        sent.append(message)

    async def fake_typing(recipient, stop=False):
        return

    bot.download_attachment = fake_download
    bot.transcribe_audio = fake_transcribe
    bot.send_message = fake_send_message
    bot.send_typing = fake_typing

    envelope = {
        "source": "+1999",
        "dataMessage": {"attachments": [{"contentType": "audio/ogg", "id": "a1"}]},
    }
    asyncio.run(bot.handle_message(envelope))
    assert any("couldn't understand" in m for m in sent)


def test_handle_voice_too_long_rejected():
    """Over-long voice notes are rejected without querying Ollama or sending voice."""
    bot = _voice_bot()

    async def fake_download(att_id):
        return b"audio"

    async def fake_transcribe(audio):
        return {"text": "hello", "language": "en", "duration": main.MAX_AUDIO_SECONDS + 60}

    async def fake_query(sender, prompt, voice=False):
        raise AssertionError("query_ollama must not run for over-long notes")

    async def fake_send_voice(recipient, text, audio):
        raise AssertionError("send_voice must not run for over-long notes")

    sent = []

    async def fake_send_message(recipient, message):
        sent.append(message)

    async def fake_typing(recipient, stop=False):
        return

    bot.download_attachment = fake_download
    bot.transcribe_audio = fake_transcribe
    bot.query_ollama = fake_query
    bot.send_voice = fake_send_voice
    bot.send_message = fake_send_message
    bot.send_typing = fake_typing

    envelope = {
        "source": "+1999",
        "dataMessage": {"attachments": [{"contentType": "audio/ogg; codecs=opus", "id": "a1"}]},
    }
    asyncio.run(bot.handle_message(envelope))
    assert any("too long" in m for m in sent)


def test_voice_send_failure_falls_back_to_text():
    bot = _voice_bot()
    bot.voice_users["+1999"] = "always"
    sent = []

    async def fake_query(sender, prompt, voice=False):
        assert voice is True
        return "The answer"

    async def fake_synthesize(text, language="en"):
        return b"RIFFaudio"

    async def fake_send_message(recipient, message):
        sent.append(message)

    async def fake_typing(recipient, stop=False):
        return

    bot.query_ollama = fake_query
    bot.synthesize_audio = fake_synthesize
    bot.send_message = fake_send_message
    bot.send_typing = fake_typing
    bot.client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(500))
    )

    envelope = {"source": "+1999", "dataMessage": {"message": "question"}}
    asyncio.run(bot.handle_message(envelope))
    assert sent == ["The answer"]


def test_send_voice_streamed_propagates_delivery_failure():
    bot = _voice_bot()

    async def fake_synth(text, language="en"):
        return b"WAV"

    async def failed_send(recipient, text, audio):
        return False

    bot.synthesize_audio = fake_synth
    bot.send_voice = failed_send
    assert asyncio.run(bot.send_voice_streamed("+1", "Hello.", "caption")) is False


# ── voice improvements: spoken cap, caption, sentence streaming ─────

def test_split_sentences_basic():
    assert main.split_sentences("Hi there. How are you? Good!") == [
        "Hi there.", "How are you?", "Good!",
    ]


def test_split_sentences_single():
    assert main.split_sentences("Hello") == ["Hello"]


def test_split_sentences_empty():
    assert main.split_sentences("") == []
    assert main.split_sentences("   ") == []


def test_truncate_spoken_short_passthrough():
    assert main.truncate_spoken("Short reply.") == "Short reply."


def test_truncate_spoken_prefers_sentence_boundary():
    text = "First sentence. Second sentence. Third sentence goes on and on."
    out = main.truncate_spoken(text, limit=45)
    # Should keep whole sentences only, not cut mid-sentence.
    assert out.endswith(".") and len(out) <= 45


def test_truncate_spoken_hard_cut_word_boundary():
    text = "word " * 400  # long, no sentence punctuation
    out = main.truncate_spoken(text, limit=50)
    assert len(out) <= 51  # includes ellipsis
    assert out.endswith("…")


def test_send_voice_streamed_first_chunk_caption():
    bot = _voice_bot()
    sent = []

    async def fake_synth(text, language="en"):
        return b"WAV:" + text.encode()

    async def fake_send_voice(recipient, text, audio):
        sent.append(text)
        return True

    bot.synthesize_audio = fake_synth
    bot.send_voice = fake_send_voice
    ok = asyncio.run(bot.send_voice_streamed("+1", "One. Two. Three.", "CAPTION"))
    assert ok is True
    # Only the first voice note carries the caption.
    assert sent[0] == "CAPTION"
    assert sent[1:] == ["", ""]


def test_send_voice_streamed_tts_failure_returns_false():
    bot = _voice_bot()

    async def fake_synth(text, language="en"):
        return None

    bot.synthesize_audio = fake_synth
    ok = asyncio.run(bot.send_voice_streamed("+1", "Hello there.", "cap"))
    assert ok is False


def test_query_ollama_voice_system_prompt():
    """Voice turns get a concise-reply nudge appended to the system prompt."""
    bot = _voice_bot()
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        captured["system"] = payload["messages"][0]["content"]
        return httpx.Response(200, json={
            "message": {"content": "ok"},
            "prompt_eval_count": 1, "eval_count": 1,
        })

    bot.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    asyncio.run(bot.query_ollama("+1", "hi", voice=True))
    assert "voice note" in captured["system"]
    assert bot.system_prompt not in captured["system"] or "voice" in captured["system"]


def test_check_dependencies_includes_voice():
    bot = _voice_bot()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    bot.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    status = asyncio.run(bot.check_dependencies())
    assert "stt" in status and status["stt"]["ok"] is True
    assert "tts" in status and status["tts"]["ok"] is True


# ── round 4: web UI config, TTS cache, language, max duration ───────

def test_runtime_config_includes_voice_urls():
    bot = _voice_bot()
    cfg = bot.get_runtime_config()
    assert cfg["stt_url"] == "http://stt:8090"
    assert cfg["tts_url"] == "http://tts:8091"


def test_apply_runtime_config_voice_urls():
    bot = _make_bot()
    bot.apply_runtime_config({"stt_url": "http://stt:8090/", "tts_url": "http://tts:8091"})
    assert bot.stt_url == "http://stt:8090"  # trailing slash stripped
    assert bot._voice_enabled() is True


def test_apply_runtime_config_invalid_voice_url():
    bot = _make_bot()
    with pytest.raises(ValueError):
        bot.apply_runtime_config({"stt_url": "ftp://bad"})


def test_apply_runtime_config_empty_voice_url_disables():
    bot = _voice_bot()
    bot.apply_runtime_config({"stt_url": "", "tts_url": ""})
    assert bot._voice_enabled() is False


def test_corrupt_tts_cache_is_replaced_from_service(tmp_path):
    import base64 as b64

    bot = _voice_bot()
    bot.history_db_file = str(tmp_path / "history.db")
    wav = _wav_bytes(b"valid")
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(200, json={"audio": b64.b64encode(wav).decode()})

    bot.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    assert asyncio.run(bot.synthesize_audio("hello")) == wav
    cache_file = next((tmp_path / "tts-cache").glob("*.wav"))
    cache_file.write_bytes(b"corrupted")

    assert asyncio.run(bot.synthesize_audio("hello")) == wav
    assert calls["n"] == 2
    assert cache_file.read_bytes() == wav


def test_tts_cache_hit(tmp_path):
    """A second identical synthesis is served from cache (no HTTP call)."""
    bot = _voice_bot()
    bot.history_db_file = str(tmp_path / "history.db")
    import base64 as b64
    wav = _wav_bytes(b"cached")
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json={"audio": b64.b64encode(wav).decode(), "format": "wav"})

    bot.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    a1 = asyncio.run(bot.synthesize_audio("hello", language="en"))
    a2 = asyncio.run(bot.synthesize_audio("hello", language="en"))
    assert a1 == wav and a2 == wav
    assert calls["n"] == 1  # second call served from cache


def test_tts_cache_keyed_by_language(tmp_path):
    bot = _voice_bot()
    bot.history_db_file = str(tmp_path / "history.db")
    import base64 as b64
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        payload = json.loads(request.content)
        assert "language" in payload
        return httpx.Response(200, json={"audio": b64.b64encode(_wav_bytes(b"audio")).decode(), "format": "wav"})

    bot.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    asyncio.run(bot.synthesize_audio("hola", language="es"))
    asyncio.run(bot.synthesize_audio("hola", language="en"))
    assert calls["n"] == 2  # different language = different cache key


def test_handle_voice_too_long():
    """A voice note exceeding MAX_AUDIO_SECONDS is rejected without calling Ollama."""
    bot = _voice_bot()
    sent = []

    async def fake_download(att_id):
        return b"audio"

    async def fake_transcribe(audio):
        return {"text": "long note", "language": "en", "duration": main.MAX_AUDIO_SECONDS + 30}

    async def fake_send_message(recipient, message):
        sent.append(message)

    async def fake_typing(recipient, stop=False):
        return

    async def fake_query(sender, prompt, voice=False):  # must NOT be called
        raise AssertionError("query_ollama should not run for over-long notes")

    bot.download_attachment = fake_download
    bot.transcribe_audio = fake_transcribe
    bot.send_message = fake_send_message
    bot.send_typing = fake_typing
    bot.query_ollama = fake_query

    envelope = {
        "source": "+1999",
        "dataMessage": {"attachments": [{"contentType": "audio/ogg", "id": "a1"}]},
    }
    asyncio.run(bot.handle_message(envelope))
    assert any("too long" in m for m in sent)


# ── regression tests for runtime and delivery failures ─────────────

def test_empty_voice_urls_persist_across_restart(tmp_path):
    cfg = tmp_path / "config.json"
    bot = _voice_bot()
    bot.config_file = str(cfg)
    bot.apply_runtime_config({"stt_url": "", "tts_url": ""})

    restarted = _voice_bot()
    restarted.config_file = str(cfg)
    restarted.load_runtime_config()
    assert restarted.stt_url == ""
    assert restarted.tts_url == ""
    assert restarted._voice_enabled() is False


def test_reset_runtime_config_restores_initial_voice_urls(tmp_path):
    bot = _voice_bot()
    bot.config_file = str(tmp_path / "config.json")
    bot.apply_runtime_config({"stt_url": "", "tts_url": ""})
    bot.reset_runtime_config()
    assert bot.stt_url == "http://stt:8090"
    assert bot.tts_url == "http://tts:8091"


def test_reset_all_aborts_if_unlink_fails(tmp_path):
    cfg = tmp_path / "config.json"
    bot = _make_bot(config_file=str(cfg))
    bot.client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(500))
    )
    bot.conversations["+123"] = [{"role": "user", "content": "keep me"}]
    bot.apply_runtime_config({"temperature": 0.2})

    assert asyncio.run(bot.reset_all()) is False
    assert bot.phone_number == "+15551234567"
    assert bot.conversations["+123"][0]["content"] == "keep me"
    assert bot.temperature == 0.2
    assert cfg.exists()


def test_check_dependencies_with_only_stt_configured():
    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"ok": True, "model": "small"})
        return httpx.Response(404)

    bot = _make_bot(stt_url="http://stt:8090", tts_url="")
    bot.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    status = asyncio.run(bot.check_dependencies())
    assert status["stt"]["ok"] is True
    assert "tts" not in status
    assert bot._voice_enabled() is False


def test_webui_rejects_non_object_mutation_payloads():
    bot = _make_bot()

    async def run():
        client = TestClient(TestServer(webui.create_app(bot)))
        await client.start_server()
        try:
            resp = await client.post("/api/conversations/reset", json=[])
            assert resp.status == 400
            resp = await client.post("/api/models/pull", json=[])
            assert resp.status == 400
            resp = await client.post("/api/models/pull", json={"name": 123})
            assert resp.status == 400
        finally:
            await client.close()

    asyncio.run(run())


def test_slash_command_config_changes_persist(tmp_path):
    cfg = tmp_path / "config.json"

    def handler(request):
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "custom"}]})
        return httpx.Response(404)

    bot = _make_bot(config_file=str(cfg))
    bot.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    asyncio.run(bot.handle_command("+123", "/model custom"))
    asyncio.run(bot.handle_command("+123", "/maxhistory 25"))

    restarted = _make_bot(config_file=str(cfg))
    restarted.load_runtime_config()
    assert restarted.ollama_model == "custom"
    assert restarted.max_history == 25


def test_invalid_persisted_values_are_not_applied(tmp_path):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"temperature": 5, "max_history": 0}))
    bot = _make_bot(config_file=str(cfg))
    bot.load_runtime_config()
    assert bot.temperature == main.DEFAULT_TEMPERATURE
    assert bot.max_history == main.MAX_HISTORY


def test_download_attachment_returns_audio():
    bot = _voice_bot()
    bot.client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, content=b"audio")
        )
    )
    assert asyncio.run(bot.download_attachment("small")) == b"audio"


def test_download_attachment_enforces_byte_limit():
    bot = _voice_bot()
    bot.max_audio_bytes = 4
    bot.client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, content=b"12345")
        )
    )
    assert asyncio.run(bot.download_attachment("large")) is None


def test_tts_cache_is_bounded_and_leaves_no_temp_files(tmp_path):
    import base64 as b64

    bot = _voice_bot()
    bot.history_db_file = str(tmp_path / "history.db")
    bot.tts_cache_max_bytes = 60
    calls = {"count": 0}

    def handler(request):
        calls["count"] += 1
        return httpx.Response(200, json={
            "audio": b64.b64encode(_wav_bytes(b"xy")).decode()
        })

    bot.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    asyncio.run(bot.synthesize_audio("one"))
    asyncio.run(bot.synthesize_audio("two"))
    cache_files = list((tmp_path / "tts-cache").glob("*.wav"))
    assert sum(path.stat().st_size for path in cache_files) <= 60
    assert len(cache_files) == 1
    assert list((tmp_path / "tts-cache").glob(".tts-*")) == []

    # The newest entry remains cached and does not require another HTTP call.
    assert asyncio.run(bot.synthesize_audio("two")) == _wav_bytes(b"xy")
    assert calls["count"] == 2


def test_webui_rejects_invalid_config_types_without_applying_them():
    bot = _make_bot()

    async def run():
        client = TestClient(TestServer(webui.create_app(bot)))
        await client.start_server()
        try:
            resp = await client.put(
                "/api/config", json={"allowed_senders": None}
            )
            assert resp.status == 400
            assert bot.allowed_senders is None
            assert bot.is_sender_allowed("+15551234567") is True
        finally:
            await client.close()

    asyncio.run(run())
