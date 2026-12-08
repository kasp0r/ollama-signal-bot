"""Strict runtime-configuration validation and recovery tests."""

import json

import pytest

import main


def _bot(tmp_path, **kwargs):
    kwargs.setdefault("history_db_file", ":memory:")
    kwargs.setdefault("config_file", str(tmp_path / "config.json"))
    return main.OllamaSignalBot(**kwargs)


@pytest.mark.parametrize("value", [None, 123, True, [], {}])
def test_allowed_senders_rejects_non_string_values(tmp_path, value):
    bot = _bot(tmp_path)
    with pytest.raises(ValueError, match="allowed_senders must be a string"):
        bot.apply_runtime_config({"allowed_senders": value})


@pytest.mark.parametrize("value", [None, 123, False, [], {}])
def test_allowed_admins_rejects_non_string_values(tmp_path, value):
    bot = _bot(tmp_path)
    with pytest.raises(ValueError, match="allowed_admins must be a string"):
        bot.apply_runtime_config({"allowed_admins": value})


@pytest.mark.parametrize("key", ["allowed_senders", "allowed_admins"])
def test_allowlists_reject_wildcard_combined_with_numbers(tmp_path, key):
    bot = _bot(tmp_path)
    with pytest.raises(ValueError, match="cannot be combined"):
        bot.apply_runtime_config({key: "*,+15551234567"})


@pytest.mark.parametrize(
    "url",
    ["http://", "https://", "http://exa mple.com", "ftp://example.com", "http://host:bad",
     "http://host/path?x=1", "http://host/path#fragment"],
)
def test_urls_require_scheme_hostname_and_valid_port(tmp_path, url):
    bot = _bot(tmp_path)
    with pytest.raises(ValueError):
        bot.apply_runtime_config({"ollama_url": url})


def test_empty_voice_url_is_valid_but_null_is_not(tmp_path):
    bot = _bot(tmp_path, stt_url="http://stt:8090", tts_url="http://tts:8091")
    bot.apply_runtime_config({"stt_url": "", "tts_url": ""})
    assert bot.stt_url == ""
    assert bot.tts_url == ""
    with pytest.raises(ValueError, match="stt_url must be a string"):
        bot.apply_runtime_config({"stt_url": None})


def test_load_applies_valid_fields_and_skips_invalid_field(tmp_path):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({
        "temperature": 0.2,
        "allowed_senders": None,  # malformed: must not become {"None"}
        "system_prompt": "Valid prompt",
    }))
    bot = _bot(tmp_path)
    bot.load_runtime_config()

    assert bot.temperature == 0.2
    assert bot.system_prompt == "Valid prompt"
    assert bot.allowed_senders is None  # unchanged open default
    assert bot.is_sender_allowed("+15551234567") is True


def test_load_does_not_partially_apply_a_bad_url(tmp_path):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"ollama_url": "http://", "top_k": 12}))
    bot = _bot(tmp_path)
    bot.load_runtime_config()
    assert bot.ollama_url == "http://ollama:11434"
    assert bot.top_k == 12


@pytest.mark.parametrize("value", [True, False, [], {}, 1.5])
def test_integer_settings_reject_non_integer_types(tmp_path, value):
    bot = _bot(tmp_path)
    with pytest.raises(ValueError):
        bot.apply_runtime_config({"max_history": value})


def test_lowering_max_history_trims_memory_and_persisted_history(tmp_path):
    db = tmp_path / "history.db"
    bot = _bot(tmp_path, history_db_file=str(db))
    bot.max_history = 5
    for i in range(6):
        bot._persist_message("+1", "user", f"message-{i}")
    bot.conversations["+1"] = [
        {"role": "user", "content": f"message-{i}"} for i in range(10)
    ]

    bot.apply_runtime_config({"max_history": 2})
    assert len(bot.conversations["+1"]) == 4
    rows = bot.db.execute("SELECT COUNT(*) FROM messages WHERE sender = '+1'").fetchone()
    assert rows[0] == 4

    restarted = _bot(tmp_path, history_db_file=str(db))
    restarted.load_runtime_config()
    assert len(restarted.conversations["+1"]) == 4


@pytest.mark.parametrize("value", ["nan", "inf", "-1", "2.5", "not-a-number"])
def test_temperature_env_falls_back_to_default(monkeypatch, value):
    monkeypatch.setenv("OLLAMA_TEMPERATURE", value)
    assert main._temperature_from_env() == main.DEFAULT_TEMPERATURE


def test_temperature_env_accepts_valid_value(monkeypatch):
    monkeypatch.setenv("OLLAMA_TEMPERATURE", "0.25")
    assert main._temperature_from_env() == 0.25
