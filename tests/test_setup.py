"""Tests for the standard-library setup helper."""

import setup as setup_helper


def _values():
    return {
        "SIGNAL_PHONE_NUMBER": "+15551234567",
        "OLLAMA_MODEL": "gemma4:latest",
        "SYSTEM_PROMPT": "You are a helpful assistant.",
        "ALLOWED_SENDERS": "*",
        "ALLOWED_ADMINS": "+15550000000",
    }


def test_write_env_preserves_unmanaged_settings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    existing = {
        "OLLAMA_MODEL": "old-model",
        "WEBUI_TOKEN": "keep-this-secret",
        "WEBUI_PORT": "9000",
        "STT_URL": "",
        "TTS_URL": "http://tts:8091",
        "OLLAMA_TEMPERATURE": "0.2",
        "FUTURE_SETTING": "preserved",
    }

    setup_helper.write_env(
        _values(), "http://host.docker.internal:11434", existing=existing
    )
    env = setup_helper.read_env(".env")

    assert env["OLLAMA_MODEL"] == "gemma4:latest"
    assert env["OLLAMA_URL"] == "http://host.docker.internal:11434"
    assert env["WEBUI_TOKEN"] == "keep-this-secret"
    assert env["WEBUI_PORT"] == "9000"
    assert env["STT_URL"] == ""
    assert env["TTS_URL"] == "http://tts:8091"
    assert env["OLLAMA_TEMPERATURE"] == "0.2"
    assert env["FUTURE_SETTING"] == "preserved"
    assert (tmp_path / ".env").stat().st_mode & 0o777 == 0o600


def test_voice_profile_args_requires_both_urls():
    assert setup_helper.voice_profile_args({}, environ={}) == []
    assert setup_helper.voice_profile_args(
        {"STT_URL": "http://stt:8090"}, environ={}
    ) == []
    assert setup_helper.voice_profile_args(
        {"STT_URL": "http://stt:8090", "TTS_URL": "http://tts:8091"}, environ={}
    ) == ["--profile", "voice"]
    # Shell environment takes precedence, matching Docker Compose.
    assert setup_helper.voice_profile_args(
        {"STT_URL": "", "TTS_URL": ""},
        environ={"STT_URL": "http://stt:8090", "TTS_URL": "http://tts:8091"},
    ) == ["--profile", "voice"]


def test_write_env_works_without_existing_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    setup_helper.write_env(_values(), "http://ollama:11434")
    env = setup_helper.read_env(".env")
    assert env["SIGNAL_PHONE_NUMBER"] == "+15551234567"
    assert env["OLLAMA_URL"] == "http://ollama:11434"
    assert (tmp_path / ".env").stat().st_mode & 0o777 == 0o600
