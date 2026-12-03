# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Voice-note interaction: transcribe incoming Signal voice notes with a local
  faster-whisper STT service and reply with spoken audio via a local Piper TTS
  service. Modality is echoed by default (voice → voice, text → text).
- `/voice` command (`echo`/`off`/`always`) to control per-user voice replies.
- Voice replies are kept concise: a short-answer system-prompt nudge on voice
  turns, a spoken-length cap (`MAX_SPOKEN_CHARS`), and sentence-level streaming
  so the first audio reaches the user quickly (the full answer is the caption).
- `stt` and `tts` healthchecks in Compose and STT/TTS status in `check_dependencies()`.
- Web UI voice settings (STT/TTS URLs) and STT/TTS status indicators on the overview.
- TTS response caching (keyed by text + language) to avoid re-synthesizing repeats.
- Language-aware TTS voice selection (Whisper's detected language → Piper voice).
- Voice notes longer than `MAX_AUDIO_SECONDS` (120s) are rejected with a friendly message.
- `stt/` and `tts/` Docker services (bundled under the `voice` Compose profile),
  with optional NVIDIA GPU acceleration for transcription.
- `STT_URL`, `TTS_URL`, and `WHISPER_MODEL` configuration.
- `PLAN.md` documenting the voice feature design (live calls explicitly out of scope).
- Tests for attachment detection, transcript routing, `/voice`, and voice send.

## [0.0.2] - 2026-10-25

### Added

- One-command installer (`python setup.py`) — replaces the previous multi-step
  setup with an interactive, standard-library-only script.
- Bundled Ollama via Docker Compose profiles, with automatic detection of an
  existing host Ollama (`host.docker.internal`).
- `/recent [n]` and `/config` slash commands.
- Automated test suite and GitHub Actions CI.
- Animated demo GIF and Open Graph social-preview image.
- Ollama generation options (`num_predict` limit and configurable `temperature`).
- Docker healthcheck for the bot container.
- `Makefile` with `make` shortcuts for common tasks.
- Web UI for runtime configuration and monitoring: dependency status (signal-api, Ollama, account), first-run QR linking, persisted config with optional token auth.
- Phone-number auto-detection (`SIGNAL_PHONE_NUMBER` is now optional).
- SQLite-persisted conversation history (`history.db` in the `bot-data` volume).
- Web UI stats panel, per-user conversation reset, model pull, model sizes in the dropdown, and dark mode.

### Changed

- Bound the Signal API and Ollama to `127.0.0.1` (previously exposed on all
  interfaces).
- Run the bot container as a non-root user (`appuser`).
- Pinned `ollama` to `0.40.11` and upgraded `signal-cli-rest-api` to `0.101`.
- Rewrote the README with badges, table of contents, attribution, and a
  troubleshooting table.
- Graceful shutdown on SIGINT/SIGTERM.
- Ignore group messages (one-to-one chat only).

### Security

- Added `ALLOWED_ADMINS` to gate privileged commands (`/model <name>`,
  `/maxhistory <n>`, `/config`).
- Added per-sender rate limiting (10 messages/minute).
- Added message length caps for prompts and responses.

### Fixed

- Fixed dead-code image handler in `format_for_signal` — image markdown was
  mangled because links were stripped before images.

### Removed

- `run.sh`, `run.ps1`, and `signal-setup.py` (superseded by `setup.py`).

## [0.0.1] - 2026-04-12

### Added

- Initial release: a Signal bot that forwards messages to a local Ollama model
  and returns AI-generated replies, with per-user conversation memory, model
  switching, a sender allowlist, and telemetry mode.
