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
- End-to-end voice pipeline test using real ffmpeg and the actual STT/TTS HTTP
  stacks, plus an opt-in real Piper→Whisper integration test.
- Metrics registry with counters, gauges, and latency histograms; authenticated
  `/api/metrics`, public `/healthz` and `/readyz`, and `LOG_FORMAT=json` with
  per-message correlation IDs.
- Persistent all-time message/token counters and per-user `/verbose` and `/voice`
  preferences in SQLite.
- Paginated conversation statistics in the Web UI.
- Model recovery: configured models are revalidated after failures, model-not-found
  requests are retried once after fallback, and recovery errors appear in status.
- Resource bounds: STT concurrency limits, stale rate-limit cleanup, reclaimed
  sender locks, and an indexed/pruned TTS cache.

### Changed

- Split the bot into focused configuration, history, command, Ollama, Signal
  transport, voice, text, and dispatch modules.
- Added a bounded message queue and worker pool with per-sender ordering and
  concurrent processing for different senders.
- `/model` and `/maxhistory` changes now persist like Web UI configuration.
  Saved empty model/prompt values are honored, and persisted values are validated.
- TTS caching is atomic and LRU-bounded; audio downloads and STT/TTS requests
  have explicit size limits, and Piper has a hard timeout.
- Web UI authentication now accepts bearer tokens only, not query-string tokens.
- Internal STT/TTS/dependency responses are size-bounded and schema-validated;
  attachment IDs are URL-escaped and TTS payloads must be valid mono 16-bit WAV.
- Unauthorized senders now receive at most one access-denied reply per rate-limit
  window; internal exception details are no longer exposed to users.
- Dependency health checks run concurrently and Signal polling uses exponential
  backoff after failures.
- Bot, STT, and TTS containers now run as non-root users with read-only root
  filesystems, dropped capabilities, and `no-new-privileges`. Builds pin Python
  images and dependencies, Piper uses `TARGETARCH`, and CI builds/audits images.
- Web UI responses now include anti-framing, CSP, no-sniff, referrer, and
  no-store headers; generated token files are mode `0600`.

### Fixed

- Made the Web UI login page reachable before authentication while keeping all
  API endpoints protected.
- Persisted explicitly empty STT/TTS URLs and included voice URLs in config resets.
- Added a text fallback when Signal rejects a generated voice-note attachment.
- Prevented installation resets from deleting local data when account unlinking fails.
- Preserved existing environment settings when re-running `setup.py`, and made
  model-pull failures stop setup instead of reporting success.
- Added Piper ARM64 binary selection and validation for malformed Web API payloads.
- STT now enforces a server-side default/hard audio-duration limit even when
  callers omit `max_duration`; ffmpeg decoding is duration- and size-bounded.
- TTS now limits Piper output while the process is running, bounds concurrent
  synthesis, and applies Compose memory/PID limits.
- Runtime configuration now validates types before coercion, rejects malformed
  URLs and null allowlists, and applies valid persisted fields independently.
- Fixed Web UI authentication returning HTTP 500 for non-ASCII bearer tokens.
- TTS health now reports unavailable if the Piper binary or voice model is missing.
- Fixed configuration reset leaving the bot without a model until restart; resets
  now re-run model detection. Lowering history limits now trims memory and SQLite.
- Fixed existing Web UI token files retaining permissive permissions, and `.env`
  files written by setup now use mode `0600`.
- Rejected invalid/non-finite `OLLAMA_TEMPERATURE` environment values.
- Capped voice-note captions to Signal's message-size limit and validated cached
  WAVs before reuse, removing corrupt cache entries.
- Made Ollama model discovery/validation robust to malformed responses and
  untagged `name:latest` aliases; configured models are validated at startup.
- Prevented queued messages from repopulating history during installation resets.
- Made voice explicitly opt-in: empty `STT_URL`/`TTS_URL` now survives Compose
  interpolation, and `setup.py` includes the voice profile when configured.
- Fixed model discovery for untagged `name:latest` aliases and malformed Ollama
  responses; configured models are now validated without duplicate API calls.
- Prevented queued messages from repopulating history during installation resets,
  and made model auto-detection retry when a model becomes unavailable.
- Aligned bot/STT audio-duration caps and handled the STT `too_long` flag even
  when the reported duration is zero.
- Fixed malformed sender/content-type values and Unicode Web UI request errors.
- Fixed the Signal "stop typing" request: httpx's `delete()` does not accept a
  JSON body, so it now uses `request("DELETE", ...)`; previously the indicator
  was left active.
- Fixed `setup.py` not starting the voice profile when STT/TTS URLs were set in
  the shell environment rather than `.env`.
- Prevented clearing one conversation from being undone by an in-flight Ollama
  reply; late responses are delivered but no longer recreate cleared history.
- Rejected non-finite, negative, and fractional Ollama token metrics, and isolated
  malformed persisted counters so valid usage metadata still loads.
- Custom Piper voices now use the sample rate from their `.onnx.json` config
  instead of always being labelled as 22.05 kHz audio.
- Bounded Signal receive and Ollama JSON response bodies while retaining bounded
  HTTP error bodies for model-not-found recovery.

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
