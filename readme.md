# 🤖 Ollama Signal Bot

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Docker](https://img.shields.io/badge/Docker-2496ED.svg?logo=docker&logoColor=white)](https://docs.docker.com/get-docker/)
[![CI](https://github.com/kasp0r/ollama-signal-bot/actions/workflows/ci.yml/badge.svg)](https://github.com/kasp0r/ollama-signal-bot/actions/workflows/ci.yml)

A self-hosted Signal bot that forwards your messages to a local [Ollama](https://ollama.com) model and replies with AI-generated answers — privately. No cloud APIs, no subscriptions, and no data leaves your network. Built on [signal-cli-rest-api](https://github.com/bbernhard/signal-cli-rest-api) and containerized with Docker.

<p align="center">
  <img src="./asset/screenshot.jpeg" width="270" alt="Ollama Signal Bot replying from an Android phone">
</p>

> [!TIP]
> Use a **separate phone number** dedicated to the bot, so your personal Signal account stays untouched.

> [!IMPORTANT]
> **Attribution:** This project is built on [signal-cli-rest-api](https://github.com/bbernhard/signal-cli-rest-api) (GPL-3.0) and [Ollama](https://ollama.com) (MIT). See [NOTICE](NOTICE) for full license details.

## Table of contents

- [Features](#features)
- [Setup](#setup)
- [Dedicated Signal number](#dedicated-signal-number)
- [Configuration](#configuration)
- [Managing the bot](#managing-the-bot)
- [Web UI](#web-ui)
- [Bot commands](#bot-commands)
- [How it works](#how-it-works)
- [Privacy](#privacy)
- [Security](#security)
- [Troubleshooting](#troubleshooting)
- [Attribution & license](#attribution--license)
- [Alternative projects](#alternative-projects)

## Features

- 💬 **Conversational AI** — chat with any Ollama model from Signal
- 🎤 **Voice notes** — send a voice note, get a spoken reply (local Whisper + Piper)
- 🧠 **Conversation memory** — per-user history with configurable depth
- 🔄 **Model switching** — change models on the fly via slash commands
- 📊 **Telemetry mode** — token counts, speed, and timing per response
- 🔒 **Sender allowlist** — restrict access to specific numbers
- 📡 **Auto-detection** — finds available Ollama models at startup
- 🖥️ **Web UI** — configure the bot at runtime from a browser

## Setup

### Prerequisites

- [Docker](https://docs.docker.com/get-docker/) + Docker Compose
- A **Signal number** to use for the bot (a dedicated one is recommended — see [Dedicated Signal number](#dedicated-signal-number))
- [Ollama](https://ollama.com) — optional; the bot can run a bundled one instead
- Python 3.10+ — only needed if you use the `setup.py` helper (not required for the web UI path)

### 1. Clone the repository

```bash
git clone https://github.com/kasp0r/ollama-signal-bot.git
cd ollama-signal-bot
```

### 2. Configure (optional)

Most settings have sensible defaults and can be changed later in the web UI.
To set any upfront, copy the example env file and edit it:

```bash
cp .env.example .env
```

See [Configuration](#configuration) for the available variables.

### 3. Start the stack

```bash
docker compose up -d
```

This starts `signal-api` and the bot. If you don't have Ollama installed, add
`--profile ollama` to also start a bundled one:

```bash
docker compose up -d --profile ollama
```

### 4. Open the web UI

The bot generates an access token and prints it to the logs:

```bash
docker compose logs ollama-signal-bot | grep "Web UI token"
```

Open **http://127.0.0.1:8000** in your browser and enter that token when prompted.

### 5. Link your Signal account

In the web UI's **Overview** tab, scan the QR code with the Signal app on the
bot's number (**Settings → Linked Devices → +**). The bot auto-detects the
number and starts polling for messages.

### 6. Configure the bot

In the **Settings** tab, pick a model, set the system prompt, adjust the
temperature and generation parameters, and manage the sender/admin allowlists.
Changes apply immediately and persist across restarts.

### 7. Test it

Send a message to the bot's number from another Signal account. You should get
an AI reply, and the **Overview** tab will show the activity.

### Alternative: `python setup.py`

Prefer a one-command, interactive setup? It detects Ollama, writes `.env`,
builds the containers, and walks you through the QR link:

```bash
python setup.py
```

<p align="center">
  <img src="./asset/demo.gif" width="360" alt="Animated demo of the Ollama Signal Bot">
</p>

**[📹 Watch the full demo video](./asset/ollama-signal-bot-demo-android.mp4)**

## Dedicated Signal number

The bot runs as a *linked device* on its own number (like Signal Desktop), so your personal account stays on your phone.

1. **Get a second number** — a second SIM/eSIM, or a VoIP number that can receive SMS once for initial registration.
2. **Install Signal on that number** — e.g. a spare device, or a cloned app on Android via [App Cloner](https://appcloner.app/).
3. **Link the bot** — open the web UI (`http://127.0.0.1:8000`) and scan the QR code with the cloned app: **Settings → Linked Devices → +**. (Or run `python setup.py`, which does the same.)

The app remains the primary device; the bot is linked to it and must stay installed.

## Configuration

Most configuration is done in the **web UI** (Settings tab) and persists across restarts. For initial defaults, copy `.env.example` to `.env` and edit it:

| Variable | Required | Default | Description |
|---|---|---|---|
| `SIGNAL_PHONE_NUMBER` | No | auto-detect | The bot's Signal number (auto-detected after linking) |
| `OLLAMA_URL` | No | `http://ollama:11434` | Ollama URL (see below) |
| `OLLAMA_MODEL` | No | auto-detect | Model name (e.g. `gemma4:latest`) |
| `OLLAMA_TEMPERATURE` | No | `0.7` | Sampling temperature (0.0-2.0) |
| `SYSTEM_PROMPT` | No | `You are a helpful assistant.` | System prompt for every reply |
| `ALLOWED_SENDERS` | No | `*` | `*` = everyone, or comma-separated numbers |
| `ALLOWED_ADMINS` | No | `*` | Who can run admin commands (`*` = everyone, or numbers) |
| `WEBUI_TOKEN` | No | random | Secret required to use the web UI (empty = auto-generate and print to logs) |
| `WEBUI_PORT` | No | `8000` | Host port for the web UI |
| `LOG_FORMAT` | No | `text` | `text` or `json` (structured logs with message IDs) |
| `STT_URL` | No | empty | Whisper service URL; set with `TTS_URL` to enable voice |
| `TTS_URL` | No | empty | Piper service URL; set with `STT_URL` to enable voice |
| `MESSAGE_WORKERS` | No | `4` | Concurrent message workers; each sender remains ordered |
| `MESSAGE_QUEUE_SIZE` | No | `100` | Maximum queued messages before busy responses are sent |
| `MAX_AUDIO_BYTES` | No | `26214400` | Maximum downloaded/decoded voice-note size (25 MiB) |
| `MAX_AUDIO_SECONDS` | No | `120` | Transcription duration cap requested by the bot and defaulted by STT |
| `MAX_AUDIO_SECONDS_LIMIT` | No | `300` | Hard server-side STT cap; callers cannot bypass it |
| `MAX_WAV_BYTES` | No | `268435456` | Emergency cap for decoded WAV output (256 MiB) |
| `MAX_CONCURRENT_TRANSCRIPTIONS` | No | `2` | Maximum concurrent STT conversions/transcriptions |
| `TRANSCRIPTION_QUEUE_TIMEOUT_SECONDS` | No | `30` | Maximum wait for an STT worker slot |
| `PIPER_TIMEOUT_SECONDS` | No | `120` | Maximum time for one Piper synthesis |
| `MAX_TTS_AUDIO_BYTES` | No | `52428800` | Maximum generated PCM audio per synthesis (50 MiB, TTS service) |
| `MAX_TTS_WAV_BYTES` | No | `78643200` | Maximum decoded WAV accepted from TTS (75 MiB, bot) |
| `MAX_TTS_RESPONSE_BYTES` | No | `105906176` | Maximum base64 TTS HTTP response body (101 MiB) |
| `MAX_STT_RESPONSE_BYTES` | No | `65536` | Maximum STT JSON response body (64 KiB) |
| `MAX_DEPENDENCY_RESPONSE_BYTES` | No | `8388608` | Maximum dependency/health response body (8 MiB) |
| `MAX_CONCURRENT_SYNTHESIS` | No | `2` | Maximum simultaneous Piper processes |
| `MAX_TTS_CACHE_BYTES` | No | `268435456` | Maximum persistent TTS cache size (256 MiB, LRU-pruned) |

### Ollama: Docker or your own?

By default the bot uses a **bundled Ollama** (`http://ollama:11434`) — nothing to install. Pull models into it with:

```bash
docker compose --profile ollama exec ollama ollama pull gemma4:latest
```

If you already run Ollama, `setup.py` detects it and switches to `http://host.docker.internal:11434` automatically (this works on Linux, macOS, and Windows). You then manage models with your normal `ollama pull` command.

> **GPU:** the bundled Ollama runs on CPU by default. To use your NVIDIA GPU, uncomment the `deploy` block in `docker-compose.yml`.

## Managing the bot

```bash
docker compose logs -f ollama-signal-bot   # follow logs
docker compose restart ollama-signal-bot    # restart the bot
docker compose down                         # stop (add --profile ollama to stop bundled Ollama too)
git pull && docker compose build && docker compose up -d   # update to the latest code
```

`docker compose ps` shows a health status for the bot (healthy/unhealthy).

These commands are also available as `make` shortcuts — run `make` to list them all: `make up`, `make down`, `make logs`, `make restart`, `make test`, `make model-pull MODEL=...`, and more.

## Web UI

The bot serves a web UI for configuration and monitoring. Open it at:

```
http://127.0.0.1:8000
```

It shows the status of the bot and its dependencies (signal-api, Ollama, and
the linked Signal account), lets you **link the account on first run** by
scanning the QR code, and lets you change the model, temperature, system
prompt, history limit, and allowlists — changes apply immediately and persist
across restarts (stored in the `bot-data` volume).

By default the UI is bound to `127.0.0.1` (localhost only). A random access
token is generated at startup and printed to the logs (`docker compose logs
ollama-signal-bot`). To use a fixed token instead, set `WEBUI_TOKEN` in `.env`.
The token is logged only when it is first generated; after that it is read
from the persistent `webui-token` file without being printed again.

The **Conversations** tab is paginated. Statistics distinguish messages
currently retained by the history limit from all-time messages; token totals
are persisted in SQLite. Per-user `/verbose` and `/voice` preferences also
survive restarts.

### Observability

- `GET /healthz` — public liveness probe.
- `GET /readyz` — public readiness probe (Signal API, Ollama, account, model).
- `GET /api/metrics` — authenticated counters, gauges, and latency histograms
  (queue depth, message latency, STT/TTS failures, model errors, cache size).
- Set `LOG_FORMAT=json` for structured logs with per-message correlation IDs.

Model availability is revalidated after failures; the current model and any
recovery error are shown in the Web UI.

## Bot commands

Send any of these to the bot's number (one-to-one chats only — group messages are ignored):

| Command | Description |
|---|---|
| `/help` | Show all commands |
| `/heartbeat` | Uptime, service status, and stats |
| `/version` | Ollama server version |
| `/list` | List available models |
| `/model` / `/model <name>` | Show / switch the active model |
| `/ps` | List running models |
| `/show <name>` | Model details |
| `/reset` | Clear your conversation history |
| `/history` | Conversation stats |
| `/recent` / `/recent <n>` | Show recent conversation messages |
| `/maxhistory` / `/maxhistory <n>` | Show / set memory limit (pairs) |
| `/verbose` | Toggle response telemetry |
| `/voice` | Show voice mode |
| `/voice <echo\|off\|always>` | Set voice mode (default: echo) |
| `/config` | Show current settings |

> **Admin-only:** `/model <name>`, `/maxhistory <n>`, and `/config` require the sender to be in `ALLOWED_ADMINS`.

With `/verbose` enabled, each reply includes telemetry:

```
─── Telemetry ───
  Model: gemma4:latest
  Input tokens: 142 (0.35s | 405.7 t/s)
  Output tokens: 87 (1.24s | 70.2 t/s)
  Model load: 0.02s
  Total time: 1.61s
```

## How it works

```
Signal app  ⇄  signal-cli-rest-api  ⇄  bot  ⇄  Ollama
 (phone)        (Docker · decrypts)   (Docker)  (LLM)
```

1. A message arrives via Signal's end-to-end encryption and is **decrypted locally** by signal-cli-rest-api using your linked device's keys.
2. The bot polls the REST API (`http://localhost:18080`) for new messages.
3. It sends the message (plus conversation history) to Ollama and returns the reply.

Incoming messages enter a bounded queue with a fixed worker pool. Different
senders can be processed concurrently, while per-sender locks preserve message
order and prevent conversation-history races. If the queue is full, the sender
receives a busy response rather than causing unbounded memory growth.

## Voice notes

The bot can **transcribe incoming voice notes** and **reply with spoken audio**,
entirely on your own machine — no cloud APIs. It uses two local services:

- **STT** — [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (transcription)
- **TTS** — [Piper](https://github.com/rhasspy/piper) (speech synthesis)

Both are bundled in Docker Compose under the `voice` profile. To enable voice,
set these in `.env` and start the profile:

```bash
STT_URL=http://stt:8090
TTS_URL=http://tts:8091
```

```bash
docker compose --profile voice up -d
```

Leave both URLs empty for a text-only bot (the default).

### How it works

```
Signal voice note → STT (Whisper) → transcript → Ollama → reply text
                  → TTS (Piper) → audio attachment → Signal
```

By default the bot **echoes the modality**: a voice note gets a voice-note
reply, a text message gets a text reply. Each user can change this with the
`/voice` command:

| Mode | Behavior |
|---|---|
| `/voice echo` | *(default)* voice note → voice note, text → text |
| `/voice off` | always reply with text |
| `/voice always` | always reply with a voice note, even to text |

Voice turns are stored as their **transcript** in conversation history, so
follow-up text messages can reference what was said.

### Keeping voice replies natural

- On voice turns the model is nudged to reply **briefly (1–3 sentences)**, and
  spoken output is capped (`MAX_SPOKEN_CHARS`, default 800) so a long answer
  never becomes a minutes-long voice note.
- Replies are **synthesized sentence-by-sentence** and sent as they become
  ready, so the first audio arrives quickly. The full text answer is included
  as the message caption, so you can read it without replaying audio.
- The `stt` and `tts` services expose `/health` endpoints, have Compose
  healthchecks, and appear in the web UI's dependency status.
- Spoken replies are **cached** (keyed by text + language), so repeated phrases
  aren't re-synthesized.
- The TTS voice follows Whisper's **detected language** (English by default;
  extend `VOICE_BY_LANGUAGE` in `tts/server.py` and add voice models to support
  more languages).
- Voice notes longer than **120 seconds** (`MAX_AUDIO_SECONDS`) are rejected.
  The bot sends this limit with each request, and the STT service enforces it
  even if a direct caller omits it. `MAX_AUDIO_SECONDS_LIMIT` sets the
  absolute server-side maximum; ffmpeg also stops decoding at that boundary.
- Audio downloads and STT input are capped by `MAX_AUDIO_BYTES`; oversized audio
  is rejected before base64 transcription work.
- TTS results are cached atomically and pruned least-recently-used when
  `MAX_TTS_CACHE_BYTES` is exceeded.
- Piper synthesis has configurable time and output limits
  (`PIPER_TIMEOUT_SECONDS`, `MAX_TTS_AUDIO_BYTES`). Output is bounded while
  Piper runs, and `MAX_CONCURRENT_SYNTHESIS` limits simultaneous processes.
- You can change the STT/TTS service URLs in the web UI **Settings** tab.

### Performance & configuration

- Transcription runs on **CPU by default** (~2–5s for a short note with the
  `small` model). For faster results, uncomment the NVIDIA `deploy` block for
  the `stt` service in `docker-compose.yml`.
- `WHISPER_MODEL` selects the model size (`tiny`/`base`/`small`/`medium`/`large-v3`);
  `small` is the default balance of speed and accuracy.
- The default Piper voice is `en_US-lessac-medium`; swap it in `tts/Dockerfile`.

> **Note:** This is *asynchronous* voice-note interaction, not a live phone call.
> Signal calls use a separate real-time protocol that this stack does not support.

## Privacy

- Messages are decrypted on your machine only; plaintext travels over the **local Docker network** and never touches the internet.
- **Conversation history is stored in a local SQLite database** (`history.db` in the `bot-data` volume) — it persists across restarts but stays on your machine.
- The only persisted data is your Signal device keys (`signal-cli-data` volume), the conversation history, and the Ollama model files.

## Security

- **Localhost-only ports** — the Signal API and Ollama bind to `127.0.0.1`, so they're not exposed to your LAN.
- **Sender allowlist** (`ALLOWED_SENDERS`) — controls who can message the bot.
- **Admin allowlist** (`ALLOWED_ADMINS`) — controls who can change models, limits, and view config.
- **Rate limiting** — 10 messages per minute per sender; unauthorized senders receive at most one denial per window.
- **Message length caps** — prompts and responses are truncated to avoid abuse.
- **Bounded internal responses** — STT/TTS and dependency responses have size limits, and TTS audio is validated as a mono 16-bit WAV before use.
- **Least-privilege containers** — bot, STT, and TTS run as non-root users with read-only root filesystems, dropped capabilities, and `no-new-privileges`.
- **Pinned, audited builds** — Python base images and dependencies are pinned; CI builds all images and runs `pip-audit`.

## Troubleshooting

| Problem | Fix |
|---|---|
| Bot can't reach Ollama | Check `OLLAMA_URL` in `.env`. Use `host.docker.internal:11434` (host Ollama) or `http://ollama:11434` (bundled). |
| `Receive failed (account not registered?)` | Re-run `python setup.py` and complete the QR linking; ensure the cloned Signal app is still installed. |
| `No model is currently loaded` | Pull a model: `ollama pull gemma4:latest` (or `docker compose --profile ollama exec ollama ollama pull ...`). |
| Port 18080 in use | Change the host port in `docker-compose.yml` (e.g. `"19080:8080"`), then set `SIGNAL_API_URL=http://localhost:19080` when linking. |
| Messages not received | `docker compose logs -f ollama-signal-bot` and check `http://localhost:18080/v1/about`. |

## Attribution & license

- [signal-cli-rest-api](https://github.com/bbernhard/signal-cli-rest-api) — **GPL-3.0**
- [Ollama](https://ollama.com) — **MIT**
- Python dependencies (`httpx`, `python-dotenv`) — **BSD-3-Clause**

See [NOTICE](NOTICE) for full details. This project itself is licensed under the [MIT License](LICENSE).

## Alternative projects

| Project | Highlights |
|---|---|
| [Signallama](https://github.com/aljazceru/signallama) | Simple dedicated Signal ↔ Ollama chat |
| [uoltz](https://github.com/maciejjedrzejczyk/uoltz) | Local-first bot with skills & voice |
| [Signal-to-Ollama Bridge](https://github.com/asynchronous-x/signal-to-ollama-bridge) | Minimal Express.js bridge |
| [Clawdbot/OpenClaw](https://github.com/OpenClaw) | Multi-platform framework |
| [Signal Bot Crawly](https://github.com/hajekad/signal-bot-crawly) | Rust, groups & summarization |

See [CHANGELOG.md](CHANGELOG.md) for a full history of changes.
