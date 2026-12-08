# Manual Testing — Voice Note Interaction

> Branch: `feature/voice-interaction`
> Scope: voice-note ↔ voice-note. Live calls are **not** supported.

This guide walks through testing the voice feature end-to-end against a real
Signal account. It assumes Docker + Docker Compose are installed.

## 1. Prepare configuration

```bash
cp .env.example .env
```

Defaults are fine for testing except that voice must be enabled explicitly.
Set these in `.env`:

```bash
STT_URL=http://stt:8090
TTS_URL=http://tts:8091
```

| Variable | Value | Meaning |
|---|---|---|
| `STT_URL` | `http://stt:8090` | Whisper transcription service (empty = voice disabled) |
| `TTS_URL` | `http://tts:8091` | Piper speech service (empty = voice disabled) |
| `WHISPER_MODEL` | `small` | Whisper model size |

## 2. Start the stack

```bash
docker compose --profile voice --profile ollama up -d
```

- `--profile voice` starts the `stt` + `tts` services.
- `--profile ollama` starts a bundled Ollama (omit if you run your own).

**First start downloads the Whisper model** — the `stt` container can take
1–2 minutes before it's healthy. Watch progress:

```bash
docker compose logs -f stt
docker ps   # wait for ollama-signal-stt = (healthy)
```

## 3. Link the Signal account

```bash
docker compose logs ollama-signal-bot | grep "Web UI token"
```

Open **http://127.0.0.1:8000**, enter the token, and in the **Overview** tab
scan the QR code with the Signal app on the bot's number
(**Settings → Linked Devices → +**).

## 4. Pull a model

```bash
docker compose --profile ollama exec ollama ollama pull gemma4:latest
```

## 5. Test checklist

Send messages to the bot's number from another Signal account (one-to-one chat).

### Core behavior

| # | Action | Expected |
|---|---|---|
| 1 | Send a **text** message | Text reply (unchanged behavior) |
| 2 | Send a **voice note** | **Voice-note reply** + the answer text as caption |
| 3 | `/voice off`, then send a voice note | **Text** reply |
| 4 | `/voice always`, then send a **text** message | **Voice-note** reply |
| 5 | `/voice echo`, then send a voice note | Voice-note reply (back to default) |
| 6 | `/voice` (no args) | Shows current mode |
| 7 | `/help` | Lists `/voice` |
| 8 | `/config` (admin) | Shows `Voice (you): ...` |

### Voice quality / limits

| # | Action | Expected |
|---|---|---|
| 9 | Voice note with a multi-part question | Concise spoken answer (1–3 sentences); full text in caption |
| 10 | Voice note longer than **120s** | "too long" rejection, no LLM call |
| 11 | Silent / unintelligible voice note | "couldn't understand" message |
| 12 | Repeat the same voice note twice | 2nd reply is faster (TTS cache) |
| 13 | Voice note in a non-English language | Transcribed correctly; spoken reply uses English voice (default fallback) |

### Transport (the part not covered by unit/smoke tests)

| # | Action | Expected |
|---|---|---|
| 14 | Any voice note | Bot **downloads** the attachment (check logs for transcription, no download errors) |
| 15 | Any voice reply | Audio arrives as a **playable voice note** in Signal (`base64_attachments` send) |

### Web UI

| # | Action | Expected |
|---|---|---|
| 16 | Overview tab | STT + TTS status rows appear (green when healthy) |
| 17 | Settings tab | STT URL / TTS URL fields present; edit + Save persists across restart |

## 6. Automated integration tests

The default suite includes an end-to-end voice pipeline test that uses real
ffmpeg and the actual STT/TTS HTTP service code (model inference is stubbed):

```bash
pytest -q
```

To exercise the real Piper and Whisper models, start the voice profile and run
the optional model test:

```bash
docker compose --profile voice up -d stt tts
RUN_REAL_MODEL_TESTS=1 \
STT_URL=http://127.0.0.1:8090 \
TTS_URL=http://127.0.0.1:8091 \
pytest -q tests/test_real_models.py
```

## 7. Useful debugging commands

```bash
# Follow all logs
docker compose --profile voice logs -f

# Just the bot
docker compose logs -f ollama-signal-bot

# Check voice services directly
curl http://127.0.0.1:8090/health   # STT
curl http://127.0.0.1:8091/health   # TTS

# Synthesize a phrase by hand (returns base64 WAV)
curl -s -X POST http://127.0.0.1:8091/synthesize \
  -H "Content-Type: application/json" \
  -d '{"text":"Hello there","language":"en"}'
```

## 8. Known limitations (expected, not bugs)

- **No live calls** — this is asynchronous voice-note interaction only.
- **English voice by default** — non-English audio is transcribed but spoken back
  with the English Piper voice unless more voices are added in `tts/`.
- **CPU transcription latency** — a short note takes ~2–5s with the `small`
  model. Uncomment the NVIDIA `deploy` block for the `stt` service to speed it up.

## 9. Tear down

```bash
docker compose --profile voice --profile ollama down
```

(Add `-v` to also delete the volumes: Signal keys, history DB, TTS cache, models.)
