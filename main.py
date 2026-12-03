"""
Signal Bot for Ollama Integration
Uses signal-cli-rest-api to send/receive Signal messages.
Forwards messages to an Ollama server for AI-powered responses.
Supports conversation memory and slash commands.
"""

import asyncio
import base64
import hashlib
import json
import logging
import os
import re
import secrets
import signal
import sqlite3
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone

import httpx
from dotenv import load_dotenv

import webui

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# Maximum conversation history per user (number of message pairs)
MAX_HISTORY = 50
START_TIME = datetime.now(timezone.utc)

# Security limits
MAX_INPUT_LENGTH = 4000       # max chars of a user message sent to Ollama
MAX_OUTPUT_LENGTH = 4000      # max chars of a model response returned to Signal
MAX_OUTPUT_TOKENS = 1024      # Ollama num_predict (max generated tokens)
DEFAULT_TEMPERATURE = 0.7     # Ollama sampling temperature
DEFAULT_TOP_P = 0.9           # Ollama nucleus sampling
DEFAULT_TOP_K = 40            # Ollama top-k sampling
RATE_LIMIT_MESSAGES = 10      # max messages per sender within the window
RATE_LIMIT_WINDOW_SECONDS = 60
HEARTBEAT_FILE = "/tmp/ollama-signal-bot.heartbeat"
CONFIG_FILE = "/app/data/config.json"
HISTORY_DB_FILE = "/app/data/history.db"

# Voice interaction (STT/TTS). Empty URLs mean voice is disabled.
DEFAULT_STT_URL = os.getenv("STT_URL", "")
DEFAULT_TTS_URL = os.getenv("TTS_URL", "")
AUDIO_CONTENT_TYPE_PREFIX = "audio/"          # Signal voice notes (ogg/opus, m4a/aac, ...)
MAX_AUDIO_SECONDS = 120                       # cap transcription work per voice note
MAX_SPOKEN_CHARS = 800                        # cap spoken reply length (voice notes should be concise)
# Audio content types we attempt to transcribe (Signal uses ogg/opus or m4a/aac).
SUPPORTED_AUDIO_TYPES = {
    "audio/ogg", "audio/opus", "audio/mpeg", "audio/mp4", "audio/aac",
    "audio/m4a", "audio/x-m4a", "audio/wav", "audio/x-wav", "audio/amr",
}
WEBUI_TOKEN_FILE = "/app/data/webui-token"
WEBUI_PORT = 8000  # internal web UI port (host mapping set in docker-compose.yml)


def _touch_heartbeat() -> None:
    """Update the heartbeat file's mtime to signal the bot is still alive."""
    try:
        with open(HEARTBEAT_FILE, "w") as f:
            f.write(".")
    except OSError:
        pass


def _resolve_webui_token() -> str:
    """Return the web UI token, auto-generating one if none is configured.

    If WEBUI_TOKEN is set, it is used as-is (and not logged). Otherwise a
    random token is generated once, persisted to the data volume so it survives
    restarts, and logged so the user can find it in `docker logs`.
    """
    token = os.getenv("WEBUI_TOKEN", "")
    if token:
        return token

    try:
        with open(WEBUI_TOKEN_FILE, encoding="utf-8") as f:
            token = f.read().strip()
    except FileNotFoundError:
        token = ""

    if not token:
        token = secrets.token_urlsafe(32)
        try:
            os.makedirs(os.path.dirname(WEBUI_TOKEN_FILE), exist_ok=True)
            with open(WEBUI_TOKEN_FILE, "w", encoding="utf-8") as f:
                f.write(token)
        except OSError as exc:
            logger.warning(f"Could not persist web UI token: {exc}")

    logger.info(f"Web UI token: {token}")
    return token

def format_for_signal(text: str) -> str:
    """
    Convert Markdown-formatted text to clean plain text for Signal.
    Signal only supports plain text — no bold, italic, or HTML.
    """
    # Remove code block fences (```language ... ```)
    text = re.sub(r"```\w*\n?", "", text)

    # Inline code: `code` → code
    text = re.sub(r"`([^`]+)`", r"\1", text)

    # Bold + italic: ***text*** or ___text___
    text = re.sub(r"\*{3}(.+?)\*{3}", r"\1", text)
    text = re.sub(r"_{3}(.+?)_{3}", r"\1", text)

    # Bold: **text** or __text__
    text = re.sub(r"\*{2}(.+?)\*{2}", r"\1", text)
    text = re.sub(r"_{2}(.+?)_{2}", r"\1", text)

    # Italic: *text* or _text_ (but not mid-word underscores like snake_case)
    text = re.sub(r"(?<!\w)\*(.+?)\*(?!\w)", r"\1", text)
    text = re.sub(r"(?<!\w)_(.+?)_(?!\w)", r"\1", text)

    # Strikethrough: ~~text~~
    text = re.sub(r"~~(.+?)~~", r"\1", text)

    # Headers: ## Header → HEADER
    text = re.sub(r"^#{1,6}\s+(.+)$", lambda m: m.group(1).upper(), text, flags=re.MULTILINE)

    # Horizontal rules: --- or *** or ___
    text = re.sub(r"^[\s]*([-*_]){3,}\s*$", "─" * 30, text, flags=re.MULTILINE)

    # Unordered lists: - item or * item → • item
    text = re.sub(r"^(\s*)[-*+]\s+", r"\1• ", text, flags=re.MULTILINE)

    # Ordered lists: clean up but keep numbers
    text = re.sub(r"^(\s*)\d+\.\s+", r"\1", text, flags=re.MULTILINE)

    # Images: ![alt](url) → [Image: alt]  (must run before links,
    # otherwise the link pattern consumes [alt](url) and leaves "!alt").
    text = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"[Image: \1]", text)

    # Links: [text](url) → text (url)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", text)

    # Blockquotes: > text → │ text
    text = re.sub(r"^>\s?", "│ ", text, flags=re.MULTILINE)

    # Clean up excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()



def split_sentences(text: str) -> list[str]:
    """Split text into sentences for incremental TTS synthesis.

    Splits on sentence-ending punctuation followed by whitespace, keeping the
    punctuation. Falls back to the whole string if no sentence breaks exist.
    """
    text = text.strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def truncate_spoken(text: str, limit: int = MAX_SPOKEN_CHARS) -> str:
    """Trim text for spoken output to keep voice notes concise.

    Prefers cutting at the last sentence boundary within the limit; otherwise
    hard-truncates at a word boundary and appends an ellipsis.
    """
    if len(text) <= limit:
        return text
    window = text[:limit]
    # Try to end on a complete sentence.
    sentences = split_sentences(window)
    if len(sentences) > 1:
        trimmed = " ".join(sentences[:-1]).strip()
        if trimmed:
            return trimmed
    # Otherwise cut at the last space and add an ellipsis.
    cut = window.rsplit(" ", 1)[0].strip()
    return (cut or window).rstrip() + "…"


class OllamaSignalBot:
    """Signal bot that interfaces with Ollama via signal-cli-rest-api."""

    def __init__(
        self,
        phone_number: str = "",
        signal_api_url: str = "http://signal-api:8080",
        ollama_url: str = "http://ollama:11434",
        ollama_model: str = "gemma4:latest",
        system_prompt: str = "You are a helpful assistant.",
        allowed_senders: str = "*",
        allowed_admins: str = "*",
        temperature: float = DEFAULT_TEMPERATURE,
        num_predict: int = MAX_OUTPUT_TOKENS,
        top_p: float = DEFAULT_TOP_P,
        top_k: int = DEFAULT_TOP_K,
        config_file: str = CONFIG_FILE,
        history_db_file: str = HISTORY_DB_FILE,
        stt_url: str = DEFAULT_STT_URL,
        tts_url: str = DEFAULT_TTS_URL,
    ):
        self.phone_number = phone_number
        self.signal_api_url = signal_api_url.rstrip("/")
        self.ollama_url = ollama_url.rstrip("/")
        self.ollama_model = ollama_model
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.num_predict = num_predict
        self.top_p = top_p
        self.top_k = top_k
        self.client = httpx.AsyncClient(timeout=180.0)
        self.max_history = MAX_HISTORY
        self.config_file = config_file
        self.history_db_file = history_db_file
        self.stt_url = stt_url.rstrip("/") if stt_url else ""
        self.tts_url = tts_url.rstrip("/") if tts_url else ""
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0

        # Sender allowlist: "*" means allow everyone, otherwise a set of phone numbers
        if allowed_senders.strip() == "*" or not allowed_senders.strip():
            self.allowed_senders: set[str] | None = None  # None = allow all
            logger.info("Sender allowlist: OPEN (all senders allowed)")
        else:
            self.allowed_senders = {s.strip() for s in allowed_senders.split(",") if s.strip()}
            logger.info(f"Sender allowlist: {self.allowed_senders}")

        # Admin allowlist: "*" means every allowed sender is an admin,
        # otherwise a subset of phone numbers who may run privileged commands.
        if allowed_admins.strip() == "*" or not allowed_admins.strip():
            self.allowed_admins: set[str] | None = None  # None = everyone is admin
            logger.info("Admin allowlist: OPEN (every sender is an admin)")
        else:
            self.allowed_admins = {s.strip() for s in allowed_admins.split(",") if s.strip()}
            logger.info(f"Admin allowlist: {self.allowed_admins}")

        # Per-user conversation history: { sender: [{"role": ..., "content": ...}, ...] }
        self.conversations: dict[str, list[dict]] = defaultdict(list)
        # Per-user verbose mode (off by default)
        self.verbose_users: set[str] = set()
        # Per-user voice mode: "echo" (reply as voice to voice, default),
        # "off" (always text), or "always" (always reply as voice).
        self.voice_users: dict[str, str] = {}
        # Per-sender message timestamps for rate limiting
        self._message_times: dict[str, list[float]] = defaultdict(list)
        # Last received message (for status/monitoring)
        self.last_message_at: datetime | None = None
        self.last_message_sender: str | None = None

        self._init_db()

        # Snapshot of the initial (env/default) config, for "reset to defaults".
        self._initial_config = {
            "ollama_model": self.ollama_model,
            "signal_api_url": self.signal_api_url,
            "ollama_url": self.ollama_url,
            "temperature": self.temperature,
            "num_predict": self.num_predict,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "system_prompt": self.system_prompt,
            "max_history": self.max_history,
            "allowed_senders": self._senders_to_str(self.allowed_senders),
            "allowed_admins": self._senders_to_str(self.allowed_admins),
        }

        logger.info(f"Bot phone number: {phone_number or '(auto-detect)'}")
        logger.info(f"Signal API: {signal_api_url}")
        logger.info(f"Ollama: {ollama_url} (model: {ollama_model})")

    # ── Access control ──────────────────────────────────────────────

    def is_sender_allowed(self, sender: str) -> bool:
        """Check if a sender is allowed to use the bot."""
        if self.allowed_senders is None:
            return True
        return sender in self.allowed_senders

    def is_admin(self, sender: str) -> bool:
        """Check if a sender may run privileged (admin) commands."""
        if self.allowed_admins is None:
            return True
        return sender in self.allowed_admins

    def is_rate_limited(self, sender: str) -> bool:
        """Enforce a per-sender sliding-window rate limit.

        Returns True if the sender should be throttled; otherwise records
        the message and returns False.
        """
        now = time.monotonic()
        recent = [
            t for t in self._message_times[sender]
            if now - t < RATE_LIMIT_WINDOW_SECONDS
        ]
        self._message_times[sender] = recent
        if len(recent) >= RATE_LIMIT_MESSAGES:
            return True
        recent.append(now)
        return False

    # ── Runtime configuration ───────────────────────────────────────

    def _senders_to_str(self, senders) -> str:
        if senders is None:
            return "*"
        return ",".join(sorted(senders))

    def _str_to_senders(self, value):
        value = str(value).strip()
        if value == "*" or not value:
            return None
        return {s.strip() for s in value.split(",") if s.strip()}

    def _apply_config(self, config: dict) -> None:
        """Apply a config dict to in-memory state (no validation/persistence)."""
        if "ollama_model" in config:
            self.ollama_model = str(config["ollama_model"]).strip()
        if "signal_api_url" in config:
            self.signal_api_url = str(config["signal_api_url"]).strip().rstrip("/")
        if "ollama_url" in config:
            self.ollama_url = str(config["ollama_url"]).strip().rstrip("/")
        if "temperature" in config:
            self.temperature = float(config["temperature"])
        if "num_predict" in config:
            self.num_predict = int(config["num_predict"])
        if "top_p" in config:
            self.top_p = float(config["top_p"])
        if "top_k" in config:
            self.top_k = int(config["top_k"])
        if "system_prompt" in config:
            self.system_prompt = str(config["system_prompt"])
        if "max_history" in config:
            self.max_history = int(config["max_history"])
        if "allowed_senders" in config:
            self.allowed_senders = self._str_to_senders(config["allowed_senders"])
        if "allowed_admins" in config:
            self.allowed_admins = self._str_to_senders(config["allowed_admins"])
        if "stt_url" in config:
            self.stt_url = str(config["stt_url"]).strip().rstrip("/")
        if "tts_url" in config:
            self.tts_url = str(config["tts_url"]).strip().rstrip("/")

    def get_runtime_config(self) -> dict:
        """Return the runtime-mutable settings as a JSON-serializable dict."""
        return {
            "ollama_model": self.ollama_model,
            "signal_api_url": self.signal_api_url,
            "ollama_url": self.ollama_url,
            "temperature": self.temperature,
            "num_predict": self.num_predict,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "system_prompt": self.system_prompt,
            "max_history": self.max_history,
            "allowed_senders": self._senders_to_str(self.allowed_senders),
            "allowed_admins": self._senders_to_str(self.allowed_admins),
            "stt_url": self.stt_url,
            "tts_url": self.tts_url,
        }

    def apply_runtime_config(self, config: dict) -> None:
        """Validate, apply, and persist runtime-mutable settings."""
        if "temperature" in config:
            t = float(config["temperature"])
            if not 0.0 <= t <= 2.0:
                raise ValueError("temperature must be between 0.0 and 2.0")
        if "num_predict" in config:
            n = int(config["num_predict"])
            if n < 1:
                raise ValueError("num_predict must be at least 1")
        if "top_p" in config:
            p = float(config["top_p"])
            if not 0.0 < p <= 1.0:
                raise ValueError("top_p must be between 0.0 and 1.0")
        if "top_k" in config:
            k = int(config["top_k"])
            if k < 1:
                raise ValueError("top_k must be at least 1")
        if "max_history" in config:
            n = int(config["max_history"])
            if n < 1:
                raise ValueError("max_history must be at least 1")
        if "signal_api_url" in config:
            url = str(config["signal_api_url"]).strip()
            if not url.startswith(("http://", "https://")):
                raise ValueError("Signal API URL must start with http:// or https://")
        if "ollama_url" in config:
            url = str(config["ollama_url"]).strip()
            if not url.startswith(("http://", "https://")):
                raise ValueError("Ollama URL must start with http:// or https://")
        for key in ("stt_url", "tts_url"):
            if key in config and str(config[key]).strip():
                url = str(config[key]).strip()
                if not url.startswith(("http://", "https://")):
                    raise ValueError(f"{key} must start with http:// or https:// (or be empty)")
        self._apply_config(config)
        self.save_runtime_config()

    def save_runtime_config(self) -> None:
        """Persist the current runtime-mutable settings to disk."""
        try:
            os.makedirs(os.path.dirname(self.config_file), exist_ok=True)
            with open(self.config_file, "w", encoding="utf-8") as f:
                json.dump(self.get_runtime_config(), f, indent=2)
        except OSError as e:
            logger.warning(f"Could not persist runtime config: {e}")

    def load_runtime_config(self) -> None:
        """Load persisted runtime settings, overriding env defaults."""
        try:
            with open(self.config_file, encoding="utf-8") as f:
                data = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return
        if not isinstance(data, dict):
            return
        # Skip blank string values so a stale/empty config can't wipe env defaults.
        data = {k: v for k, v in data.items() if not (isinstance(v, str) and not v.strip())}
        try:
            self._apply_config(data)
        except (ValueError, TypeError):
            logger.warning("Ignoring invalid persisted runtime config")

    def reset_runtime_config(self) -> None:
        """Reset runtime settings to their initial (env/default) values."""
        self._apply_config(self._initial_config)
        try:
            os.remove(self.config_file)
        except FileNotFoundError:
            pass
        except OSError as exc:
            logger.warning(f"Could not remove persisted config: {exc}")
        logger.info("Runtime configuration reset to defaults")

    def get_status(self) -> dict:
        """Return a small status snapshot for the web UI."""
        uptime = datetime.now(timezone.utc) - START_TIME
        return {
            "model": self.ollama_model or None,
            "uptime_seconds": int(uptime.total_seconds()),
            "active_chats": sum(1 for v in self.conversations.values() if v),
            "messages_in_memory": sum(len(v) for v in self.conversations.values()),
            "last_message_at": self.last_message_at.isoformat() if self.last_message_at else None,
            "last_message_sender": self.last_message_sender,
        }

    # ── History persistence & stats ─────────────────────────────────

    def _init_db(self) -> None:
        """Initialize the SQLite history database and load existing history."""
        self.db = None
        try:
            if self.history_db_file == ":memory:":
                self.db = sqlite3.connect(":memory:", check_same_thread=False)
            else:
                os.makedirs(os.path.dirname(self.history_db_file), exist_ok=True)
                self.db = sqlite3.connect(self.history_db_file, check_same_thread=False)
            self.db.execute(
                "CREATE TABLE IF NOT EXISTS messages ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "sender TEXT NOT NULL, "
                "role TEXT NOT NULL, "
                "content TEXT NOT NULL, "
                "created_at TEXT NOT NULL)"
            )
            self.db.execute("CREATE INDEX IF NOT EXISTS idx_sender ON messages(sender)")
            self.db.commit()
            self._load_history()
        except (OSError, sqlite3.Error) as exc:
            logger.warning(f"Could not initialize history DB; using in-memory only: {exc}")
            self.db = None

    def _load_history(self) -> None:
        """Load recent conversation history from the database into memory."""
        if self.db is None:
            return
        try:
            rows = self.db.execute(
                "SELECT sender, role, content FROM messages ORDER BY id"
            ).fetchall()
        except sqlite3.Error:
            return
        for sender, role, content in rows:
            self.conversations[sender].append({"role": role, "content": content})
        for sender in list(self.conversations):
            limit = self.max_history * 2
            if len(self.conversations[sender]) > limit:
                self.conversations[sender] = self.conversations[sender][-limit:]

    def _persist_message(self, sender: str, role: str, content: str) -> None:
        """Persist a message to the history DB (if available), pruning old ones."""
        if self.db is None:
            return
        try:
            now = datetime.now(timezone.utc).isoformat()
            self.db.execute(
                "INSERT INTO messages (sender, role, content, created_at) VALUES (?, ?, ?, ?)",
                (sender, role, content, now),
            )
            limit = self.max_history * 2
            self.db.execute(
                "DELETE FROM messages WHERE sender = ? AND id NOT IN ("
                "SELECT id FROM messages WHERE sender = ? ORDER BY id DESC LIMIT ?)",
                (sender, sender, limit),
            )
            self.db.commit()
        except sqlite3.Error as exc:
            logger.warning(f"Could not persist message: {exc}")

    def _clear_sender_db(self, sender: str) -> None:
        """Remove a sender's history from the database."""
        if self.db is None:
            return
        try:
            self.db.execute("DELETE FROM messages WHERE sender = ?", (sender,))
            self.db.commit()
        except sqlite3.Error as exc:
            logger.warning(f"Could not clear history for {sender}: {exc}")

    def clear_sender_history(self, sender: str) -> int:
        """Clear a sender's conversation history. Returns the number cleared."""
        count = len(self.conversations.get(sender, []))
        self.conversations[sender].clear()
        self._clear_sender_db(sender)
        return count

    def _clear_all_history(self) -> None:
        """Clear all conversation history (in-memory and database)."""
        self.conversations.clear()
        if self.db is not None:
            try:
                self.db.execute("DELETE FROM messages")
                self.db.commit()
            except sqlite3.Error as exc:
                logger.warning(f"Could not clear history DB: {exc}")

    async def reset_all(self) -> bool:
        """Reset the entire installation to a fresh state."""
        if self.phone_number:
            await self.unlink_account()
        self._clear_all_history()
        self.reset_runtime_config()
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        logger.info("Installation reset to a fresh state")
        return True

    def get_stats(self) -> dict:
        """Return usage statistics."""
        per_user = {}
        if self.db is not None:
            try:
                rows = self.db.execute(
                    "SELECT sender, COUNT(*) FROM messages GROUP BY sender"
                ).fetchall()
                per_user = {sender: {"messages": count} for sender, count in rows}
            except sqlite3.Error:
                per_user = {}
        if not per_user:
            per_user = {
                sender: {"messages": len(msgs)}
                for sender, msgs in self.conversations.items() if msgs
            }
        return {
            "total_messages": sum(p["messages"] for p in per_user.values()),
            "active_users": len(per_user),
            "total_tokens_in": self.total_prompt_tokens,
            "total_tokens_out": self.total_completion_tokens,
            "per_user": per_user,
        }

    # ── Ollama API helpers ──────────────────────────────────────────

    async def query_ollama(self, sender: str, prompt: str, voice: bool = False) -> str:
        """Query Ollama using the chat endpoint with conversation history."""
        if not self.ollama_model:
            return (
                "⚠️ No model is currently loaded.\n\n"
                "Please pull a model on your Ollama server first:\n"
                "  e.g. ollama pull gemma4:latest\n\n"
                "Then set it with /model <name>, or restart the bot."
            )

        try:
            # Append user message to history (and persist)
            self.conversations[sender].append({"role": "user", "content": prompt})
            self._persist_message(sender, "user", prompt)

            # Trim history if it exceeds the limit
            if len(self.conversations[sender]) > self.max_history * 2:
                self.conversations[sender] = self.conversations[sender][-(self.max_history * 2):]

            url = f"{self.ollama_url}/api/chat"
            system = self.system_prompt
            if voice:
                # Nudge the model toward short, speakable answers on voice turns.
                system += (
                    "\n\nThe user sent a voice note. Reply briefly and "
                    "conversationally, as if speaking aloud — 1 to 3 sentences."
                )
            payload = {
                "model": self.ollama_model,
                "messages": [
                    {"role": "system", "content": system},
                    *self.conversations[sender],
                ],
                "stream": False,
                "options": {
                    "num_predict": self.num_predict,
                    "temperature": self.temperature,
                    "top_p": self.top_p,
                    "top_k": self.top_k,
                },
            }

            logger.info(f"Querying Ollama ({self.ollama_model}) Prompt length: {len(prompt)}")
            response = await self.client.post(url, json=payload)
            response.raise_for_status()

            result = response.json()
            answer = result.get("message", {}).get("content", "No response from model.")

            # Track cumulative token usage for stats
            self.total_prompt_tokens += result.get("prompt_eval_count", 0)
            self.total_completion_tokens += result.get("eval_count", 0)

            # Cap the response length to avoid flooding Signal
            if len(answer) > MAX_OUTPUT_LENGTH:
                answer = answer[:MAX_OUTPUT_LENGTH] + "…"

            # Append assistant response to history (and persist)
            self.conversations[sender].append({"role": "assistant", "content": answer})
            self._persist_message(sender, "assistant", answer)

            logger.info(f"Ollama response length: {len(answer)}")

            # Append verbose telemetry if enabled for this sender
            if sender in self.verbose_users:
                answer += self._format_telemetry(result)

            return answer

        except httpx.HTTPError as e:
            logger.error(f"HTTP error querying Ollama: {e}")
            return f"⚠️ Error communicating with Ollama: {e}"
        except Exception as e:
            logger.error(f"Unexpected error querying Ollama: {e}")
            return f"⚠️ Unexpected error: {e}"

    def _format_telemetry(self, result: dict) -> str:
        """Format Ollama response telemetry into a readable block."""
        total_ns = result.get("total_duration", 0)
        load_ns = result.get("load_duration", 0)
        prompt_eval_count = result.get("prompt_eval_count", 0)
        prompt_eval_ns = result.get("prompt_eval_duration", 0)
        eval_count = result.get("eval_count", 0)
        eval_ns = result.get("eval_duration", 0)

        total_s = total_ns / 1e9
        load_s = load_ns / 1e9
        prompt_eval_s = prompt_eval_ns / 1e9
        eval_s = eval_ns / 1e9

        # Tokens per second
        prompt_tps = (prompt_eval_count / prompt_eval_s) if prompt_eval_s > 0 else 0
        eval_tps = (eval_count / eval_s) if eval_s > 0 else 0

        return (
            f"\n\n─── Telemetry ───\n"
            f"  Model: {result.get('model', 'unknown')}\n"
            f"  Input tokens: {prompt_eval_count:,} ({prompt_eval_s:.2f}s | {prompt_tps:.1f} t/s)\n"
            f"  Output tokens: {eval_count:,} ({eval_s:.2f}s | {eval_tps:.1f} t/s)\n"
            f"  Model load: {load_s:.2f}s\n"
            f"  Total time: {total_s:.2f}s"
        )

    async def ollama_get(self, path: str) -> dict | list | None:
        """Helper for GET requests to the Ollama API."""
        try:
            r = await self.client.get(f"{self.ollama_url}{path}", timeout=15.0)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            logger.error(f"Ollama API error ({path}): {e}")
            return None

    async def ollama_post(self, path: str, payload: dict) -> dict | None:
        """Helper for POST requests to the Ollama API."""
        try:
            r = await self.client.post(f"{self.ollama_url}{path}", json=payload, timeout=30.0)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            logger.error(f"Ollama API error ({path}): {e}")
            return None

    # ── Slash commands ──────────────────────────────────────────────

    async def cmd_help(self, sender: str) -> str:
        """Return help text for all commands."""
        return (
            "📋 *Available Commands*\n\n"
            "/help — Show this help message\n"
            "/heartbeat — Show bot uptime and status\n"
            "/version — Show Ollama server version\n"
            "/list — List available models\n"
            "/model — Show current model\n"
            "/model <name> — Switch to a different model\n"
            "/ps — List currently running models\n"
            "/show <name> — Show details about a model\n"
            "/reset — Clear conversation memory\n"
            "/history — Show conversation stats\n"
            "/maxhistory — Show max history limit\n"
            "/maxhistory <n> — Set max history to n pairs\n"
            "/verbose — Toggle telemetry on responses\n"
            "/voice — Voice mode (echo/off/always)\n"
            "/recent — Show recent conversation messages\n"
            "/config — Show current settings"
        )

    async def cmd_list(self, sender: str) -> str:
        """List available Ollama models."""
        data = await self.ollama_get("/api/tags")
        if not data:
            return "⚠️ Could not retrieve models from Ollama."

        models = data.get("models", [])
        if not models:
            return "No models found on the Ollama server."

        lines = ["📦 *Available Models*\n"]
        for m in models:
            name = m.get("name", "unknown")
            size_gb = m.get("size", 0) / (1024 ** 3)
            param_size = m.get("details", {}).get("parameter_size", "")
            quant = m.get("details", {}).get("quantization_level", "")

            detail = f"({param_size}" if param_size else ""
            if quant:
                detail += f", {quant}" if detail else f"({quant}"
            if detail:
                detail += ")"

            marker = " ← current" if name == self.ollama_model else ""
            lines.append(f"  • {name} [{size_gb:.1f} GB] {detail}{marker}")

        return "\n".join(lines)

    async def cmd_model(self, sender: str, args: str) -> str:
        """Show or change the current model."""
        if not args:
            return f"🤖 Current model: *{self.ollama_model}*"

        if not self.is_admin(sender):
            return "⛔ Only an admin can change the model."

        new_model = args.strip()

        # Verify model exists
        data = await self.ollama_get("/api/tags")
        if data:
            available = [m.get("name", "") for m in data.get("models", [])]
            if new_model not in available:
                return (
                    f"⚠️ Model '{new_model}' not found.\n\n"
                    f"Available models:\n"
                    + "\n".join(f"  • {n}" for n in available)
                )

        old_model = self.ollama_model
        self.ollama_model = new_model
        logger.info(f"Model changed: {old_model} → {new_model}")
        return f"✅ Model switched: {old_model} → *{new_model}*"

    async def cmd_reset(self, sender: str) -> str:
        """Clear conversation history for the sender."""
        msg_count = self.clear_sender_history(sender)
        logger.info(f"Conversation reset for {sender} ({msg_count} messages cleared)")
        return f"🗑️ Conversation cleared ({msg_count} messages removed)."

    async def cmd_version(self, sender: str) -> str:
        """Get Ollama server version."""
        data = await self.ollama_get("/api/version")
        if not data:
            return "⚠️ Could not reach Ollama server."
        version = data.get("version", "unknown")
        return f"🏷️ Ollama version: *{version}*"

    async def cmd_heartbeat(self, sender: str) -> str:
        """Show bot uptime and service status."""
        now = datetime.now(timezone.utc)
        uptime = now - START_TIME
        days = uptime.days
        hours, remainder = divmod(uptime.seconds, 3600)
        minutes, seconds = divmod(remainder, 60)

        # Check Ollama
        ollama_ok = False
        try:
            r = await self.client.get(f"{self.ollama_url}/api/version", timeout=5.0)
            ollama_ok = r.status_code == 200
        except Exception:
            pass

        # Check Signal API
        signal_ok = False
        try:
            r = await self.client.get(f"{self.signal_api_url}/v1/about", timeout=5.0)
            signal_ok = r.status_code == 200
        except Exception:
            pass

        status_ollama = "✅ Online" if ollama_ok else "❌ Offline"
        status_signal = "✅ Online" if signal_ok else "❌ Offline"

        active_chats = sum(1 for v in self.conversations.values() if v)
        total_msgs = sum(len(v) for v in self.conversations.values())

        return (
            f"💓 *Bot Heartbeat*\n\n"
            f"⏱️ Uptime: {days}d {hours}h {minutes}m {seconds}s\n"
            f"🕐 Server time: {now.strftime('%Y-%m-%d %H:%M:%S UTC')}\n"
            f"🤖 Model: {self.ollama_model}\n\n"
            f"*Service Status:*\n"
            f"  Ollama: {status_ollama}\n"
            f"  Signal API: {status_signal}\n\n"
            f"*Stats:*\n"
            f"  Active chats: {active_chats}\n"
            f"  Messages in memory: {total_msgs}"
        )

    async def cmd_ps(self, sender: str) -> str:
        """List currently running/loaded models."""
        data = await self.ollama_get("/api/ps")
        if not data:
            return "⚠️ Could not retrieve running models."

        models = data.get("models", [])
        if not models:
            return "No models currently loaded."

        lines = ["⚡ *Running Models*\n"]
        for m in models:
            name = m.get("name", "unknown")
            size_gb = m.get("size", 0) / (1024 ** 3)
            vram_gb = m.get("size_vram", 0) / (1024 ** 3)
            expires = m.get("expires_at", "")

            lines.append(f"  • {name}")
            lines.append(f"    Size: {size_gb:.1f} GB | VRAM: {vram_gb:.1f} GB")
            if expires:
                lines.append(f"    Expires: {expires}")

        return "\n".join(lines)

    async def cmd_show(self, sender: str, args: str) -> str:
        """Show information about a specific model."""
        model_name = args.strip() if args else self.ollama_model

        # Verify model exists
        data = await self.ollama_get("/api/tags")
        if data:
            available = [m.get("name", "") for m in data.get("models", [])]
            if model_name not in available:
                return (
                    f"⚠️ Model '{model_name}' not found.\n\n"
                    f"Available models:\n"
                    + "\n".join(f"  • {n}" for n in available)
                )

        result = await self.ollama_post("/api/show", {"name": model_name})
        if not result:
            return f"⚠️ Could not get info for model '{model_name}'."

        details = result.get("details", {})
        params = result.get("model_info", {})
        license_text = result.get("license", "")

        lines = [f"📄 *Model: {model_name}*\n"]

        if details:
            if details.get("family"):
                lines.append(f"  Family: {details['family']}")
            if details.get("parameter_size"):
                lines.append(f"  Parameters: {details['parameter_size']}")
            if details.get("quantization_level"):
                lines.append(f"  Quantization: {details['quantization_level']}")
            if details.get("format"):
                lines.append(f"  Format: {details['format']}")

        # Extract a few interesting model_info fields
        if params:
            arch = params.get("general.architecture", "")
            context = params.get(f"{arch}.context_length", params.get("llama.context_length", ""))
            if context:
                lines.append(f"  Context length: {context:,}" if isinstance(context, int) else f"  Context length: {context}")

        if license_text:
            # Show first 200 chars of license
            short_license = license_text[:200].strip()
            if len(license_text) > 200:
                short_license += "..."
            lines.append(f"\n  License: {short_license}")

        return "\n".join(lines)

    async def cmd_history(self, sender: str) -> str:
        """Show conversation statistics for the sender."""
        history = self.conversations[sender]
        if not history:
            return "📊 No conversation history. Start chatting!"

        user_msgs = sum(1 for m in history if m["role"] == "user")
        assistant_msgs = sum(1 for m in history if m["role"] == "assistant")
        total_chars = sum(len(m["content"]) for m in history)

        return (
            f"📊 *Conversation Stats*\n\n"
            f"  Your messages: {user_msgs}\n"
            f"  Bot responses: {assistant_msgs}\n"
            f"  Total characters: {total_chars:,}\n"
            f"  Memory limit: {self.max_history} pairs"
        )

    async def cmd_recent(self, sender: str, args: str) -> str:
        """Show the sender's most recent conversation messages."""
        history = self.conversations[sender]
        if not history:
            return "📜 No conversation yet. Start chatting!"

        n = 5
        if args.strip():
            try:
                n = int(args.strip())
            except ValueError:
                return "⚠️ Please provide a valid number, e.g. /recent 10"
            if n < 1:
                return "⚠️ Number of messages must be at least 1."
            n = min(n, 20)  # cap to avoid flooding

        recent = history[-n:]
        lines = [f"📜 Recent messages ({len(recent)}):"]
        for m in recent:
            role = "👤 You" if m["role"] == "user" else "🤖 Bot"
            content = " ".join(m["content"].split())
            if len(content) > 280:
                content = content[:280] + "…"
            lines.append(f"{role}: {content}")
        return "\n\n".join(lines)

    async def cmd_config(self, sender: str) -> str:
        """Show the current configuration (admin only — it reveals settings)."""
        if not self.is_admin(sender):
            return "⛔ Only an admin can view the configuration."

        if self.allowed_senders is None:
            senders = "OPEN (everyone)"
        else:
            senders = ", ".join(sorted(self.allowed_senders))

        verbose = "on" if sender in self.verbose_users else "off"
        voice = self.voice_users.get(sender, "echo") if self._voice_enabled() else "disabled"

        prompt = self.system_prompt
        if len(prompt) > 120:
            prompt = prompt[:120] + "…"

        return (
            "⚙️ Current configuration\n\n"
            f"  Model: {self.ollama_model or 'NONE'}\n"
            f"  System prompt: {prompt}\n"
            f"  Allowed senders: {senders}\n"
            f"  Max history: {self.max_history} pairs\n"
            f"  Verbose (you): {verbose}\n"
            f"  Voice (you): {voice}"
        )

    async def cmd_maxhistory(self, sender: str, args: str) -> str:
        """View or set the maximum conversation history (in message pairs)."""
        if not args:
            return f"📏 Max history is currently set to *{self.max_history}* pairs."

        if not self.is_admin(sender):
            return "⛔ Only an admin can change the history limit."

        try:
            value = int(args.strip())
        except ValueError:
            return "⚠️ Please provide a valid integer, e.g. `/maxhistory 100`"

        if value < 1:
            return "⚠️ Max history must be at least 1."
        if value > 10000:
            return "⚠️ Max history cannot exceed 10,000 pairs."

        old = self.max_history
        self.max_history = value
        logger.info(f"MAX_HISTORY changed by {sender}: {old} → {value}")
        return f"✅ Max history updated: {old} → *{value}* pairs."

    async def cmd_verbose(self, sender: str) -> str:
        """Toggle verbose mode (Ollama telemetry) for the sender."""
        if sender in self.verbose_users:
            self.verbose_users.discard(sender)
            logger.info(f"Verbose mode OFF for {sender}")
            return "🔇 Verbose mode *disabled*. Responses will no longer include telemetry."
        else:
            self.verbose_users.add(sender)
            logger.info(f"Verbose mode ON for {sender}")
            return (
                "🔊 Verbose mode *enabled*.\n\n"
                "Each response will now include:\n"
                "  • Input/output token counts\n"
                "  • Processing speed (tokens/sec)\n"
                "  • Model load time\n"
                "  • Total response time"
            )

    async def cmd_voice(self, sender: str, args: str) -> str:
        """Show or set how the bot replies to voice notes."""
        if not self._voice_enabled():
            return "🔇 Voice is disabled (no STT/TTS service configured)."

        arg = args.strip().lower()
        if not arg:
            mode = self.voice_users.get(sender, "echo")
            desc = {
                "echo": "echo (voice note → voice note, text → text)",
                "off": "off (always reply with text)",
                "always": "always (reply with voice even to text)",
            }[mode]
            return (
                f"🎤 Voice mode: *{desc}*\n\n"
                "Usage: /voice <echo|off|always>"
            )

        if arg not in {"echo", "off", "always"}:
            return "⚠️ Usage: /voice <echo|off|always>"

        self.voice_users[sender] = arg
        logger.info(f"Voice mode for {sender} set to '{arg}'")
        if arg == "echo":
            self.voice_users.pop(sender, None)  # default; no need to store
        desc = {
            "echo": "echo — I'll reply in kind (voice to voice, text to text).",
            "off": "off — I'll always reply with text.",
            "always": "always — I'll reply with a voice note, even to text.",
        }[arg]
        return f"✅ Voice mode set to *{desc}*"

    # ── Command router ──────────────────────────────────────────────

    async def handle_command(self, sender: str, text: str) -> str | None:
        """Route slash commands. Returns response text, or None if not a command."""
        if not text.startswith("/"):
            return None

        parts = text.split(maxsplit=1)
        command = parts[0].lower()
        args = parts[1] if len(parts) > 1 else ""

        commands = {
            "/help": lambda: self.cmd_help(sender),
            "/version": lambda: self.cmd_version(sender),
            "/list": lambda: self.cmd_list(sender),
            "/model": lambda: self.cmd_model(sender, args),
            "/ps": lambda: self.cmd_ps(sender),
            "/show": lambda: self.cmd_show(sender, args),
            "/reset": lambda: self.cmd_reset(sender),
            "/history": lambda: self.cmd_history(sender),
            "/recent": lambda: self.cmd_recent(sender, args),
            "/maxhistory": lambda: self.cmd_maxhistory(sender, args),
            "/verbose": lambda: self.cmd_verbose(sender),
            "/voice": lambda: self.cmd_voice(sender, args),
            "/heartbeat": lambda: self.cmd_heartbeat(sender),
            "/config": lambda: self.cmd_config(sender),
        }

        handler = commands.get(command)
        if handler:
            logger.info(f"Command from {sender}: {command} {args}")
            return await handler()

        return f"❓ Unknown command: {command}\nType /help for available commands."

    # ── Signal messaging ────────────────────────────────────────────

    async def send_message(self, recipient: str, message: str):
        """Send a Signal message via the REST API."""
        # Convert markdown to plain text for Signal
        message = format_for_signal(message)

        # Signal has a message size limit; split if needed
        max_len = 4096
        chunks = [message[i:i + max_len] for i in range(0, len(message), max_len)]

        url = f"{self.signal_api_url}/v2/send"
        for chunk in chunks:
            payload = {
                "message": chunk,
                "number": self.phone_number,
                "recipients": [recipient],
            }
            try:
                response = await self.client.post(url, json=payload)
                response.raise_for_status()
            except Exception as e:
                logger.error(f"Error sending message to {recipient}: {e}")

    async def send_typing(self, recipient: str, stop: bool = False):
        """Send a typing indicator."""
        url = f"{self.signal_api_url}/v1/typing-indicator/{self.phone_number}"
        try:
            if stop:
                await self.client.delete(url, json={"recipient": recipient})
            else:
                await self.client.put(url, json={"recipient": recipient})
        except Exception:
            pass

    async def receive_messages(self) -> list:
        """Poll for new messages via the REST API."""
        url = f"{self.signal_api_url}/v1/receive/{self.phone_number}"
        try:
            response = await self.client.get(url, timeout=30.0)
            response.raise_for_status()
            return response.json()
        except httpx.TimeoutException:
            return []
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 400:
                logger.warning("Receive failed (account not registered?)")
            else:
                logger.error(f"Error receiving messages: {e}")
            return []
        except Exception as e:
            logger.error(f"Error receiving messages: {e}")
            return []

    # ── Message handling ────────────────────────────────────────────

    def _voice_enabled(self) -> bool:
        """Voice is enabled when both an STT and TTS service are configured."""
        return bool(self.stt_url and self.tts_url)

    def _find_audio_attachment(self, data_message: dict) -> dict | None:
        """Return the first supported audio attachment in a dataMessage, if any."""
        for att in data_message.get("attachments") or []:
            ctype = (att.get("contentType") or "").lower()
            if ctype.startswith(AUDIO_CONTENT_TYPE_PREFIX) and ctype in SUPPORTED_AUDIO_TYPES:
                return att
        return None

    async def download_attachment(self, attachment_id: str) -> bytes | None:
        """Download an attachment's bytes from signal-cli-rest-api."""
        url = f"{self.signal_api_url}/v1/attachments/{attachment_id}"
        try:
            response = await self.client.get(url, timeout=60.0)
            response.raise_for_status()
            return response.content
        except Exception as e:
            logger.error(f"Error downloading attachment {attachment_id}: {e}")
            return None

    async def transcribe_audio(self, audio: bytes) -> dict | None:
        """Send audio bytes to the STT service.

        Returns a dict with 'text', 'language', and 'duration' (seconds),
        or None on failure. 'text' may be empty for unintelligible audio.
        """
        if not self.stt_url:
            return None
        url = f"{self.stt_url}/transcribe"
        try:
            payload = {"audio": base64.b64encode(audio).decode("ascii")}
            response = await self.client.post(url, json=payload, timeout=120.0)
            response.raise_for_status()
            data = response.json()
            return {
                "text": (data.get("text") or "").strip(),
                "language": data.get("language") or "en",
                "duration": data.get("duration") or 0.0,
            }
        except Exception as e:
            logger.error(f"STT transcription failed: {e}")
            return None

    async def synthesize_audio(self, text: str, language: str = "en") -> bytes | None:
        """Send text to the TTS service and return WAV bytes (or None).

        Results are cached on disk (keyed by text + language + voice) so
        repeated phrases aren't re-synthesized.
        """
        if not self.tts_url:
            return None

        cache_key = hashlib.sha256(
            f"{language}\0{text}".encode("utf-8")
        ).hexdigest()
        cache_path = os.path.join(self._tts_cache_dir(), f"{cache_key}.wav")

        # Serve from cache if present.
        try:
            with open(cache_path, "rb") as f:
                return f.read()
        except FileNotFoundError:
            pass
        except OSError:
            pass

        url = f"{self.tts_url}/synthesize"
        try:
            response = await self.client.post(
                url, json={"text": text, "language": language}, timeout=120.0
            )
            response.raise_for_status()
            b64 = response.json().get("audio")
            audio = base64.b64decode(b64) if b64 else None
            if audio:
                try:
                    with open(cache_path, "wb") as f:
                        f.write(audio)
                except OSError as e:
                    logger.warning(f"Could not cache TTS audio: {e}")
            return audio
        except Exception as e:
            logger.error(f"TTS synthesis failed: {e}")
            return None

    def _tts_cache_dir(self) -> str:
        """Directory for cached TTS audio (next to the history DB)."""
        base = os.path.dirname(self.history_db_file) or "/tmp"
        if self.history_db_file == ":memory:":
            base = "/tmp"
        path = os.path.join(base, "tts-cache")
        try:
            os.makedirs(path, exist_ok=True)
        except OSError:
            path = "/tmp"
        return path

    async def send_voice(self, recipient: str, text: str, audio: bytes):
        """Send a voice note (WAV) with a text caption via the REST API."""
        url = f"{self.signal_api_url}/v2/send"
        payload = {
            "message": format_for_signal(text),
            "number": self.phone_number,
            "recipients": [recipient],
            "base64_attachments": [
                "data:audio/wav;base64," + base64.b64encode(audio).decode("ascii")
            ],
        }
        try:
            response = await self.client.post(url, json=payload)
            response.raise_for_status()
        except Exception as e:
            logger.error(f"Error sending voice note to {recipient}: {e}")

    async def send_voice_streamed(self, recipient: str, spoken: str, caption: str, language: str = "en"):
        """Synthesize a reply sentence-by-sentence and send voice notes as they
        become ready, so the first audio reaches the user quickly.

        Only the first voice note carries the text caption (the answer text);
        subsequent sentences are sent as audio-only follow-ups. Returns True if
        at least one voice note was sent.
        """
        sentences = split_sentences(spoken) or [spoken]
        sent_any = False
        for i, sentence in enumerate(sentences):
            audio = await self.synthesize_audio(sentence, language=language)
            if not audio:
                # If even the first chunk fails, let the caller fall back to text.
                if not sent_any:
                    return False
                continue
            await self.send_voice(recipient, caption if i == 0 else "", audio)
            sent_any = True
        return sent_any

    def _should_reply_voice(self, sender: str, is_voice: bool) -> bool:
        """Decide whether to reply with a voice note based on per-user mode."""
        if not self._voice_enabled():
            return False
        mode = self.voice_users.get(sender, "echo")
        if mode == "off":
            return False
        if mode == "always":
            return True
        return is_voice  # echo

    async def handle_message(self, envelope: dict):
        """Process a single incoming message."""
        data_message = envelope.get("dataMessage")
        if not data_message:
            return

        message_text = data_message.get("message")
        attachment = self._find_audio_attachment(data_message) if self._voice_enabled() else None
        is_voice = attachment is not None

        # Nothing to process: no text and no supported audio attachment.
        if not message_text and not is_voice:
            return

        sender = envelope.get("source", "unknown")

        # Ignore group messages — v1 is one-to-one only
        if data_message.get("groupInfo"):
            logger.info(f"Ignoring group message from {sender}")
            return

        self.last_message_at = datetime.now(timezone.utc)
        self.last_message_sender = sender

        logger.info(
            f"Message received from {sender} "
            f"({'voice' if is_voice else 'text'}; length: {len(message_text or '')})"
        )

        # Sender allowlist check
        if not self.is_sender_allowed(sender):
            logger.warning(f"Blocked message from unauthorized sender: {sender}")
            await self.send_message(
                sender,
                "🚫 Access denied.\n\n"
                "You are not authorized to use this bot. "
                "Your phone number is not on the allowed senders list.\n\n"
                "Please contact the bot administrator to request access."
            )
            return

        # Rate limit: silently drop messages from senders exceeding the window
        if self.is_rate_limited(sender):
            logger.warning(f"Rate-limited sender: {sender}")
            return

        await self.send_typing(sender)

        reply_language = "en"  # TTS voice selection; refined from STT below

        try:
            # Transcribe a voice note to text before normal processing.
            if is_voice:
                att_id = attachment.get("id") or attachment.get("filename")
                audio = await self.download_attachment(att_id) if att_id else None
                if audio is None:
                    await self.send_message(sender, "⚠️ Sorry, I couldn't download that voice note.")
                    return
                result = await self.transcribe_audio(audio)
                if result is None:
                    await self.send_message(
                        sender, "🎤 Sorry, I couldn't understand that voice note. Please try again."
                    )
                    return
                # Enforce the max-duration cap.
                if result["duration"] > MAX_AUDIO_SECONDS:
                    await self.send_message(
                        sender,
                        f"🎤 That voice note is too long ({int(result['duration'])}s; "
                        f"max {MAX_AUDIO_SECONDS}s). Please keep it shorter.",
                    )
                    return
                if not result["text"]:
                    await self.send_message(
                        sender, "🎤 Sorry, I couldn't understand that voice note. Please try again."
                    )
                    return
                message_text = result["text"]
                reply_language = result["language"] or "en"

            # Cap the incoming message length before sending it to Ollama
            if len(message_text) > MAX_INPUT_LENGTH:
                message_text = message_text[:MAX_INPUT_LENGTH]

            reply_voice = self._should_reply_voice(sender, is_voice)

            # Check for slash command first
            command_response = await self.handle_command(sender, message_text.strip())
            if command_response is not None:
                await self.send_message(sender, command_response)
                return

            # Regular message — query Ollama with conversation history
            response = await self.query_ollama(sender, message_text, voice=is_voice)

            if reply_voice:
                # Keep spoken replies concise; caption carries the full answer text.
                spoken = truncate_spoken(response)
                caption = response
                sent = await self.send_voice_streamed(sender, spoken, caption, language=reply_language)
                if not sent:
                    # Fall back to text if TTS failed entirely.
                    await self.send_message(sender, response)
            else:
                await self.send_message(sender, response)

        except Exception as e:
            logger.error(f"Error handling message: {e}")
            await self.send_message(sender, f"⚠️ Sorry, I encountered an error: {e}")
        finally:
            await self.send_typing(sender, stop=True)

    # ── Lifecycle ───────────────────────────────────────────────────

    async def check_dependencies(self) -> dict:
        """Check the health of signal-api, Ollama, and account linking."""
        status = {
            "signal_api": {"ok": False},
            "ollama": {"ok": False, "models": None, "version": None},
            "account": {"linked": False, "phone_number": None},
        }
        if self._voice_enabled():
            status["stt"] = {"ok": False}
            status["tts"] = {"ok": False}

        # signal-api
        try:
            r = await self.client.get(f"{self.signal_api_url}/v1/about", timeout=5.0)
            if r.status_code == 200:
                status["signal_api"]["ok"] = True
                status["signal_api"]["version"] = r.json().get("version")
        except Exception:
            pass

        # Ollama
        try:
            r = await self.client.get(f"{self.ollama_url}/api/tags", timeout=5.0)
            if r.status_code == 200:
                data = r.json()
                status["ollama"]["ok"] = True
                status["ollama"]["models"] = len(data.get("models", []))
        except Exception:
            pass

        try:
            r = await self.client.get(f"{self.ollama_url}/api/version", timeout=5.0)
            if r.status_code == 200:
                status["ollama"]["version"] = r.json().get("version")
        except Exception:
            pass

        # Voice services (only when configured).
        if self._voice_enabled():
            for name, base in (("stt", self.stt_url), ("tts", self.tts_url)):
                try:
                    r = await self.client.get(f"{base}/health", timeout=5.0)
                    if r.status_code == 200:
                        status[name]["ok"] = True
                        status[name].update(r.json())
                except Exception:
                    pass

        # Linked Signal account
        try:
            r = await self.client.get(f"{self.signal_api_url}/v1/accounts", timeout=5.0)
            if r.status_code == 200:
                accounts = r.json()
                if isinstance(accounts, list) and accounts:
                    status["account"]["linked"] = True
                    status["account"]["phone_number"] = str(accounts[0])
        except Exception:
            pass

        return status

    async def unlink_account(self) -> bool:
        """Unlink the current Signal account so a new one can be linked."""
        if not self.phone_number:
            return True
        number = self.phone_number
        try:
            r = await self.client.post(
                f"{self.signal_api_url}/v1/unregister/{number}",
                timeout=30.0,
            )
            ok = r.status_code in (200, 204)
        except Exception as e:
            logger.error(f"Failed to unlink account {number}: {e}")
            return False
        if ok:
            self.phone_number = ""
            logger.info(f"Unlinked Signal account {number}")
        return ok

    async def _wait_until_ready(self):
        """Wait until signal-api is up, an account is linked, and a model is set."""
        while True:
            _touch_heartbeat()
            deps = await self.check_dependencies()

            if not deps["signal_api"]["ok"]:
                await asyncio.sleep(2)
                continue

            if not self.phone_number:
                self.phone_number = deps["account"]["phone_number"]
                if not self.phone_number:
                    await asyncio.sleep(2)
                    continue
                logger.info(f"Bot phone number: {self.phone_number}")

            if not self.ollama_model:
                await self.auto_detect_model()
                if not self.ollama_model:
                    await asyncio.sleep(2)
                    continue

            return

    async def auto_detect_model(self):
        """Auto-detect an Ollama model if none was configured, or validate the configured one."""
        # If a model is explicitly configured, verify it exists
        if self.ollama_model:
            data = await self.ollama_get("/api/tags")
            if data:
                available = [m.get("name", "") for m in data.get("models", [])]
                if self.ollama_model in available:
                    logger.info(f"Configured model '{self.ollama_model}' is available.")
                    return
                else:
                    logger.warning(
                        f"Configured model '{self.ollama_model}' not found on server. "
                        f"Available: {available}"
                    )
                    # Fall through to auto-detection
            else:
                logger.warning("Could not reach Ollama to validate model. Keeping configured model.")
                return

        # Auto-detect: pick the first available model
        logger.info("No valid model configured — attempting auto-detection...")
        data = await self.ollama_get("/api/tags")
        if not data:
            logger.error("Cannot reach Ollama server for model auto-detection.")
            self.ollama_model = ""
            return

        models = data.get("models", [])
        if not models:
            logger.error(
                "No models available on the Ollama server. "
                "Pull a model first with: ollama pull <model-name>"
            )
            self.ollama_model = ""
            return

        first_model = models[0].get("name", "")
        logger.info(f"Auto-detected model: '{first_model}'")
        self.ollama_model = first_model

    async def get_available_models(self) -> list[dict]:
        """Return available Ollama models with size and quantization info."""
        data = await self.ollama_get("/api/tags")
        if not data:
            return []
        models = []
        for m in data.get("models", []):
            details = m.get("details") or {}
            models.append({
                "name": m.get("name", ""),
                "size_gb": round(m.get("size", 0) / (1024 ** 3), 1),
                "quantization": details.get("quantization_level", ""),
                "parameter_size": details.get("parameter_size", ""),
            })
        return models

    async def pull_model(self, name: str) -> bool:
        """Pull a model into Ollama. Returns True on success."""
        name = (name or "").strip()
        if not name:
            return False
        try:
            r = await self.client.post(
                f"{self.ollama_url}/api/pull",
                json={"name": name, "stream": False},
                timeout=600.0,
            )
            return r.status_code == 200
        except Exception as e:
            logger.error(f"Model pull failed for '{name}': {e}")
            return False

    async def run(self):
        """Main polling loop."""
        while True:
            await self._wait_until_ready()
            logger.info(f"Bot is running — polling for messages... (model: {self.ollama_model or 'NONE'})")

            while self.phone_number:
                try:
                    messages = await self.receive_messages()
                    for msg in messages:
                        envelope = msg.get("envelope", {})
                        await self.handle_message(envelope)
                except Exception as e:
                    logger.error(f"Error in polling loop: {e}")

                _touch_heartbeat()
                await asyncio.sleep(1)

            # Phone number became empty (e.g., account unlinked) — wait to re-link.
            logger.info("No linked Signal account — waiting to link...")

    async def stop(self):
        """Clean up."""
        await self.client.aclose()


async def main():
    phone_number = os.getenv("SIGNAL_PHONE_NUMBER", "")  # optional; auto-detected after linking
    signal_api_url = os.getenv("SIGNAL_API_URL", "http://signal-api:8080")
    ollama_url = os.getenv("OLLAMA_URL", "http://ollama:11434")
    ollama_model = os.getenv("OLLAMA_MODEL", "")
    system_prompt = os.getenv("SYSTEM_PROMPT", "You are a helpful assistant.")
    allowed_senders = os.getenv("ALLOWED_SENDERS", "*")
    allowed_admins = os.getenv("ALLOWED_ADMINS", "*")
    stt_url = os.getenv("STT_URL", "")
    tts_url = os.getenv("TTS_URL", "")
    try:
        temperature = float(os.getenv("OLLAMA_TEMPERATURE", "") or DEFAULT_TEMPERATURE)
    except ValueError:
        temperature = DEFAULT_TEMPERATURE

    webui_token = _resolve_webui_token()
    webui_port = WEBUI_PORT

    bot = OllamaSignalBot(
        phone_number=phone_number,
        signal_api_url=signal_api_url,
        ollama_url=ollama_url,
        ollama_model=ollama_model,
        system_prompt=system_prompt,
        allowed_senders=allowed_senders,
        allowed_admins=allowed_admins,
        temperature=temperature,
        stt_url=stt_url,
        tts_url=tts_url,
    )

    # Apply any persisted runtime configuration (overrides env defaults).
    bot.load_runtime_config()

    # Start the web UI in the same event loop.
    cleanup = await webui.start_server(bot, "0.0.0.0", webui_port, webui_token)
    logger.info(f"Web UI listening on port {webui_port}")

    try:
        await bot.run()
    except asyncio.CancelledError:
        logger.info("Shutting down...")
    finally:
        await cleanup()
        await bot.stop()


if __name__ == "__main__":
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    main_task = loop.create_task(main())

    # Cancel the main task on SIGINT/SIGTERM so shutdown is graceful.
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, main_task.cancel)
        except (NotImplementedError, RuntimeError):
            # Windows fallback: schedule the cancel thread-safely.
            signal.signal(sig, lambda *_: loop.call_soon_threadsafe(main_task.cancel))

    try:
        loop.run_until_complete(main_task)
    finally:
        loop.close()