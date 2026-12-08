"""Signal bot backed by Ollama, with conversation memory and voice notes."""

import asyncio
import logging
import os
import secrets
import signal
import time
from collections import defaultdict
from datetime import datetime, timezone

import httpx
from dotenv import load_dotenv

load_dotenv()

import webui
from bot_config import RuntimeConfigMixin
from commands import CommandMixin
from constants import (
    AUDIO_CONTENT_TYPE_PREFIX,
    DEFAULT_MESSAGE_QUEUE_SIZE,
    DEFAULT_MESSAGE_WORKERS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
    MAX_AUDIO_BYTES,
    MAX_AUDIO_SECONDS,
    MAX_AUDIO_SECONDS_LIMIT,
    MAX_DEPENDENCY_RESPONSE_BYTES,
    MAX_HISTORY,
    MAX_INPUT_LENGTH,
    MAX_OUTPUT_LENGTH,
    MAX_OUTPUT_TOKENS,
    MAX_SIGNAL_MESSAGE_LENGTH,
    MAX_SPOKEN_CHARS,
    MAX_STT_RESPONSE_BYTES,
    MAX_TTS_CACHE_BYTES,
    MAX_TTS_RESPONSE_BYTES,
    MAX_TTS_WAV_BYTES,
    RATE_LIMIT_MESSAGES,
    RATE_LIMIT_WINDOW_SECONDS,
    START_TIME,
    SUPPORTED_AUDIO_TYPES,
)
from dispatcher import MessageDispatcher
from history import HistoryMixin
from http_utils import get_json_limited
from metrics import metrics
from observability import configure_logging, message_id_var, new_message_id
from ollama_client import OllamaMixin
from signal_transport import SignalTransportMixin
from text_utils import format_for_signal, split_sentences, truncate_spoken
from voice import VoiceMixin

configure_logging()
logger = logging.getLogger(__name__)

# Public compatibility surface used by tests and external callers.
__all__ = [
    "AUDIO_CONTENT_TYPE_PREFIX",
    "CONFIG_FILE",
    "DEFAULT_STT_URL",
    "DEFAULT_TTS_URL",
    "HISTORY_DB_FILE",
    "MAX_AUDIO_SECONDS",
    "MAX_AUDIO_SECONDS_LIMIT",
    "MAX_HISTORY",
    "MAX_INPUT_LENGTH",
    "MAX_OUTPUT_LENGTH",
    "MAX_SIGNAL_MESSAGE_LENGTH",
    "MAX_SPOKEN_CHARS",
    "OllamaSignalBot",
    "RATE_LIMIT_MESSAGES",
    "RATE_LIMIT_WINDOW_SECONDS",
    "SUPPORTED_AUDIO_TYPES",
    "WEBUI_PORT",
    "WEBUI_TOKEN_FILE",
    "_resolve_webui_token",
    "_touch_heartbeat",
    "format_for_signal",
    "split_sentences",
    "truncate_spoken",
]

HEARTBEAT_FILE = "/tmp/ollama-signal-bot.heartbeat"
CONFIG_FILE = "/app/data/config.json"
HISTORY_DB_FILE = "/app/data/history.db"
DEFAULT_STT_URL = os.getenv("STT_URL", "")
DEFAULT_TTS_URL = os.getenv("TTS_URL", "")
WEBUI_TOKEN_FILE = "/app/data/webui-token"
WEBUI_PORT = 8000


def _polling_delay(failures: int) -> float:
    """Return the poll delay after consecutive receive failures."""
    if failures <= 0:
        return 1.0
    return min(30.0, 2.0 ** min(failures - 1, 5))


def _touch_heartbeat() -> None:
    try:
        with open(HEARTBEAT_FILE, "w") as file:
            file.write(".")
    except OSError:
        pass


def _resolve_webui_token() -> str:
    """Load or generate the Web UI token and persist it across restarts."""
    token = os.getenv("WEBUI_TOKEN", "")
    if token:
        logger.info("Web UI token loaded from WEBUI_TOKEN")
        return token
    try:
        with open(WEBUI_TOKEN_FILE, encoding="utf-8") as file:
            token = file.read().strip()
    except FileNotFoundError:
        token = ""
    except OSError as exc:
        logger.warning("Could not read web UI token file: %s", exc)
        token = ""
    generated = False
    if not token:
        token = secrets.token_urlsafe(32)
        generated = True
        try:
            directory = os.path.dirname(WEBUI_TOKEN_FILE)
            if directory:
                os.makedirs(directory, exist_ok=True)
            fd = os.open(
                WEBUI_TOKEN_FILE,
                os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
                0o600,
            )
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                file.write(token)
        except OSError as exc:
            logger.warning("Could not persist web UI token: %s", exc)

    # Tighten permissions on token files created by older versions too.
    try:
        os.chmod(WEBUI_TOKEN_FILE, 0o600)
    except OSError:
        pass
    if generated:
        logger.info("Web UI token: %s", token)
    else:
        logger.info("Web UI token loaded from %s", WEBUI_TOKEN_FILE)
    return token


class OllamaSignalBot(
    RuntimeConfigMixin,
    HistoryMixin,
    OllamaMixin,
    CommandMixin,
    SignalTransportMixin,
    VoiceMixin,
):
    """Coordinate configuration, messaging, history, Ollama, and voice services."""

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
        message_workers: int = DEFAULT_MESSAGE_WORKERS,
        message_queue_size: int = DEFAULT_MESSAGE_QUEUE_SIZE,
        max_audio_bytes: int = MAX_AUDIO_BYTES,
        tts_cache_max_bytes: int = MAX_TTS_CACHE_BYTES,
        max_stt_response_bytes: int = MAX_STT_RESPONSE_BYTES,
        max_tts_response_bytes: int = MAX_TTS_RESPONSE_BYTES,
        max_tts_wav_bytes: int = MAX_TTS_WAV_BYTES,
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
        self.max_audio_seconds = min(MAX_AUDIO_SECONDS, MAX_AUDIO_SECONDS_LIMIT)
        self.max_audio_bytes = max_audio_bytes
        self.tts_cache_max_bytes = tts_cache_max_bytes
        self.max_stt_response_bytes = max_stt_response_bytes
        self.max_tts_response_bytes = max_tts_response_bytes
        self.max_tts_wav_bytes = max_tts_wav_bytes
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.all_time_messages = 0
        self.metrics = metrics
        self.model_error: str | None = None
        self.model_needs_revalidation = False
        self._model_retry_after = 0.0
        self._readiness_cache: tuple[float, bool] = (0.0, False)
        self._rate_limit_ops = 0

        if allowed_senders.strip() == "*" or not allowed_senders.strip():
            self.allowed_senders: set[str] | None = None
            logger.info("Sender allowlist: OPEN (all senders allowed)")
        else:
            self.allowed_senders = {s.strip() for s in allowed_senders.split(",") if s.strip()}
            logger.info("Sender allowlist: %s", self.allowed_senders)
        if allowed_admins.strip() == "*" or not allowed_admins.strip():
            self.allowed_admins: set[str] | None = None
            logger.info("Admin allowlist: OPEN (every sender is an admin)")
        else:
            self.allowed_admins = {s.strip() for s in allowed_admins.split(",") if s.strip()}
            logger.info("Admin allowlist: %s", self.allowed_admins)

        self.conversations: dict[str, list[dict]] = defaultdict(list)
        self._history_generations: dict[str, int] = {}
        self.verbose_users: set[str] = set()
        self.voice_users: dict[str, str] = {}
        self._message_times: dict[str, list[float]] = defaultdict(list)
        self._tts_cache_index: dict[str, tuple[int, float]] | None = None
        self._tts_cache_index_dir: str | None = None
        self._tts_cache_total_bytes = 0
        self._tts_cache_writes = 0
        self.last_message_at: datetime | None = None
        self.last_message_sender: str | None = None
        self.dispatcher = MessageDispatcher(
            self.handle_message,
            workers=message_workers,
            queue_size=message_queue_size,
        )

        self._init_db()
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
            "stt_url": self.stt_url,
            "tts_url": self.tts_url,
        }
        logger.info("Bot phone number: %s", phone_number or "(auto-detect)")
        logger.info("Signal API: %s", signal_api_url)
        logger.info("Ollama: %s (model: %s)", ollama_url, ollama_model)

    def is_sender_allowed(self, sender: str) -> bool:
        return self.allowed_senders is None or sender in self.allowed_senders

    def is_admin(self, sender: str) -> bool:
        return self.allowed_admins is None or sender in self.allowed_admins

    def is_rate_limited(self, sender: str) -> bool:
        now = time.monotonic()
        self._rate_limit_ops += 1
        if self._rate_limit_ops % 100 == 0 or len(self._message_times) > 1000:
            cutoff = now - RATE_LIMIT_WINDOW_SECONDS
            stale = [
                key for key, timestamps in self._message_times.items()
                if not timestamps or timestamps[-1] <= cutoff
            ]
            for key in stale:
                self._message_times.pop(key, None)
        recent = [
            timestamp for timestamp in self._message_times[sender]
            if now - timestamp < RATE_LIMIT_WINDOW_SECONDS
        ]
        self._message_times[sender] = recent
        if len(recent) >= RATE_LIMIT_MESSAGES:
            return True
        recent.append(now)
        return False

    def get_status(self) -> dict:
        uptime = datetime.now(timezone.utc) - START_TIME
        return {
            "model": self.ollama_model or None,
            "uptime_seconds": int(uptime.total_seconds()),
            "active_chats": sum(1 for history in self.conversations.values() if history),
            "messages_in_memory": sum(len(history) for history in self.conversations.values()),
            "last_message_at": self.last_message_at.isoformat() if self.last_message_at else None,
            "last_message_sender": self.last_message_sender,
            "queued_messages": self.dispatcher.queued_messages,
            "message_workers": self.dispatcher.workers,
            "model_error": self.model_error,
            "model_needs_revalidation": self.model_needs_revalidation,
        }

    async def reset_all(self) -> bool:
        self.dispatcher.pause()
        try:
            # Let already-accepted messages finish before erasing state; reject
            # new work until the reset is complete.
            await self.dispatcher.drain()
            if self.phone_number and not await self.unlink_account():
                return False
            self._clear_all_history()
            self._clear_user_preferences()
            self._reset_usage_stats()
            await self.reset_runtime_config_and_detect_model(
                manage_dispatcher=False
            )
            self._message_times.clear()
            self.last_message_at = None
            self.last_message_sender = None
            logger.info("Installation reset to a fresh state")
            return True
        finally:
            self.dispatcher.resume()

    async def handle_message(self, envelope: dict):
        started = time.perf_counter()
        self.metrics.inc("messages_received_total")
        token = None
        if message_id_var.get() == "-":
            raw_id = envelope.get("id") if isinstance(envelope, dict) else None
            message_id = raw_id if isinstance(raw_id, str) and raw_id else new_message_id()
            token = message_id_var.set(message_id)
        try:
            await self._handle_message(envelope)
        except asyncio.CancelledError:
            raise
        except Exception:
            self.metrics.inc("messages_failed_total")
            raise
        finally:
            if token is not None:
                message_id_var.reset(token)
            self.metrics.observe(
                "message_processing_ms",
                (time.perf_counter() - started) * 1000.0,
            )

    async def _handle_message(self, envelope: dict):
        data_message = envelope.get("dataMessage")
        if not data_message:
            return
        message_text = data_message.get("message")
        if message_text is not None and not isinstance(message_text, str):
            logger.warning("Ignoring message with non-string text")
            return
        attachment = self._find_audio_attachment(data_message) if self._voice_enabled() else None
        is_voice = attachment is not None
        if not message_text and not is_voice:
            return

        sender = envelope.get("source", "unknown")
        if not isinstance(sender, str) or not sender.strip():
            logger.warning("Ignoring message with invalid sender")
            return
        sender = sender.strip()
        if data_message.get("groupInfo"):
            logger.info("Ignoring group message from %s", sender)
            return

        # Rate-limit every sender before doing work or emitting outbound
        # replies. Only the first unauthorized message in a window gets a
        # denial; the rest are silently dropped to avoid abuse amplification.
        limited = self.is_rate_limited(sender)
        first_in_window = len(self._message_times.get(sender, [])) == 1
        if not self.is_sender_allowed(sender):
            self.metrics.inc("messages_rejected_total")
            if not limited and first_in_window:
                logger.warning("Blocked message from unauthorized sender: %s", sender)
                await self.send_message(
                    sender,
                    "🚫 Access denied.\n\nYou are not authorized to use this bot. "
                    "Please contact the bot administrator to request access.",
                )
            return
        if limited:
            self.metrics.inc("messages_rate_limited_total")
            logger.warning("Rate-limited sender: %s", sender)
            return

        self.last_message_at = datetime.now(timezone.utc)
        self.last_message_sender = sender
        self.metrics.inc("messages_voice_total" if is_voice else "messages_text_total")
        logger.info(
            "Message received from %s (%s; length: %d)",
            sender, "voice" if is_voice else "text", len(message_text or ""),
        )

        await self.send_typing(sender)
        reply_language = "en"
        try:
            if is_voice:
                attachment_id = attachment.get("id") or attachment.get("filename")
                audio = await self.download_attachment(attachment_id) if attachment_id else None
                if audio is None:
                    await self.send_message(sender, "⚠️ Sorry, I couldn't download that voice note.")
                    return
                result = await self.transcribe_audio(audio)
                if result is None:
                    await self.send_message(sender, "🎤 Sorry, I couldn't understand that voice note. Please try again.")
                    return
                if result.get("too_long") or result["duration"] > self.max_audio_seconds:
                    duration = int(result["duration"])
                    await self.send_message(
                        sender,
                        f"🎤 That voice note is too long ({duration}s; "
                        f"max {self.max_audio_seconds}s). Please keep it shorter.",
                    )
                    return
                if not result["text"]:
                    await self.send_message(sender, "🎤 Sorry, I couldn't understand that voice note. Please try again.")
                    return
                message_text = result["text"]
                reply_language = result["language"] or "en"

            if len(message_text) > MAX_INPUT_LENGTH:
                message_text = message_text[:MAX_INPUT_LENGTH]
            reply_voice = self._should_reply_voice(sender, is_voice)
            command_response = await self.handle_command(sender, message_text.strip())
            if command_response is not None:
                await self.send_message(sender, command_response)
                return

            response = await self.query_ollama(sender, message_text, voice=reply_voice)
            if reply_voice:
                sent = await self.send_voice_streamed(
                    sender,
                    truncate_spoken(response),
                    response,
                    language=reply_language,
                )
                if not sent:
                    await self.send_message(sender, response)
            else:
                await self.send_message(sender, response)
        except Exception:
            self.metrics.inc("messages_failed_total")
            logger.exception("Error handling message")
            await self.send_message(
                sender,
                "⚠️ Sorry, I encountered an internal error. Please try again.",
            )
        finally:
            await self.send_typing(sender, stop=True)

    async def _fetch_dependency_json(self, url: str):
        try:
            return await get_json_limited(
                self.client,
                url,
                timeout=5.0,
                max_bytes=MAX_DEPENDENCY_RESPONSE_BYTES,
            )
        except Exception:
            return None

    async def check_dependencies(self) -> dict:
        status = {
            "signal_api": {"ok": False},
            "ollama": {"ok": False, "models": None, "version": None},
            "account": {"linked": False, "phone_number": None},
        }
        if self.stt_url:
            status["stt"] = {"ok": False}
        if self.tts_url:
            status["tts"] = {"ok": False}

        about_task = self._fetch_dependency_json(f"{self.signal_api_url}/v1/about")
        tags_task = self._fetch_dependency_json(f"{self.ollama_url}/api/tags")
        version_task = self._fetch_dependency_json(f"{self.ollama_url}/api/version")
        accounts_task = self._fetch_dependency_json(f"{self.signal_api_url}/v1/accounts")
        stt_task = (
            self._fetch_dependency_json(f"{self.stt_url}/health")
            if self.stt_url else None
        )
        tts_task = (
            self._fetch_dependency_json(f"{self.tts_url}/health")
            if self.tts_url else None
        )

        tasks = [about_task, tags_task, version_task, accounts_task]
        if stt_task is not None:
            tasks.append(stt_task)
        if tts_task is not None:
            tasks.append(tts_task)
        results = await asyncio.gather(*tasks)
        about, tags, version, accounts = results[:4]
        extra = iter(results[4:])

        if about is not None:
            if isinstance(about, dict):
                status["signal_api"]["ok"] = True
                if isinstance(about.get("version"), str):
                    status["signal_api"]["version"] = about["version"]
        if tags is not None:
            if isinstance(tags, dict):
                status["ollama"]["ok"] = True
                if isinstance(tags.get("models"), list):
                    status["ollama"]["models"] = len(tags["models"])
        if isinstance(version, dict) and isinstance(version.get("version"), str):
            status["ollama"]["version"] = version["version"]
        if isinstance(accounts, list):
            account = next(
                (
                    item.strip() for item in accounts
                    if isinstance(item, str) and item.strip()
                ),
                None,
            )
            if account:
                status["account"]["linked"] = True
                status["account"]["phone_number"] = account
        for name, configured in (("stt", bool(self.stt_url)), ("tts", bool(self.tts_url))):
            if not configured:
                continue
            health = next(extra)
            if health is None:
                continue
            if isinstance(health, dict):
                status[name]["ok"] = health.get("ok", True) is True
                for key in ("model", "voice"):
                    if isinstance(health.get(key), str):
                        status[name][key] = health[key]
        return status

    async def readiness(self) -> bool:
        """Return whether the bot can currently serve messages (cached 5s)."""
        now = time.monotonic()
        cached_at, cached = self._readiness_cache
        if now - cached_at < 5.0:
            return cached
        dependencies = await self.check_dependencies()
        ready = bool(
            dependencies["signal_api"]["ok"]
            and dependencies["ollama"]["ok"]
            and dependencies["account"]["linked"]
            and self.ollama_model
        )
        self._readiness_cache = (now, ready)
        return ready

    async def _revalidate_model_if_needed(self) -> None:
        if not (self.model_needs_revalidation or not self.ollama_model):
            return
        now = time.monotonic()
        if now < self._model_retry_after:
            return
        try:
            await self.auto_detect_model()
        except Exception:
            logger.exception("Model auto-detection failed")
            self.model_error = "Model auto-detection failed"
            self.model_needs_revalidation = True
        if self.model_needs_revalidation:
            self._model_retry_after = time.monotonic() + 5.0

    async def _wait_until_ready(self):
        while True:
            _touch_heartbeat()
            dependencies = await self.check_dependencies()
            if not dependencies["signal_api"]["ok"]:
                await asyncio.sleep(2)
                continue
            if not self.phone_number:
                self.phone_number = dependencies["account"]["phone_number"]
                if not self.phone_number:
                    await asyncio.sleep(2)
                    continue
                logger.info("Bot phone number: %s", self.phone_number)
            # Validate a configured model (falling back to auto-detection if
            # it is no longer available) and discover one when not configured.
            try:
                await self.auto_detect_model()
            except Exception:
                logger.exception("Model auto-detection failed")
                await asyncio.sleep(2)
                continue
            if not self.ollama_model:
                await asyncio.sleep(2)
                continue
            return

    async def run(self):
        await self.dispatcher.start()
        try:
            while True:
                await self._wait_until_ready()
                logger.info("Bot is running — polling for messages... (model: %s)", self.ollama_model or "NONE")
                poll_failures = 0
                while self.phone_number:
                    await self._revalidate_model_if_needed()
                    if not self.ollama_model:
                        _touch_heartbeat()
                        await asyncio.sleep(2)
                        continue
                    try:
                        messages, poll_ok = await self._receive_messages_result()
                        if poll_ok:
                            poll_failures = 0
                        else:
                            poll_failures += 1
                        for message in messages:
                            if not isinstance(message, dict):
                                continue
                            envelope = message.get("envelope", {})
                            if not isinstance(envelope, dict):
                                continue
                            if not await self.dispatcher.submit(envelope):
                                sender = envelope.get("source")
                                logger.warning("Message queue full; rejecting message from %s", sender)
                                if sender:
                                    await self.send_message(
                                        sender,
                                        "⚠️ The bot is busy right now. Please resend your message shortly.",
                                    )
                    except Exception:
                        poll_failures += 1
                        logger.exception("Error in polling loop")
                    _touch_heartbeat()
                    await asyncio.sleep(_polling_delay(poll_failures))
                logger.info("No linked Signal account — waiting to link...")
        finally:
            await self.dispatcher.stop(drain=True)

    async def stop(self):
        await self.dispatcher.stop()
        await self.client.aclose()


def _positive_int_env(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
        if value >= 1:
            return value
    except ValueError:
        pass
    logger.warning("Invalid %s; using %d", name, default)
    return default


async def main():
    bot = OllamaSignalBot(
        phone_number=os.getenv("SIGNAL_PHONE_NUMBER", ""),
        signal_api_url=os.getenv("SIGNAL_API_URL", "http://signal-api:8080"),
        ollama_url=os.getenv("OLLAMA_URL", "http://ollama:11434"),
        ollama_model=os.getenv("OLLAMA_MODEL", ""),
        system_prompt=os.getenv("SYSTEM_PROMPT", "You are a helpful assistant."),
        allowed_senders=os.getenv("ALLOWED_SENDERS", "*"),
        allowed_admins=os.getenv("ALLOWED_ADMINS", "*"),
        temperature=_temperature_from_env(),
        stt_url=os.getenv("STT_URL", ""),
        tts_url=os.getenv("TTS_URL", ""),
        message_workers=_positive_int_env("MESSAGE_WORKERS", DEFAULT_MESSAGE_WORKERS),
        message_queue_size=_positive_int_env("MESSAGE_QUEUE_SIZE", DEFAULT_MESSAGE_QUEUE_SIZE),
        max_audio_bytes=_positive_int_env("MAX_AUDIO_BYTES", MAX_AUDIO_BYTES),
        tts_cache_max_bytes=_positive_int_env("MAX_TTS_CACHE_BYTES", MAX_TTS_CACHE_BYTES),
    )
    bot.load_runtime_config()
    webui_token = _resolve_webui_token()
    cleanup = await webui.start_server(bot, "0.0.0.0", WEBUI_PORT, webui_token)
    logger.info("Web UI listening on port %d", WEBUI_PORT)
    try:
        await bot.run()
    except asyncio.CancelledError:
        logger.info("Shutting down...")
    finally:
        await cleanup()
        await bot.stop()


def _temperature_from_env() -> float:
    value = os.getenv("OLLAMA_TEMPERATURE", "")
    if not value:
        return DEFAULT_TEMPERATURE
    try:
        temperature = RuntimeConfigMixin._validate_number(
            "OLLAMA_TEMPERATURE", value
        )
        if not 0.0 <= temperature <= 2.0:
            raise ValueError("outside 0.0-2.0")
        return temperature
    except (TypeError, ValueError) as exc:
        logger.warning("Invalid OLLAMA_TEMPERATURE (%s); using %s", exc, DEFAULT_TEMPERATURE)
        return DEFAULT_TEMPERATURE


if __name__ == "__main__":
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    main_task = loop.create_task(main())
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, main_task.cancel)
        except (NotImplementedError, RuntimeError):
            signal.signal(sig, lambda *_: loop.call_soon_threadsafe(main_task.cancel))
    try:
        loop.run_until_complete(main_task)
    finally:
        loop.close()
