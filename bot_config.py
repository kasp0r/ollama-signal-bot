"""Runtime configuration validation and persistence."""

import json
import logging
import math
import os
import tempfile
from urllib.parse import urlsplit

from constants import MAX_HISTORY_LIMIT

logger = logging.getLogger(__name__)


class RuntimeConfigMixin:
    def _senders_to_str(self, senders) -> str:
        return "*" if senders is None else ",".join(sorted(senders))

    def _str_to_senders(self, value):
        value = str(value).strip()
        if value == "*" or not value:
            return None
        return {item.strip() for item in value.split(",") if item.strip()}

    def _apply_config(self, config: dict) -> None:
        """Apply a validated configuration without persisting it."""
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
            trim = getattr(self, "trim_history_to_limit", None)
            if callable(trim):
                trim()
        if "allowed_senders" in config:
            self.allowed_senders = self._str_to_senders(config["allowed_senders"])
        if "allowed_admins" in config:
            self.allowed_admins = self._str_to_senders(config["allowed_admins"])
        if "stt_url" in config:
            self.stt_url = str(config["stt_url"]).strip().rstrip("/")
        if "tts_url" in config:
            self.tts_url = str(config["tts_url"]).strip().rstrip("/")

    def get_runtime_config(self) -> dict:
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

    @staticmethod
    def _validate_http_url(name: str, value, *, allow_empty: bool = False) -> None:
        if not isinstance(value, str):
            raise ValueError(f"{name} must be a string")
        url = value.strip()
        if not url and allow_empty:
            return
        if not url or any(char.isspace() for char in url):
            raise ValueError(f"{name} must be a valid http:// or https:// URL")
        try:
            parsed = urlsplit(url)
            # Accessing port also validates malformed values such as ':abc'.
            _ = parsed.port
            if (
                parsed.scheme not in ("http", "https")
                or not parsed.hostname
                or parsed.query
                or parsed.fragment
            ):
                raise ValueError
        except ValueError:
            raise ValueError(f"{name} must be a valid http:// or https:// URL")

    @staticmethod
    def _validate_integer(name: str, value) -> int:
        if isinstance(value, bool):
            raise ValueError(f"{name} must be an integer")
        if isinstance(value, int):
            return value
        if isinstance(value, str):
            try:
                return int(value.strip())
            except ValueError:
                pass
        raise ValueError(f"{name} must be an integer")

    @staticmethod
    def _validate_number(name: str, value) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise ValueError(f"{name} must be a number")
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a number")
        if not math.isfinite(number):
            raise ValueError(f"{name} must be finite")
        return number

    @classmethod
    def _validate_runtime_config(cls, config: dict) -> None:
        """Validate config values without coercing nulls/lists into strings."""
        if not isinstance(config, dict):
            raise ValueError("configuration must be a JSON object")

        for key in ("ollama_model", "system_prompt", "allowed_senders", "allowed_admins"):
            if key in config and not isinstance(config[key], str):
                raise ValueError(f"{key} must be a string")

        for key in ("allowed_senders", "allowed_admins"):
            if key in config:
                entries = [
                    entry.strip()
                    for entry in config[key].split(",")
                    if entry.strip()
                ]
                if "*" in entries and len(entries) > 1:
                    raise ValueError(
                        f"{key} wildcard '*' cannot be combined with other values"
                    )

        if "temperature" in config:
            value = cls._validate_number("temperature", config["temperature"])
            if not 0.0 <= value <= 2.0:
                raise ValueError("temperature must be between 0.0 and 2.0")
        if "num_predict" in config:
            if cls._validate_integer("num_predict", config["num_predict"]) < 1:
                raise ValueError("num_predict must be at least 1")
        if "top_p" in config:
            value = cls._validate_number("top_p", config["top_p"])
            if not 0.0 < value <= 1.0:
                raise ValueError("top_p must be between 0.0 and 1.0")
        if "top_k" in config:
            if cls._validate_integer("top_k", config["top_k"]) < 1:
                raise ValueError("top_k must be at least 1")
        if "max_history" in config:
            value = cls._validate_integer("max_history", config["max_history"])
            if not 1 <= value <= MAX_HISTORY_LIMIT:
                raise ValueError(f"max_history must be between 1 and {MAX_HISTORY_LIMIT}")
        if "signal_api_url" in config:
            cls._validate_http_url("Signal API URL", config["signal_api_url"])
        if "ollama_url" in config:
            cls._validate_http_url("Ollama URL", config["ollama_url"])
        for key in ("stt_url", "tts_url"):
            if key in config:
                cls._validate_http_url(key, config[key], allow_empty=True)

    def apply_runtime_config(self, config: dict) -> None:
        self._validate_runtime_config(config)
        self._apply_config(config)
        self.save_runtime_config()

    def save_runtime_config(self) -> None:
        """Atomically persist settings so interruption cannot truncate the file."""
        temp_path = None
        try:
            directory = os.path.dirname(self.config_file)
            if directory:
                os.makedirs(directory, exist_ok=True)
            fd, temp_path = tempfile.mkstemp(prefix=".config-", dir=directory or ".")
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                json.dump(self.get_runtime_config(), file, indent=2)
            os.replace(temp_path, self.config_file)
            temp_path = None
        except OSError as exc:
            logger.warning("Could not persist runtime config: %s", exc)
        finally:
            if temp_path:
                try:
                    os.remove(temp_path)
                except OSError:
                    pass

    def load_runtime_config(self) -> None:
        try:
            with open(self.config_file, encoding="utf-8") as file:
                data = json.load(file)
        except FileNotFoundError:
            return
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Could not read persisted runtime config: %s", exc)
            return
        if not isinstance(data, dict):
            logger.warning("Ignoring persisted runtime config: expected a JSON object")
            return
        try:
            # Validate and apply each field independently: one stale or malformed
            # value must not prevent valid settings from taking effect.
            valid = {}
            for key, value in data.items():
                try:
                    self._validate_runtime_config({key: value})
                except (ValueError, TypeError) as exc:
                    logger.warning("Ignoring persisted config %s: %s", key, exc)
                    continue
                valid[key] = value
            # Empty values select auto-detection, an empty prompt/allowlist, or
            # disabled voice services.
            self._apply_config(valid)
        except (ValueError, TypeError) as exc:
            logger.warning("Ignoring invalid persisted runtime config: %s", exc)

    async def reset_runtime_config_and_detect_model(
        self, *, manage_dispatcher: bool = True
    ) -> None:
        """Reset settings and immediately validate/restore a usable model.

        When called from a broader reset, the caller can keep the dispatcher
        paused across the whole operation by passing manage_dispatcher=False.
        """
        dispatcher = getattr(self, "dispatcher", None) if manage_dispatcher else None
        if dispatcher is not None:
            dispatcher.pause()
        try:
            if dispatcher is not None:
                await dispatcher.drain()
            self.reset_runtime_config()
            try:
                await self.auto_detect_model()
            except Exception as exc:
                logger.warning("Could not auto-detect model after reset: %s", exc)
        finally:
            if dispatcher is not None:
                dispatcher.resume()

    def reset_runtime_config(self) -> None:
        self._apply_config(self._initial_config)
        try:
            os.remove(self.config_file)
        except FileNotFoundError:
            pass
        except OSError as exc:
            logger.warning("Could not remove persisted config: %s", exc)
        logger.info("Runtime configuration reset to defaults")
