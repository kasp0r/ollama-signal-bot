"""Voice-note download, transcription, synthesis, caching, and delivery."""

import base64
import hashlib
import io
import json
import logging
import math
import os
import tempfile
import time
import wave
from urllib.parse import quote

from constants import (
    AUDIO_CONTENT_TYPE_PREFIX,
    MAX_INPUT_LENGTH,
    SUPPORTED_AUDIO_TYPES,
)
from http_utils import post_json_limited
from metrics import metrics
from observability import message_id_var
from text_utils import (
    format_for_signal,
    split_sentences,
    truncate_signal_message,
)

logger = logging.getLogger(__name__)


def _validate_transcription(data) -> dict:
    if not isinstance(data, dict):
        raise ValueError("STT response must be a JSON object")
    text = data.get("text", "")
    if text is None:
        text = ""
    if not isinstance(text, str):
        raise ValueError("STT text must be a string")
    text = text.strip()[:MAX_INPUT_LENGTH]

    language = data.get("language", "en")
    if language is None or language == "":
        language = "en"
    if not isinstance(language, str) or len(language) > 32:
        raise ValueError("STT language must be a short string")

    duration = data.get("duration", 0.0)
    if (
        isinstance(duration, bool)
        or not isinstance(duration, (int, float))
        or not math.isfinite(float(duration))
        or not 0 <= float(duration) <= 24 * 60 * 60
    ):
        raise ValueError("STT duration must be a finite, non-negative number")

    too_long = data.get("too_long", False)
    if not isinstance(too_long, bool):
        raise ValueError("STT too_long must be a boolean")
    return {
        "text": text,
        "language": language,
        "duration": float(duration),
        "too_long": too_long,
    }


def _validate_wav_audio(audio: bytes, max_bytes: int) -> bytes:
    """Validate WAV bytes before they are cached or sent to Signal."""
    if len(audio) > max_bytes:
        raise ValueError("TTS audio exceeds the decoded size limit")
    if len(audio) < 12 or audio[:4] != b"RIFF" or audio[8:12] != b"WAVE":
        raise ValueError("TTS payload is not a WAV file")
    try:
        with wave.open(io.BytesIO(audio), "rb") as wav:
            if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
                raise ValueError("TTS WAV must be 16-bit mono")
            if not 8000 <= wav.getframerate() <= 48000:
                raise ValueError("TTS WAV sample rate is invalid")
            frames = wav.getnframes()
            if frames <= 0:
                raise ValueError("TTS WAV contains no audio frames")
            expected = frames * wav.getnchannels() * wav.getsampwidth()
            if expected > len(audio):
                raise ValueError("TTS WAV audio data is truncated")
            if len(wav.readframes(frames)) != expected:
                raise ValueError("TTS WAV audio data is truncated")
    except (OSError, EOFError, wave.Error) as exc:
        raise ValueError(f"invalid TTS WAV: {exc}") from exc
    return audio


def _decode_wav_audio(encoded, max_bytes: int) -> bytes:
    """Decode and validate a base64 WAV payload before caching/sending it."""
    if not isinstance(encoded, str) or not encoded:
        raise ValueError("TTS audio must be a non-empty base64 string")
    max_encoded = (max_bytes * 4 // 3) + 16
    if len(encoded) > max_encoded:
        raise ValueError("TTS audio exceeds the decoded size limit")
    audio = base64.b64decode(encoded, validate=True)
    return _validate_wav_audio(audio, max_bytes)


class VoiceMixin:
    def _voice_enabled(self) -> bool:
        return bool(self.stt_url and self.tts_url)

    def _find_audio_attachment(self, data_message: dict) -> dict | None:
        attachments = data_message.get("attachments") or []
        if not isinstance(attachments, list):
            return None
        for attachment in attachments:
            if not isinstance(attachment, dict):
                continue
            raw_content_type = attachment.get("contentType")
            if not isinstance(raw_content_type, str):
                continue
            content_type = raw_content_type.split(";", 1)[0].strip().lower()
            if content_type.startswith(AUDIO_CONTENT_TYPE_PREFIX) and content_type in SUPPORTED_AUDIO_TYPES:
                return attachment
        return None

    async def download_attachment(self, attachment_id: str) -> bytes | None:
        """Stream an attachment with a hard decoded-byte limit."""
        safe_id = quote(str(attachment_id), safe="")
        url = f"{self.signal_api_url}/v1/attachments/{safe_id}"
        chunks = []
        size = 0
        try:
            async with self.client.stream("GET", url, timeout=60.0) as response:
                response.raise_for_status()
                async for chunk in response.aiter_bytes():
                    size += len(chunk)
                    if size > self.max_audio_bytes:
                        logger.warning("Attachment %s exceeds %d bytes", attachment_id, self.max_audio_bytes)
                        return None
                    chunks.append(chunk)
            return b"".join(chunks)
        except Exception as exc:
            logger.error("Error downloading attachment %s: %s", attachment_id, exc)
            return None

    async def transcribe_audio(self, audio: bytes) -> dict | None:
        if not self.stt_url:
            return None
        started = time.perf_counter()
        metrics.inc("stt_requests_total")
        try:
            data = await post_json_limited(
                self.client,
                f"{self.stt_url}/transcribe",
                {
                    "audio": base64.b64encode(audio).decode("ascii"),
                    "max_duration": self.max_audio_seconds,
                },
                timeout=120.0,
                max_bytes=self.max_stt_response_bytes,
                headers={"X-Message-ID": message_id_var.get()},
            )
            result = _validate_transcription(data)
            metrics.inc("stt_success_total")
            return result
        except Exception as exc:
            metrics.inc("stt_errors_total")
            logger.error("STT transcription failed: %s", exc)
            return None
        finally:
            metrics.observe("stt_latency_ms", (time.perf_counter() - started) * 1000.0)

    async def synthesize_audio(self, text: str, language: str = "en") -> bytes | None:
        if not self.tts_url:
            return None
        cache_material = json.dumps(
            [self.tts_url, language, text],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        cache_key = hashlib.sha256(cache_material.encode("utf-8")).hexdigest()
        cache_path = os.path.join(self._tts_cache_dir(), f"{cache_key}.wav")

        try:
            with open(cache_path, "rb") as file:
                cached = file.read()
        except OSError:
            cached = None

        if cached is not None:
            try:
                audio = _validate_wav_audio(cached, self.max_tts_wav_bytes)
            except ValueError:
                # Remove corrupt/stale entries instead of forwarding them.
                self._tts_cache_drop(cache_path)
            else:
                metrics.inc("tts_cache_hits_total")
                try:
                    os.utime(cache_path, None)
                    self._tts_cache_touch(cache_path)
                except OSError:
                    pass
                self._prune_tts_cache(keep=cache_path)
                return audio

        metrics.inc("tts_cache_misses_total")
        started = time.perf_counter()
        metrics.inc("tts_requests_total")
        try:
            data = await post_json_limited(
                self.client,
                f"{self.tts_url}/synthesize",
                {"text": text, "language": language},
                timeout=120.0,
                max_bytes=self.max_tts_response_bytes,
                headers={"X-Message-ID": message_id_var.get()},
            )
            if not isinstance(data, dict):
                raise ValueError("TTS response must be a JSON object")
            audio = _decode_wav_audio(data.get("audio"), self.max_tts_wav_bytes)
            metrics.inc("tts_success_total")
            if len(audio) <= self.tts_cache_max_bytes:
                self._cache_tts_audio(cache_path, audio)
            return audio
        except Exception as exc:
            metrics.inc("tts_errors_total")
            logger.error("TTS synthesis failed: %s", exc)
            return None
        finally:
            metrics.observe("tts_latency_ms", (time.perf_counter() - started) * 1000.0)

    def _cache_tts_audio(self, cache_path: str, audio: bytes) -> None:
        """Atomically add a cache entry, then prune least-recently-used entries."""
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                prefix=".tts-", dir=os.path.dirname(cache_path), delete=False
            ) as file:
                temp_path = file.name
                file.write(audio)
            os.replace(temp_path, cache_path)
            temp_path = None
            self._tts_cache_record(cache_path, len(audio))
            self._prune_tts_cache(keep=cache_path)
        except OSError as exc:
            logger.warning("Could not cache TTS audio: %s", exc)
        finally:
            if temp_path:
                try:
                    os.remove(temp_path)
                except OSError:
                    pass

    def _tts_cache_ensure_index(self) -> None:
        cache_dir = self._tts_cache_dir()
        if (
            self._tts_cache_index is not None
            and getattr(self, "_tts_cache_index_dir", None) == cache_dir
        ):
            return
        self._tts_cache_index = {}
        self._tts_cache_total_bytes = 0
        self._tts_cache_index_dir = cache_dir
        self._tts_cache_writes = getattr(self, "_tts_cache_writes", 0)
        try:
            with os.scandir(cache_dir) as files:
                for entry in files:
                    if not entry.name.endswith(".wav") or not entry.is_file():
                        continue
                    stat = entry.stat()
                    self._tts_cache_index[entry.path] = (stat.st_size, stat.st_mtime)
                    self._tts_cache_total_bytes += stat.st_size
        except OSError as exc:
            logger.warning("Could not index TTS cache: %s", exc)

    def _tts_cache_record(self, cache_path: str, size: int) -> None:
        self._tts_cache_ensure_index()
        assert self._tts_cache_index is not None
        old_size = self._tts_cache_index.get(cache_path, (0, 0.0))[0]
        self._tts_cache_total_bytes += size - old_size
        try:
            mtime = os.stat(cache_path).st_mtime
        except OSError:
            mtime = 0.0
        self._tts_cache_index[cache_path] = (size, mtime)
        self._tts_cache_writes += 1
        metrics.gauge("tts_cache_bytes", self._tts_cache_total_bytes)
        if self._tts_cache_writes % 100 == 0:
            self._tts_cache_index = None

    def _tts_cache_touch(self, cache_path: str) -> None:
        if self._tts_cache_index is None:
            return
        entry = self._tts_cache_index.get(cache_path)
        if entry is None:
            return
        try:
            mtime = os.stat(cache_path).st_mtime
        except OSError:
            mtime = entry[1]
        self._tts_cache_index[cache_path] = (entry[0], mtime)

    def _tts_cache_drop(self, cache_path: str) -> None:
        try:
            os.remove(cache_path)
        except OSError:
            pass
        if self._tts_cache_index is not None:
            entry = self._tts_cache_index.pop(cache_path, None)
            if entry is not None:
                self._tts_cache_total_bytes = max(
                    0, self._tts_cache_total_bytes - entry[0]
                )
        metrics.gauge("tts_cache_bytes", self._tts_cache_total_bytes)

    def _prune_tts_cache(self, keep: str | None = None) -> None:
        self._tts_cache_ensure_index()
        assert self._tts_cache_index is not None
        entries = sorted(
            (mtime, size, path)
            for path, (size, mtime) in self._tts_cache_index.items()
        )
        for _, size, path in entries:
            if self._tts_cache_total_bytes <= self.tts_cache_max_bytes:
                break
            if path == keep:
                continue
            try:
                os.remove(path)
            except FileNotFoundError:
                self._tts_cache_total_bytes = max(
                    0, self._tts_cache_total_bytes - size
                )
                self._tts_cache_index.pop(path, None)
            except OSError:
                pass
            else:
                self._tts_cache_total_bytes = max(
                    0, self._tts_cache_total_bytes - size
                )
                self._tts_cache_index.pop(path, None)
        if (
            self._tts_cache_total_bytes > self.tts_cache_max_bytes
            and keep in self._tts_cache_index
        ):
            size = self._tts_cache_index[keep][0]
            try:
                os.remove(keep)
            except OSError:
                pass
            else:
                self._tts_cache_total_bytes = max(
                    0, self._tts_cache_total_bytes - size
                )
                self._tts_cache_index.pop(keep, None)
        metrics.gauge("tts_cache_bytes", self._tts_cache_total_bytes)

    def _tts_cache_dir(self) -> str:
        base = os.path.dirname(self.history_db_file) or "/tmp"
        if self.history_db_file == ":memory:":
            base = "/tmp"
        path = os.path.join(base, "tts-cache")
        try:
            os.makedirs(path, exist_ok=True)
        except OSError:
            path = "/tmp"
        return path

    async def send_voice(self, recipient: str, text: str, audio: bytes) -> bool:
        payload = {
            "message": truncate_signal_message(format_for_signal(text)),
            "number": self.phone_number,
            "recipients": [recipient],
            "base64_attachments": [
                "data:audio/wav;base64," + base64.b64encode(audio).decode("ascii")
            ],
        }
        try:
            response = await self.client.post(f"{self.signal_api_url}/v2/send", json=payload)
            response.raise_for_status()
            metrics.inc("voice_delivery_success_total")
            return True
        except Exception as exc:
            metrics.inc("voice_delivery_failures_total")
            logger.error("Error sending voice note to %s: %s", recipient, exc)
            return False

    async def send_voice_streamed(
        self, recipient: str, spoken: str, caption: str, language: str = "en"
    ):
        """Synthesize and send sentences incrementally with a text fallback signal."""
        sentences = split_sentences(spoken) or [spoken]
        sent_any = False
        for sentence in sentences:
            audio = await self.synthesize_audio(sentence, language=language)
            if not audio:
                if not sent_any:
                    return False
                continue
            delivered = await self.send_voice(
                recipient, caption if not sent_any else "", audio
            )
            if not delivered:
                if not sent_any:
                    return False
                continue
            sent_any = True
        return sent_any

    def _should_reply_voice(self, sender: str, is_voice: bool) -> bool:
        if not self._voice_enabled():
            return False
        mode = self.voice_users.get(sender, "echo")
        if mode == "off":
            return False
        if mode == "always":
            return True
        return is_voice
