"""Shared limits and defaults for the Ollama Signal bot."""

import os
from datetime import datetime, timezone

START_TIME = datetime.now(timezone.utc)

MAX_HISTORY = 50
MAX_HISTORY_LIMIT = 10000
MAX_SIGNAL_MESSAGE_LENGTH = 4096
MAX_INPUT_LENGTH = 4000
MAX_OUTPUT_LENGTH = 4000
MAX_OUTPUT_TOKENS = 1024
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_P = 0.9
DEFAULT_TOP_K = 40
RATE_LIMIT_MESSAGES = 10
RATE_LIMIT_WINDOW_SECONDS = 60

AUDIO_CONTENT_TYPE_PREFIX = "audio/"
MAX_AUDIO_SECONDS = max(1, int(os.getenv("MAX_AUDIO_SECONDS", "120")))
MAX_AUDIO_SECONDS_LIMIT = max(1, int(os.getenv("MAX_AUDIO_SECONDS_LIMIT", "300")))
MAX_AUDIO_BYTES = 25 * 1024 * 1024
MAX_STT_RESPONSE_BYTES = int(os.getenv("MAX_STT_RESPONSE_BYTES", str(64 * 1024)))
MAX_TTS_WAV_BYTES = int(os.getenv("MAX_TTS_WAV_BYTES", str(75 * 1024 * 1024)))
MAX_TTS_RESPONSE_BYTES = int(
    os.getenv(
        "MAX_TTS_RESPONSE_BYTES",
        str(MAX_TTS_WAV_BYTES * 4 // 3 + 1024 * 1024),
    )
)
MAX_DEPENDENCY_RESPONSE_BYTES = int(
    os.getenv("MAX_DEPENDENCY_RESPONSE_BYTES", str(8 * 1024 * 1024))
)
MAX_SPOKEN_CHARS = 800
MAX_TTS_CACHE_BYTES = 256 * 1024 * 1024
SUPPORTED_AUDIO_TYPES = {
    "audio/ogg", "audio/opus", "audio/mpeg", "audio/mp4", "audio/aac",
    "audio/m4a", "audio/x-m4a", "audio/wav", "audio/x-wav", "audio/amr",
}

DEFAULT_MESSAGE_WORKERS = 4
DEFAULT_MESSAGE_QUEUE_SIZE = 100
