"""Plain-text formatting and spoken-reply helpers."""

import re

from constants import MAX_SIGNAL_MESSAGE_LENGTH, MAX_SPOKEN_CHARS


def format_for_signal(text: str) -> str:
    """Convert Markdown-formatted text to clean plain text for Signal."""
    text = re.sub(r"```\w*\n?", "", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"\*{3}(.+?)\*{3}", r"\1", text)
    text = re.sub(r"_{3}(.+?)_{3}", r"\1", text)
    text = re.sub(r"\*{2}(.+?)\*{2}", r"\1", text)
    text = re.sub(r"_{2}(.+?)_{2}", r"\1", text)
    text = re.sub(r"(?<!\w)\*(.+?)\*(?!\w)", r"\1", text)
    text = re.sub(r"(?<!\w)_(.+?)_(?!\w)", r"\1", text)
    text = re.sub(r"~~(.+?)~~", r"\1", text)
    text = re.sub(r"^#{1,6}\s+(.+)$", lambda m: m.group(1).upper(), text, flags=re.MULTILINE)
    text = re.sub(r"^[\s]*([-*_]){3,}\s*$", "─" * 30, text, flags=re.MULTILINE)
    text = re.sub(r"^(\s*)[-*+]\s+", r"\1• ", text, flags=re.MULTILINE)
    text = re.sub(r"^(\s*)\d+\.\s+", r"\1", text, flags=re.MULTILINE)
    text = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"[Image: \1]", text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", text)
    text = re.sub(r"^>\s?", "│ ", text, flags=re.MULTILINE)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def truncate_signal_message(
    text: str, limit: int = MAX_SIGNAL_MESSAGE_LENGTH
) -> str:
    """Trim formatted Signal text to the transport's message-size limit."""
    if len(text) <= limit:
        return text
    if limit < 1:
        return ""
    return text[:limit - 1].rstrip() + "…"


def split_sentences(text: str) -> list[str]:
    """Split text at sentence-ending punctuation followed by whitespace."""
    text = text.strip()
    if not text:
        return []
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]


def truncate_spoken(text: str, limit: int = MAX_SPOKEN_CHARS) -> str:
    """Trim spoken output at a sentence or word boundary."""
    if len(text) <= limit:
        return text
    window = text[:limit]
    sentences = split_sentences(window)
    if len(sentences) > 1:
        trimmed = " ".join(sentences[:-1]).strip()
        if trimmed:
            return trimmed
    cut = window.rsplit(" ", 1)[0].strip()
    return (cut or window).rstrip() + "…"
