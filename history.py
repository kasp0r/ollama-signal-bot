"""SQLite-backed conversation history, preferences, and usage statistics."""

import logging
import os
import sqlite3
from datetime import datetime, timezone

logger = logging.getLogger(__name__)


class HistoryMixin:
    def _init_db(self) -> None:
        """Initialize the SQLite database and load persisted state."""
        self.db = None
        try:
            if self.history_db_file == ":memory:":
                self.db = sqlite3.connect(":memory:", check_same_thread=False)
            else:
                directory = os.path.dirname(self.history_db_file)
                if directory:
                    os.makedirs(directory, exist_ok=True)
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
            self.db.execute(
                "CREATE TABLE IF NOT EXISTS metadata ("
                "key TEXT PRIMARY KEY, "
                "value TEXT NOT NULL)"
            )
            self.db.execute(
                "CREATE TABLE IF NOT EXISTS user_preferences ("
                "sender TEXT PRIMARY KEY, "
                "voice_mode TEXT NOT NULL DEFAULT 'echo', "
                "verbose INTEGER NOT NULL DEFAULT 0)"
            )
            self.db.commit()
            self._load_metadata()
            self._load_history()
        except (OSError, sqlite3.Error) as exc:
            logger.warning("Could not initialize history DB; using in-memory only: %s", exc)
            self.db = None

    # ── metadata / usage counters ──────────────────────────────────

    def _load_metadata(self) -> None:
        if self.db is None:
            return
        try:
            rows = self.db.execute("SELECT key, value FROM metadata").fetchall()
            values = {key: value for key, value in rows}
            retained = self.db.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
        except sqlite3.Error as exc:
            logger.warning("Could not load usage metadata: %s", exc)
            return

        def nonnegative_int(key: str, default: int = 0) -> int:
            try:
                value = int(values.get(key, default))
                if value < 0:
                    raise ValueError("negative counter")
                return value
            except (TypeError, ValueError):
                logger.warning("Ignoring invalid usage counter %s", key)
                return default

        # Parse each counter independently so one corrupt value cannot discard
        # every other valid statistic.
        self.total_prompt_tokens = nonnegative_int("total_prompt_tokens")
        self.total_completion_tokens = nonnegative_int("total_completion_tokens")
        self.all_time_messages = max(
            nonnegative_int("all_time_messages"), retained
        )

    def _set_metadata(self, key: str, value) -> None:
        if self.db is None:
            return
        self.db.execute(
            "INSERT INTO metadata (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, str(value)),
        )

    def _persist_token_counts(self) -> None:
        if self.db is None:
            return
        try:
            self._set_metadata("total_prompt_tokens", self.total_prompt_tokens)
            self._set_metadata("total_completion_tokens", self.total_completion_tokens)
            self.db.commit()
        except sqlite3.Error as exc:
            logger.warning("Could not persist token counts: %s", exc)

    def _reset_usage_stats(self) -> None:
        self.all_time_messages = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        if self.db is None:
            return
        try:
            self._set_metadata("all_time_messages", 0)
            self._set_metadata("total_prompt_tokens", 0)
            self._set_metadata("total_completion_tokens", 0)
            self.db.commit()
        except sqlite3.Error as exc:
            logger.warning("Could not reset usage metadata: %s", exc)

    # ── preferences ────────────────────────────────────────────────

    def _load_user_preferences(self) -> None:
        if self.db is None:
            return
        try:
            rows = self.db.execute(
                "SELECT sender, voice_mode, verbose FROM user_preferences"
            ).fetchall()
        except sqlite3.Error:
            return
        for sender, voice_mode, verbose in rows:
            if voice_mode in ("echo", "off", "always") and voice_mode != "echo":
                self.voice_users[sender] = voice_mode
            if verbose:
                self.verbose_users.add(sender)

    def _save_user_preferences(self, sender: str) -> None:
        if self.db is None:
            return
        voice_mode = self.voice_users.get(sender, "echo")
        verbose = 1 if sender in self.verbose_users else 0
        try:
            self.db.execute(
                "INSERT INTO user_preferences (sender, voice_mode, verbose) "
                "VALUES (?, ?, ?) "
                "ON CONFLICT(sender) DO UPDATE SET "
                "voice_mode = excluded.voice_mode, verbose = excluded.verbose",
                (sender, voice_mode, verbose),
            )
            self.db.commit()
        except sqlite3.Error as exc:
            logger.warning("Could not persist preferences for %s: %s", sender, exc)

    def _clear_user_preferences(self) -> None:
        self.voice_users.clear()
        self.verbose_users.clear()
        if self.db is None:
            return
        try:
            self.db.execute("DELETE FROM user_preferences")
            self.db.commit()
        except sqlite3.Error as exc:
            logger.warning("Could not clear user preferences: %s", exc)

    # ── history ────────────────────────────────────────────────────

    def trim_history_to_limit(self) -> None:
        """Trim in-memory and persisted history to the current pair limit."""
        limit = self.max_history * 2
        conversations = getattr(self, "conversations", None)
        if conversations is not None:
            for sender in list(conversations):
                if len(conversations[sender]) > limit:
                    conversations[sender] = conversations[sender][-limit:]

        if self.db is None:
            return
        try:
            senders = [
                row[0] for row in self.db.execute(
                    "SELECT DISTINCT sender FROM messages"
                ).fetchall()
            ]
            for sender in senders:
                self.db.execute(
                    "DELETE FROM messages WHERE sender = ? AND id NOT IN ("
                    "SELECT id FROM messages WHERE sender = ? ORDER BY id DESC LIMIT ?)",
                    (sender, sender, limit),
                )
            self.db.commit()
        except sqlite3.Error as exc:
            logger.warning("Could not trim history DB: %s", exc)

    def _load_history(self) -> None:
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
        self._load_user_preferences()
        self.trim_history_to_limit()

    def _persist_message(self, sender: str, role: str, content: str) -> None:
        self.all_time_messages = getattr(self, "all_time_messages", 0) + 1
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
            self._set_metadata("all_time_messages", self.all_time_messages)
            self.db.commit()
        except sqlite3.Error as exc:
            logger.warning("Could not persist message: %s", exc)

    def _history_generation(self, sender: str) -> int:
        return getattr(self, "_history_generations", {}).get(sender, 0)

    def _clear_sender_db(self, sender: str) -> None:
        if self.db is None:
            return
        try:
            self.db.execute("DELETE FROM messages WHERE sender = ?", (sender,))
            self.db.commit()
        except sqlite3.Error as exc:
            logger.warning("Could not clear history for %s: %s", sender, exc)

    def clear_sender_history(self, sender: str) -> int:
        # Invalidate any in-flight Ollama result for this sender. Otherwise a
        # late response can recreate an assistant-only conversation after the
        # user/history has already been cleared from the Web UI.
        generations = getattr(self, "_history_generations", None)
        if generations is not None:
            generations[sender] = generations.get(sender, 0) + 1
        count = len(self.conversations.get(sender, []))
        self.conversations[sender].clear()
        self._clear_sender_db(sender)
        return count

    def _clear_all_history(self) -> None:
        self.conversations.clear()
        if self.db is not None:
            try:
                self.db.execute("DELETE FROM messages")
                self.db.commit()
            except sqlite3.Error as exc:
                logger.warning("Could not clear history DB: %s", exc)

    # ── stats ──────────────────────────────────────────────────────

    def get_stats(self, limit: int | None = None, offset: int = 0) -> dict:
        """Return retained per-user stats, with optional SQL pagination."""
        offset = max(0, int(offset or 0))
        if limit is not None:
            limit = max(0, int(limit))

        per_user = {}
        total_messages = 0
        active_users = 0
        used_db = False
        if self.db is not None:
            try:
                total_messages = self.db.execute(
                    "SELECT COUNT(*) FROM messages"
                ).fetchone()[0]
                active_users = self.db.execute(
                    "SELECT COUNT(DISTINCT sender) FROM messages"
                ).fetchone()[0]
                if total_messages:
                    used_db = True
                    if limit is None:
                        rows = self.db.execute(
                            "SELECT sender, COUNT(*) FROM messages "
                            "GROUP BY sender ORDER BY sender"
                        ).fetchall()
                    else:
                        rows = self.db.execute(
                            "SELECT sender, COUNT(*) FROM messages "
                            "GROUP BY sender ORDER BY sender LIMIT ? OFFSET ?",
                            (limit, offset),
                        ).fetchall()
                    per_user = {
                        sender: {"messages": count} for sender, count in rows
                    }
            except sqlite3.Error:
                used_db = False

        if not used_db:
            per_user_all = {
                sender: {"messages": len(messages)}
                for sender, messages in self.conversations.items() if messages
            }
            items = sorted(per_user_all.items())
            total_messages = sum(item["messages"] for _, item in items)
            active_users = len(items)
            if limit is not None:
                items = items[offset:offset + limit]
            per_user = dict(items)

        page_limit = active_users if limit is None else limit
        return {
            # Retained messages (bounded by max_history); kept for compatibility.
            "total_messages": total_messages,
            "active_users": active_users,
            "all_time_messages": max(
                getattr(self, "all_time_messages", 0), total_messages
            ),
            "total_tokens_in": self.total_prompt_tokens,
            "total_tokens_out": self.total_completion_tokens,
            "per_user": per_user,
            "per_user_total": active_users,
            "limit": page_limit,
            "offset": offset,
        }
