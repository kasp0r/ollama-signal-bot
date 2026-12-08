"""Signal slash-command handlers."""

import logging
from datetime import datetime, timezone

from constants import MAX_HISTORY_LIMIT, START_TIME

logger = logging.getLogger(__name__)


class CommandMixin:
    @staticmethod
    def _as_gb(value) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return 0.0
        return value / (1024 ** 3)

    @staticmethod
    def _details(model: dict) -> dict:
        details = model.get("details")
        return details if isinstance(details, dict) else {}

    def _match_model(self, name: str, available: list[str]) -> str | None:
        for candidate in available:
            if self._model_matches(name, candidate):
                return candidate
        return None

    async def cmd_help(self, sender: str) -> str:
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
        data = await self.ollama_get("/api/tags")
        if not isinstance(data, dict):
            return "⚠️ Could not retrieve models from Ollama."
        models = self._ollama_models(data)
        if not models:
            return "No models found on the Ollama server."
        lines = ["📦 *Available Models*\n"]
        for model in models:
            name = model.get("name", "unknown")
            if not isinstance(name, str):
                name = "unknown"
            details = self._details(model)
            size_gb = self._as_gb(model.get("size", 0))
            param_size = details.get("parameter_size", "")
            quant = details.get("quantization_level", "")
            detail = f"({param_size}" if param_size else ""
            if quant:
                detail += f", {quant}" if detail else f"({quant}"
            if detail:
                detail += ")"
            marker = " ← current" if name == self.ollama_model else ""
            lines.append(f"  • {name} [{size_gb:.1f} GB] {detail}{marker}")
        return "\n".join(lines)

    async def cmd_model(self, sender: str, args: str) -> str:
        if not args:
            return f"🤖 Current model: *{self.ollama_model}*"
        if not self.is_admin(sender):
            return "⛔ Only an admin can change the model."
        new_model = args.strip()
        data = await self.ollama_get("/api/tags")
        if data is not None:
            if not isinstance(data, dict):
                return "⚠️ Could not retrieve models from Ollama."
            available = [
                model.get("name", "") for model in self._ollama_models(data)
                if isinstance(model.get("name", ""), str)
            ]
            matched = self._match_model(new_model, available)
            if matched is None:
                return (
                    f"⚠️ Model '{new_model}' not found.\n\nAvailable models:\n"
                    + "\n".join(f"  • {name}" for name in available)
                )
            new_model = matched
        old_model = self.ollama_model
        self.apply_runtime_config({"ollama_model": new_model})
        logger.info("Model changed: %s → %s", old_model, new_model)
        return f"✅ Model switched: {old_model} → *{new_model}*"

    async def cmd_reset(self, sender: str) -> str:
        count = self.clear_sender_history(sender)
        logger.info("Conversation reset for %s (%d messages cleared)", sender, count)
        return f"🗑️ Conversation cleared ({count} messages removed)."

    async def cmd_version(self, sender: str) -> str:
        data = await self.ollama_get("/api/version")
        if not isinstance(data, dict):
            return "⚠️ Could not reach Ollama server."
        version = data.get("version", "unknown")
        if not isinstance(version, str):
            version = "unknown"
        return f"🏷️ Ollama version: *{version}*"

    async def cmd_heartbeat(self, sender: str) -> str:
        now = datetime.now(timezone.utc)
        uptime = now - START_TIME
        days = uptime.days
        hours, remainder = divmod(uptime.seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        dependencies = await self.check_dependencies()
        ollama_ok = dependencies["ollama"]["ok"]
        signal_ok = dependencies["signal_api"]["ok"]
        active_chats = sum(1 for history in self.conversations.values() if history)
        total_msgs = sum(len(history) for history in self.conversations.values())
        return (
            f"💓 *Bot Heartbeat*\n\n"
            f"⏱️ Uptime: {days}d {hours}h {minutes}m {seconds}s\n"
            f"🕐 Server time: {now.strftime('%Y-%m-%d %H:%M:%S UTC')}\n"
            f"🤖 Model: {self.ollama_model}\n\n"
            f"*Service Status:*\n"
            f"  Ollama: {'✅ Online' if ollama_ok else '❌ Offline'}\n"
            f"  Signal API: {'✅ Online' if signal_ok else '❌ Offline'}\n\n"
            f"*Stats:*\n"
            f"  Active chats: {active_chats}\n"
            f"  Messages in memory: {total_msgs}"
        )

    async def cmd_ps(self, sender: str) -> str:
        data = await self.ollama_get("/api/ps")
        if not isinstance(data, dict):
            return "⚠️ Could not retrieve running models."
        models = self._ollama_models(data)
        if not models:
            return "No models currently loaded."
        lines = ["⚡ *Running Models*\n"]
        for model in models:
            name = model.get("name", "unknown")
            if not isinstance(name, str):
                name = "unknown"
            size_gb = self._as_gb(model.get("size", 0))
            vram_gb = self._as_gb(model.get("size_vram", 0))
            expires = model.get("expires_at", "")
            lines.append(f"  • {name}")
            lines.append(f"    Size: {size_gb:.1f} GB | VRAM: {vram_gb:.1f} GB")
            if isinstance(expires, str) and expires:
                lines.append(f"    Expires: {expires}")
        return "\n".join(lines)

    async def cmd_show(self, sender: str, args: str) -> str:
        model_name = args.strip() if args else self.ollama_model
        data = await self.ollama_get("/api/tags")
        if data is not None:
            if not isinstance(data, dict):
                return "⚠️ Could not retrieve models from Ollama."
            available = [
                model.get("name", "") for model in self._ollama_models(data)
                if isinstance(model.get("name", ""), str)
            ]
            matched = self._match_model(model_name, available)
            if matched is None:
                return (
                    f"⚠️ Model '{model_name}' not found.\n\nAvailable models:\n"
                    + "\n".join(f"  • {name}" for name in available)
                )
            model_name = matched
        result = await self.ollama_post("/api/show", {"name": model_name})
        if not isinstance(result, dict) or not result:
            return f"⚠️ Could not get info for model '{model_name}'."
        details = result.get("details", {})
        params = result.get("model_info", {})
        license_text = result.get("license", "")
        if not isinstance(details, dict):
            details = {}
        if not isinstance(params, dict):
            params = {}
        if not isinstance(license_text, str):
            license_text = ""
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
        if params:
            arch = params.get("general.architecture", "")
            context = params.get(f"{arch}.context_length", params.get("llama.context_length", ""))
            if context:
                lines.append(f"  Context length: {context:,}" if isinstance(context, int) else f"  Context length: {context}")
        if license_text:
            short_license = license_text[:200].strip()
            if len(license_text) > 200:
                short_license += "..."
            lines.append(f"\n  License: {short_license}")
        return "\n".join(lines)

    async def cmd_history(self, sender: str) -> str:
        history = self.conversations[sender]
        if not history:
            return "📊 No conversation history. Start chatting!"
        user_msgs = sum(1 for message in history if message["role"] == "user")
        assistant_msgs = sum(1 for message in history if message["role"] == "assistant")
        total_chars = sum(len(message["content"]) for message in history)
        return (
            f"📊 *Conversation Stats*\n\n"
            f"  Your messages: {user_msgs}\n"
            f"  Bot responses: {assistant_msgs}\n"
            f"  Total characters: {total_chars:,}\n"
            f"  Memory limit: {self.max_history} pairs"
        )

    async def cmd_recent(self, sender: str, args: str) -> str:
        history = self.conversations[sender]
        if not history:
            return "📜 No conversation yet. Start chatting!"
        count = 5
        if args.strip():
            try:
                count = int(args.strip())
            except ValueError:
                return "⚠️ Please provide a valid number, e.g. /recent 10"
            if count < 1:
                return "⚠️ Number of messages must be at least 1."
            count = min(count, 20)
        recent = history[-count:]
        lines = [f"📜 Recent messages ({len(recent)}):"]
        for message in recent:
            role = "👤 You" if message["role"] == "user" else "🤖 Bot"
            content = " ".join(message["content"].split())
            if len(content) > 280:
                content = content[:280] + "…"
            lines.append(f"{role}: {content}")
        return "\n\n".join(lines)

    async def cmd_config(self, sender: str) -> str:
        if not self.is_admin(sender):
            return "⛔ Only an admin can view the configuration."
        senders = "OPEN (everyone)" if self.allowed_senders is None else ", ".join(sorted(self.allowed_senders))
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
        if value > MAX_HISTORY_LIMIT:
            return f"⚠️ Max history cannot exceed {MAX_HISTORY_LIMIT:,} pairs."
        old = self.max_history
        self.apply_runtime_config({"max_history": value})
        logger.info("MAX_HISTORY changed by %s: %d → %d", sender, old, value)
        return f"✅ Max history updated: {old} → *{value}* pairs."

    async def cmd_verbose(self, sender: str) -> str:
        if sender in self.verbose_users:
            self.verbose_users.discard(sender)
            logger.info("Verbose mode OFF for %s", sender)
            self._save_user_preferences(sender)
            return "🔇 Verbose mode *disabled*. Responses will no longer include telemetry."
        self.verbose_users.add(sender)
        self._save_user_preferences(sender)
        logger.info("Verbose mode ON for %s", sender)
        return (
            "🔊 Verbose mode *enabled*.\n\n"
            "Each response will now include:\n"
            "  • Input/output token counts\n"
            "  • Processing speed (tokens/sec)\n"
            "  • Model load time\n"
            "  • Total response time"
        )

    async def cmd_voice(self, sender: str, args: str) -> str:
        if not self._voice_enabled():
            return "🔇 Voice is disabled (no STT/TTS service configured)."
        arg = args.strip().lower()
        descriptions = {
            "echo": "echo (voice note → voice note, text → text)",
            "off": "off (always reply with text)",
            "always": "always (reply with voice even to text)",
        }
        if not arg:
            return f"🎤 Voice mode: *{descriptions[self.voice_users.get(sender, 'echo')]}*\n\nUsage: /voice <echo|off|always>"
        if arg not in descriptions:
            return "⚠️ Usage: /voice <echo|off|always>"
        self.voice_users[sender] = arg
        if arg == "echo":
            self.voice_users.pop(sender, None)
        self._save_user_preferences(sender)
        logger.info("Voice mode for %s set to '%s'", sender, arg)
        responses = {
            "echo": "echo — I'll reply in kind (voice to voice, text to text).",
            "off": "off — I'll always reply with text.",
            "always": "always — I'll reply with a voice note, even to text.",
        }
        return f"✅ Voice mode set to *{responses[arg]}*"

    async def handle_command(self, sender: str, text: str) -> str | None:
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
            logger.info("Command from %s: %s %s", sender, command, args)
            return await handler()
        return f"❓ Unknown command: {command}\nType /help for available commands."
