"""Ollama chat, discovery, telemetry, and model-management operations."""

import logging
import math
import time

import httpx

from constants import MAX_DEPENDENCY_RESPONSE_BYTES, MAX_OUTPUT_LENGTH
from http_utils import get_json_limited, post_json_limited
from metrics import metrics

logger = logging.getLogger(__name__)


class OllamaMixin:
    @staticmethod
    def _metric(result: dict, key: str):
        value = result.get(key, 0)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            return 0
        return value

    @classmethod
    def _token_metric(cls, result: dict, key: str) -> int:
        value = cls._metric(result, key)
        if int(value) != value:
            return 0
        return int(value)

    async def _post_chat(self, payload: dict) -> dict:
        result = await post_json_limited(
            self.client,
            f"{self.ollama_url}/api/chat",
            payload,
            timeout=180.0,
            max_bytes=MAX_DEPENDENCY_RESPONSE_BYTES,
        )
        if not isinstance(result, dict):
            raise ValueError("Ollama chat response must be a JSON object")
        return result

    async def query_ollama(self, sender: str, prompt: str, voice: bool = False) -> str:
        if not self.ollama_model:
            metrics.inc("ollama_no_model_total")
            return (
                "⚠️ No model is currently loaded.\n\n"
                "Please pull a model on your Ollama server first:\n"
                "  e.g. ollama pull gemma4:latest\n\n"
                "Then set it with /model <name>, or restart the bot."
            )

        started = time.perf_counter()
        history_generation = self._history_generation(sender)
        self.metrics.inc("ollama_requests_total")
        try:
            self.conversations[sender].append({"role": "user", "content": prompt})
            self._persist_message(sender, "user", prompt)
            if len(self.conversations[sender]) > self.max_history * 2:
                self.conversations[sender] = self.conversations[sender][-(self.max_history * 2):]

            system = self.system_prompt
            if voice:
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

            logger.info("Querying Ollama (%s) Prompt length: %d", self.ollama_model, len(prompt))
            try:
                result = await self._post_chat(payload)
            except httpx.HTTPStatusError as exc:
                body = ""
                try:
                    bounded = exc.response.extensions.get("bounded_body")
                    if isinstance(bounded, bytes):
                        body = bounded.decode("utf-8", errors="replace").lower()
                    else:
                        body = exc.response.text.lower()
                except Exception:
                    pass
                model_related = exc.response.status_code == 404 or "model" in body
                if exc.response.status_code in (400, 404) and model_related:
                    old_model = self.ollama_model
                    await self.auto_detect_model()
                    if self.ollama_model and self.ollama_model != old_model:
                        payload["model"] = self.ollama_model
                        result = await self._post_chat(payload)
                    else:
                        raise
                else:
                    raise

            message = result.get("message")
            answer = message.get("content") if isinstance(message, dict) else None
            if not isinstance(answer, str) or not answer.strip():
                answer = "No response from model."
            self.total_prompt_tokens += self._token_metric(result, "prompt_eval_count")
            self.total_completion_tokens += self._token_metric(result, "eval_count")
            self._persist_token_counts()
            self.model_error = None
            self.model_needs_revalidation = False

            if len(answer) > MAX_OUTPUT_LENGTH:
                answer = answer[:MAX_OUTPUT_LENGTH] + "…"
            if self._history_generation(sender) == history_generation:
                self.conversations[sender].append({"role": "assistant", "content": answer})
                self._persist_message(sender, "assistant", answer)
            else:
                logger.info(
                    "Discarding late Ollama result from history after conversation reset"
                )
            logger.info("Ollama response length: %d", len(answer))
            if sender in self.verbose_users:
                answer += self._format_telemetry(result)
            self.metrics.inc("ollama_success_total")
            return answer
        except httpx.HTTPError as exc:
            self.metrics.inc("ollama_errors_total")
            self.model_needs_revalidation = True
            status = getattr(getattr(exc, "response", None), "status_code", None)
            self.model_error = (
                f"Ollama request failed (HTTP {status})"
                if status else "Ollama request failed"
            )
            logger.error("HTTP error querying Ollama: %s", exc)
            return "⚠️ Error communicating with Ollama. Please try again later."
        except Exception as exc:
            self.metrics.inc("ollama_errors_total")
            self.model_needs_revalidation = True
            self.model_error = "Unexpected response from Ollama"
            logger.error("Unexpected error querying Ollama: %s", exc)
            return "⚠️ Unexpected error while contacting Ollama. Please try again later."
        finally:
            self.metrics.observe(
                "ollama_latency_ms", (time.perf_counter() - started) * 1000.0
            )

    def _format_telemetry(self, result: dict) -> str:
        total_ns = self._metric(result, "total_duration")
        load_ns = self._metric(result, "load_duration")
        prompt_eval_count = self._token_metric(result, "prompt_eval_count")
        prompt_eval_ns = self._metric(result, "prompt_eval_duration")
        eval_count = self._token_metric(result, "eval_count")
        eval_ns = self._metric(result, "eval_duration")
        total_s = total_ns / 1e9
        load_s = load_ns / 1e9
        prompt_eval_s = prompt_eval_ns / 1e9
        eval_s = eval_ns / 1e9
        prompt_tps = prompt_eval_count / prompt_eval_s if prompt_eval_s > 0 else 0
        eval_tps = eval_count / eval_s if eval_s > 0 else 0
        return (
            f"\n\n─── Telemetry ───\n"
            f"  Model: {result.get('model', 'unknown')}\n"
            f"  Input tokens: {prompt_eval_count:,} ({prompt_eval_s:.2f}s | {prompt_tps:.1f} t/s)\n"
            f"  Output tokens: {eval_count:,} ({eval_s:.2f}s | {eval_tps:.1f} t/s)\n"
            f"  Model load: {load_s:.2f}s\n"
            f"  Total time: {total_s:.2f}s"
        )

    async def ollama_get(self, path: str) -> dict | list | None:
        try:
            data = await get_json_limited(
                self.client,
                f"{self.ollama_url}{path}",
                timeout=15.0,
                max_bytes=MAX_DEPENDENCY_RESPONSE_BYTES,
            )
            if not isinstance(data, (dict, list)):
                logger.error("Ollama API error (%s): expected JSON object or list", path)
                return None
            return data
        except Exception as exc:
            logger.error("Ollama API error (%s): %s", path, exc)
            return None

    async def ollama_post(self, path: str, payload: dict) -> dict | None:
        try:
            data = await post_json_limited(
                self.client,
                f"{self.ollama_url}{path}",
                payload,
                timeout=30.0,
                max_bytes=MAX_DEPENDENCY_RESPONSE_BYTES,
            )
            if not isinstance(data, dict):
                logger.error("Ollama API error (%s): expected JSON object", path)
                return None
            return data
        except Exception as exc:
            logger.error("Ollama API error (%s): %s", path, exc)
            return None

    @staticmethod
    def _ollama_models(data) -> list[dict]:
        """Return valid model objects from an Ollama list response."""
        if not isinstance(data, dict):
            return []
        models = data.get("models")
        if not isinstance(models, list):
            return []
        return [model for model in models if isinstance(model, dict)]

    @staticmethod
    def _model_matches(name: str, available: str) -> bool:
        """Match an Ollama model name, allowing an omitted ':latest' tag."""
        if name == available:
            return True
        if ":" not in name and f"{name}:latest" == available:
            return True
        if ":" not in available and f"{available}:latest" == name:
            return True
        return False

    def _record_model_error(self, message: str) -> None:
        self.model_error = message
        self.model_needs_revalidation = True
        metrics.inc("model_detection_failures_total")

    def _record_model_ready(self) -> None:
        self.model_error = None
        self.model_needs_revalidation = False
        self._model_retry_after = 0.0

    async def auto_detect_model(self):
        data = await self.ollama_get("/api/tags")
        if data is None:
            if self.ollama_model:
                self._record_model_error(
                    "Ollama unavailable; keeping configured model"
                )
                logger.warning(
                    "Could not reach Ollama to validate model. Keeping configured model."
                )
            else:
                self.ollama_model = ""
                self._record_model_error("Ollama unavailable")
                logger.error("Cannot reach Ollama server for model auto-detection.")
            return
        if not isinstance(data, dict):
            if self.ollama_model:
                self._record_model_error(
                    "Ollama returned malformed model data; keeping configured model"
                )
                logger.warning(
                    "Ollama returned malformed model data. Keeping configured model."
                )
            else:
                self.ollama_model = ""
                self._record_model_error("Ollama returned malformed model data")
                logger.error("Ollama returned malformed model data.")
            return

        raw_models = data.get("models")
        if not isinstance(raw_models, list):
            if self.ollama_model:
                self._record_model_error(
                    "Ollama returned malformed model data; keeping configured model"
                )
                logger.warning("Ollama response has no model list; keeping configured model.")
            else:
                self.ollama_model = ""
                self._record_model_error("Ollama returned malformed model data")
                logger.error("Ollama response has no model list.")
            return
        models = [
            model for model in self._ollama_models(data)
            if isinstance(model.get("name"), str) and model.get("name")
        ]
        if raw_models and not models:
            if self.ollama_model:
                self._record_model_error(
                    "Ollama returned malformed model entries; keeping configured model"
                )
                logger.warning("Ollama model list is malformed; keeping configured model.")
            else:
                self.ollama_model = ""
                self._record_model_error("Ollama returned malformed model data")
                logger.error("Ollama model list is malformed.")
            return
        available = [model["name"] for model in models]

        if self.ollama_model:
            matched = next(
                (
                    candidate for candidate in available
                    if self._model_matches(self.ollama_model, candidate)
                ),
                None,
            )
            if matched is not None:
                self.ollama_model = matched
                self._record_model_ready()
                logger.info("Configured model '%s' is available.", self.ollama_model)
                return
            previous = self.ollama_model
            logger.warning(
                "Configured model '%s' not found on server. Available: %s",
                self.ollama_model, available,
            )
        else:
            previous = ""

        logger.info("No valid model configured — attempting auto-detection...")
        if not models:
            self.ollama_model = ""
            self._record_model_error("No models available on Ollama")
            logger.error("No models available on the Ollama server. Pull a model first.")
            return
        self.ollama_model = models[0]["name"]
        if previous:
            metrics.inc("model_fallbacks_total")
            logger.warning(
                "Configured model '%s' unavailable; using '%s'",
                previous, self.ollama_model,
            )
        else:
            logger.info("Auto-detected model: '%s'", self.ollama_model)
        self._record_model_ready()

    async def get_available_models(self) -> list[dict]:
        data = await self.ollama_get("/api/tags")
        if not data:
            return []
        models = []
        for model in self._ollama_models(data):
            details = model.get("details") or {}
            if not isinstance(details, dict):
                details = {}
            name = model.get("name", "")
            if not isinstance(name, str) or not name:
                continue
            size = model.get("size", 0)
            if isinstance(size, bool) or not isinstance(size, (int, float)):
                size = 0
            quantization = details.get("quantization_level", "")
            if not isinstance(quantization, str):
                quantization = ""
            parameter_size = details.get("parameter_size", "")
            if not isinstance(parameter_size, str):
                parameter_size = ""
            models.append({
                "name": name,
                "size_gb": round(size / (1024 ** 3), 1),
                "quantization": quantization,
                "parameter_size": parameter_size,
            })
        return models

    async def pull_model(self, name: str) -> bool:
        name = (name or "").strip()
        if not name:
            return False
        try:
            async with self.client.stream(
                "POST",
                f"{self.ollama_url}/api/pull",
                json={"name": name, "stream": False},
                timeout=600.0,
            ) as response:
                # Only the status is needed; do not buffer a progress/result body.
                return response.status_code == 200
        except Exception as exc:
            logger.error("Model pull failed for '%s': %s", name, exc)
            return False
