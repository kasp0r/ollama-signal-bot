"""HTTP transport for signal-cli-rest-api."""

import logging

import httpx

from constants import MAX_DEPENDENCY_RESPONSE_BYTES, MAX_SIGNAL_MESSAGE_LENGTH
from http_utils import get_json_limited
from text_utils import format_for_signal

logger = logging.getLogger(__name__)


class SignalTransportMixin:
    async def send_message(self, recipient: str, message: str):
        message = format_for_signal(message)
        chunks = [
            message[i:i + MAX_SIGNAL_MESSAGE_LENGTH]
            for i in range(0, len(message), MAX_SIGNAL_MESSAGE_LENGTH)
        ]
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
            except Exception as exc:
                logger.error("Error sending message to %s: %s", recipient, exc)

    async def send_typing(self, recipient: str, stop: bool = False):
        url = f"{self.signal_api_url}/v1/typing-indicator/{self.phone_number}"
        try:
            if stop:
                await self.client.request(
                    "DELETE", url, json={"recipient": recipient}
                )
            else:
                await self.client.put(url, json={"recipient": recipient})
        except Exception:
            pass

    async def _receive_messages_result(self) -> tuple[list, bool]:
        """Poll Signal and report both messages and whether the poll succeeded."""
        url = f"{self.signal_api_url}/v1/receive/{self.phone_number}"
        try:
            messages = await get_json_limited(
                self.client,
                url,
                timeout=30.0,
                max_bytes=MAX_DEPENDENCY_RESPONSE_BYTES,
            )
            if not isinstance(messages, list):
                logger.error("Signal receive returned a non-list response")
                return [], False
            return messages, True
        except httpx.TimeoutException:
            return [], False
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 400:
                logger.warning("Receive failed (account not registered?)")
            else:
                logger.error("Error receiving messages: %s", exc)
            return [], False
        except Exception as exc:
            logger.error("Error receiving messages: %s", exc)
            return [], False

    async def receive_messages(self) -> list:
        """Poll for messages, preserving the historical list-only API."""
        messages, _ = await self._receive_messages_result()
        return messages

    async def unlink_account(self) -> bool:
        if not self.phone_number:
            return True
        number = self.phone_number
        try:
            response = await self.client.post(
                f"{self.signal_api_url}/v1/unregister/{number}", timeout=30.0
            )
            ok = response.status_code in (200, 204)
        except Exception as exc:
            logger.error("Failed to unlink account %s: %s", number, exc)
            return False
        if ok:
            self.phone_number = ""
            logger.info("Unlinked Signal account %s", number)
        return ok
