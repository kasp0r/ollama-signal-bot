"""Small bounded-response helpers for internal HTTP services."""

import json


class ResponseTooLarge(Exception):
    """Raised when a response exceeds the configured byte budget."""


async def _read_json_response(response, max_bytes: int):
    chunks = []
    size = 0
    async for chunk in response.aiter_bytes():
        size += len(chunk)
        if size > max_bytes:
            raise ResponseTooLarge(f"response exceeded {max_bytes} bytes")
        chunks.append(chunk)
    body = b"".join(chunks)
    # Keep a bounded error body available to callers that need to distinguish
    # (for example) a missing model from other HTTP 400 responses.
    response.extensions["bounded_body"] = body
    response.raise_for_status()
    try:
        return json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid JSON response: {exc}") from exc


async def get_json_limited(client, url: str, *, timeout: float, max_bytes: int):
    """GET JSON while bounding the decompressed response body in memory."""
    async with client.stream("GET", url, timeout=timeout) as response:
        return await _read_json_response(response, max_bytes)


async def post_json_limited(
    client,
    url: str,
    payload: dict,
    *,
    timeout: float,
    max_bytes: int,
    headers: dict | None = None,
):
    """POST JSON while bounding the decompressed response body in memory."""
    async with client.stream(
        "POST", url, json=payload, timeout=timeout, headers=headers
    ) as response:
        return await _read_json_response(response, max_bytes)
