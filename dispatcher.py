"""Bounded asynchronous message dispatch with per-sender ordering."""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable

from metrics import metrics
from observability import message_id_var, new_message_id

logger = logging.getLogger(__name__)

MessageHandler = Callable[[dict], Awaitable[None]]


class MessageDispatcher:
    """Dispatch messages to a fixed worker pool.

    Different senders can be processed concurrently. Messages from the same
    sender share a lock, preserving conversation order and preventing history
    races. A bounded queue provides explicit backpressure instead of allowing
    unbounded memory growth while Ollama or a voice service is slow.
    """

    def __init__(self, handler: MessageHandler, workers: int = 4, queue_size: int = 100):
        if workers < 1:
            raise ValueError("workers must be at least 1")
        if queue_size < 1:
            raise ValueError("queue_size must be at least 1")
        self.handler = handler
        self.workers = workers
        self.queue_size = queue_size
        self._queue: asyncio.Queue[dict] | None = None
        self._tasks: list[asyncio.Task] = []
        self._sender_locks: dict[str, list] = {}
        self._accepting = True
        self._active_workers = 0

    @property
    def queued_messages(self) -> int:
        return self._queue.qsize() if self._queue is not None else 0

    def pause(self) -> None:
        """Stop accepting new envelopes before a state-reset operation."""
        self._accepting = False

    def resume(self) -> None:
        self._accepting = True

    async def start(self) -> None:
        if self._tasks:
            return
        self._accepting = True
        self._queue = asyncio.Queue(maxsize=self.queue_size)
        self._tasks = [
            asyncio.create_task(self._worker(), name=f"signal-message-worker-{i}")
            for i in range(self.workers)
        ]

    async def submit(self, envelope: dict) -> bool:
        """Queue an envelope, returning False when paused or the queue is full."""
        if self._queue is None:
            raise RuntimeError("dispatcher is not running")
        if not self._accepting:
            return False
        try:
            self._queue.put_nowait(envelope)
            metrics.gauge("queue_depth", self._queue.qsize())
            return True
        except asyncio.QueueFull:
            return False

    async def drain(self) -> None:
        """Wait until all currently queued messages have finished (for tests/shutdown)."""
        if self._queue is not None:
            await self._queue.join()

    async def stop(self, drain: bool = False, timeout: float = 5.0) -> None:
        """Stop workers, optionally giving accepted messages time to finish."""
        try:
            if drain and self._tasks and self._queue is not None:
                try:
                    await asyncio.wait_for(self.drain(), timeout=timeout)
                except asyncio.TimeoutError:
                    logger.warning("Timed out draining message queue; cancelling workers")
        finally:
            tasks, self._tasks = self._tasks, []
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            self._queue = None
            self._sender_locks.clear()

    async def _worker(self) -> None:
        assert self._queue is not None
        while True:
            envelope = await self._queue.get()
            metrics.gauge("queue_depth", self._queue.qsize())
            raw_id = envelope.get("id") if isinstance(envelope, dict) else None
            message_id = (
                raw_id if isinstance(raw_id, str) and raw_id else new_message_id()
            )
            token = message_id_var.set(message_id)
            started = time.perf_counter()
            sender = str(envelope.get("source") or "unknown")
            entry = self._sender_locks.get(sender)
            if entry is None:
                entry = [asyncio.Lock(), 0]
                self._sender_locks[sender] = entry
            entry[1] += 1
            self._active_workers += 1
            metrics.gauge("active_workers", self._active_workers)
            try:
                async with entry[0]:
                    await self.handler(envelope)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Unhandled error in message worker")
            finally:
                entry[1] -= 1
                if entry[1] == 0:
                    self._sender_locks.pop(sender, None)
                self._active_workers -= 1
                metrics.gauge("active_workers", self._active_workers)
                message_id_var.reset(token)
                metrics.observe(
                    "dispatcher_message_ms",
                    (time.perf_counter() - started) * 1000.0,
                )
                metrics.gauge("queue_depth", self._queue.qsize())
                self._queue.task_done()
