"""Tests for bounded, ordered, concurrent Signal message dispatch."""

import asyncio

from dispatcher import MessageDispatcher


def test_dispatcher_preserves_per_sender_order():
    async def run():
        events = []

        async def handler(envelope):
            name = envelope["name"]
            events.append(f"start:{name}")
            if name == "first":
                await asyncio.sleep(0.02)
            events.append(f"end:{name}")

        dispatcher = MessageDispatcher(handler, workers=2, queue_size=10)
        await dispatcher.start()
        try:
            assert await dispatcher.submit({"source": "+1", "name": "first"})
            assert await dispatcher.submit({"source": "+1", "name": "second"})
            await asyncio.wait_for(dispatcher.drain(), timeout=1)
        finally:
            await dispatcher.stop()

        assert events == ["start:first", "end:first", "start:second", "end:second"]

    asyncio.run(run())


def test_dispatcher_processes_different_senders_concurrently():
    async def run():
        started = set()
        both_started = asyncio.Event()
        release = asyncio.Event()

        async def handler(envelope):
            started.add(envelope["source"])
            if len(started) == 2:
                both_started.set()
            await release.wait()

        dispatcher = MessageDispatcher(handler, workers=2, queue_size=10)
        await dispatcher.start()
        try:
            await dispatcher.submit({"source": "+1"})
            await dispatcher.submit({"source": "+2"})
            await asyncio.wait_for(both_started.wait(), timeout=1)
            assert started == {"+1", "+2"}
            release.set()
            await asyncio.wait_for(dispatcher.drain(), timeout=1)
        finally:
            await dispatcher.stop()

    asyncio.run(run())


def test_dispatcher_applies_bounded_queue_backpressure():
    async def run():
        started = asyncio.Event()
        release = asyncio.Event()

        async def handler(envelope):
            started.set()
            await release.wait()

        dispatcher = MessageDispatcher(handler, workers=1, queue_size=1)
        await dispatcher.start()
        try:
            assert await dispatcher.submit({"source": "+1", "id": 1})
            await asyncio.wait_for(started.wait(), timeout=1)
            assert await dispatcher.submit({"source": "+1", "id": 2})
            assert not await dispatcher.submit({"source": "+1", "id": 3})
            release.set()
            await asyncio.wait_for(dispatcher.drain(), timeout=1)
        finally:
            await dispatcher.stop()

    asyncio.run(run())


def test_dispatcher_graceful_stop_finishes_accepted_messages():
    async def run():
        completed = []

        async def handler(envelope):
            await asyncio.sleep(0.01)
            completed.append(envelope["id"])

        dispatcher = MessageDispatcher(handler, workers=1, queue_size=2)
        await dispatcher.start()
        await dispatcher.submit({"source": "+1", "id": 1})
        await dispatcher.submit({"source": "+1", "id": 2})
        await dispatcher.stop(drain=True, timeout=1)
        assert completed == [1, 2]

    asyncio.run(run())
