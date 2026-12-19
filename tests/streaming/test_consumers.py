#
# Copyright 2026 The Dapr Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""Tests for stream consumer helpers."""

from __future__ import annotations

import asyncio
from threading import Event
from unittest.mock import MagicMock

import pytest

from dapr_agents.streaming.consumers import (
    InProcessQueueConsumer,
    PubSubStreamConsumer,
    PubSubStreamStartupError,
)
from dapr_agents.streaming.listeners import (
    InProcessQueueListener,
    register_in_process_queue,
    unregister_in_process_queue,
)
from dapr_agents.types.streaming import AgentStreamChunk, StreamChunkType


def _chunk(
    *,
    seq: int,
    typ: StreamChunkType = StreamChunkType.CONTENT_DELTA,
    root: str = "root-1",
    depth: int = 0,
) -> AgentStreamChunk:
    return AgentStreamChunk(
        sequence=seq,
        type=typ,
        agent="alice",
        workflow_instance_id="wf-1",
        turn=0,
        root_instance_id=root,
        depth=depth,
    )


@pytest.mark.asyncio
async def test_pubsub_consumer_reuses_successful_startup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    complete = _chunk(seq=1, typ=StreamChunkType.SESSION_COMPLETE)
    message = MagicMock()
    message.data.return_value = complete.model_dump(mode="json")
    subscription = MagicMock()
    subscription.__iter__.return_value = iter([message])
    client_context = MagicMock()
    subscribe = client_context.__enter__.return_value.subscribe
    subscribe.return_value = subscription
    monkeypatch.setattr("dapr.clients.DaprClient", lambda: client_context)

    consumer = PubSubStreamConsumer(
        pubsub_name="bus", topic="stream-topic", root_instance_id="root-1"
    )
    try:
        await consumer.astart()
        await consumer.astart()
        assert await asyncio.wait_for(anext(consumer), timeout=5) == complete
        with pytest.raises(StopAsyncIteration):
            await anext(consumer)
        subscribe.assert_called_once()
    finally:
        await consumer.aclose()


@pytest.mark.asyncio
async def test_pubsub_consumer_closed_before_startup_stops_iteration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client_factory = MagicMock()
    monkeypatch.setattr("dapr.clients.DaprClient", client_factory)
    consumer = PubSubStreamConsumer(
        pubsub_name="bus", topic="stream-topic", root_instance_id="root-1"
    )
    await consumer.aclose()

    with pytest.raises(StopAsyncIteration):
        await anext(consumer)
    assert [chunk async for chunk in consumer] == []
    client_factory.assert_not_called()


@pytest.mark.asyncio
async def test_pubsub_consumer_timeout_is_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release_subscribe = Event()
    subscription_closed = Event()
    subscription = MagicMock()
    subscription.close.side_effect = subscription_closed.set
    client_context = MagicMock()

    def subscribe(**_kwargs):
        assert release_subscribe.wait(timeout=5)
        return subscription

    client_context.__enter__.return_value.subscribe.side_effect = subscribe
    monkeypatch.setattr("dapr.clients.DaprClient", lambda: client_context)
    consumer = PubSubStreamConsumer(
        pubsub_name="bus", topic="stream-topic", root_instance_id="root-1"
    )
    wait_for_startup = MagicMock(return_value=False)
    monkeypatch.setattr(consumer._startup_complete, "wait", wait_for_startup)

    try:
        with pytest.raises(PubSubStreamStartupError, match="within 30s"):
            await anext(consumer)
        with pytest.raises(PubSubStreamStartupError, match="within 30s"):
            await anext(consumer)
        wait_for_startup.assert_called_once_with(30.0)

        release_subscribe.set()
        assert await asyncio.to_thread(subscription_closed.wait, 5)
        subscription.__iter__.assert_not_called()
        with pytest.raises(PubSubStreamStartupError, match="within 30s"):
            await consumer.astart()
    finally:
        release_subscribe.set()
        await consumer.aclose()


@pytest.mark.asyncio
async def test_in_process_consumer_yields_chunks() -> None:
    register_in_process_queue("consumer-1")
    try:
        listener = InProcessQueueListener(registry_key="consumer-1")
        listener.emit(_chunk(seq=1))
        listener.emit(_chunk(seq=2))
        listener.emit(_chunk(seq=3, typ=StreamChunkType.SESSION_COMPLETE))

        consumer = InProcessQueueConsumer(
            registry_key="consumer-1", root_instance_id="root-1"
        )
        seen: list[AgentStreamChunk] = []
        async for item in consumer:
            seen.append(item)
        await consumer.aclose()

        assert [c.sequence for c in seen] == [1, 2, 3]
        assert seen[-1].type is StreamChunkType.SESSION_COMPLETE
    finally:
        unregister_in_process_queue("consumer-1")


@pytest.mark.asyncio
async def test_in_process_consumer_filters_by_root() -> None:
    register_in_process_queue("consumer-2")
    try:
        listener = InProcessQueueListener(registry_key="consumer-2")
        listener.emit(_chunk(seq=1, root="root-a"))
        listener.emit(_chunk(seq=2, root="root-b"))
        listener.emit(
            _chunk(seq=3, root="root-a", typ=StreamChunkType.SESSION_COMPLETE)
        )

        consumer = InProcessQueueConsumer(
            registry_key="consumer-2", root_instance_id="root-a"
        )
        seen: list[AgentStreamChunk] = []
        async for item in consumer:
            seen.append(item)
        await consumer.aclose()

        assert [c.sequence for c in seen] == [1, 3]
    finally:
        unregister_in_process_queue("consumer-2")


@pytest.mark.asyncio
async def test_closing_old_in_process_consumer_preserves_replacement() -> None:
    registry_key = "consumer-replacement"
    register_in_process_queue(registry_key)
    try:
        old = InProcessQueueConsumer(
            registry_key=registry_key, root_instance_id="root-1"
        )
        unregister_in_process_queue(registry_key)
        queue = register_in_process_queue(registry_key)
        await old.aclose()

        listener = InProcessQueueListener(registry_key=registry_key)
        chunk = _chunk(seq=1)
        listener.emit(chunk)
        assert await asyncio.wait_for(queue.get(), timeout=5) == chunk
    finally:
        unregister_in_process_queue(registry_key)


@pytest.mark.asyncio
async def test_in_process_consumer_sentinel_terminates() -> None:
    """Producer unregisters mid-stream → consumer sees the sentinel and stops.

    Drives the consumer through an actual ``async for`` loop rather than
    just constructing and closing it. The previous version exercised
    register/unregister plumbing without ever iterating, so the sentinel
    termination path was untested.
    """

    register_in_process_queue("consumer-sentinel")
    try:
        listener = InProcessQueueListener(registry_key="consumer-sentinel")
        consumer = InProcessQueueConsumer(
            registry_key="consumer-sentinel", root_instance_id="root-1"
        )
        listener.emit(_chunk(seq=1))
        listener.emit(_chunk(seq=2))

        async def producer_closes_after_yield() -> None:
            # Yield control once so the consumer starts draining, then
            # unregister the queue. ``unregister_in_process_queue`` posts
            # the ``None`` sentinel, which should terminate the consumer.
            await asyncio.sleep(0)
            unregister_in_process_queue("consumer-sentinel")

        producer_task = asyncio.create_task(producer_closes_after_yield())
        seen: list[AgentStreamChunk] = []
        async for item in consumer:
            seen.append(item)
        await producer_task
        await consumer.aclose()

        assert [c.sequence for c in seen] == [1, 2]
    finally:
        # aclose() already unregistered; this is defensive for failure paths.
        unregister_in_process_queue("consumer-sentinel")


@pytest.mark.asyncio
async def test_in_process_consumer_nonroot_turn_complete_does_not_terminate() -> None:
    register_in_process_queue("consumer-4")
    try:
        listener = InProcessQueueListener(registry_key="consumer-4")
        listener.emit(_chunk(seq=1))
        # Sub-agent TURN_COMPLETE (depth > 0) should not terminate the iterator.
        listener.emit(_chunk(seq=2, typ=StreamChunkType.TURN_COMPLETE, depth=1))
        listener.emit(_chunk(seq=3, typ=StreamChunkType.SESSION_COMPLETE))

        consumer = InProcessQueueConsumer(
            registry_key="consumer-4", root_instance_id="root-1"
        )
        seen: list[AgentStreamChunk] = []
        async for item in consumer:
            seen.append(item)
        await consumer.aclose()

        assert [c.sequence for c in seen] == [1, 2, 3]
    finally:
        unregister_in_process_queue("consumer-4")
