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

"""Lifecycle initialization and HTTP handling for agent streams."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from types import ModuleType, SimpleNamespace
from typing import Any, Callable, Optional
from unittest.mock import MagicMock

import pytest
from httpx import ASGITransport, AsyncClient
from dapr.ext.workflow import MCPToolDef
from fastapi import FastAPI

from dapr_agents.agents.configs import AgentMCPConfig
from dapr_agents.agents.durable import DurableAgent
from dapr_agents.streaming.consumers import (
    PubSubStreamConsumer,
    PubSubStreamStartupError,
)
from dapr_agents.streaming.listeners import (
    _get_in_process_queue,
    register_in_process_queue,
    unregister_in_process_queue,
)
from dapr_agents.tool.executor import AgentToolExecutor
from dapr_agents.types import AgentError
from dapr_agents.types.activation import ActivationContext
from dapr_agents.types.streaming import AgentStreamChunk, StreamChunkType
from dapr_agents.workflow.runners.agent import AgentRunner


class _StreamConsumer:
    def __init__(
        self,
        events: list[str],
        chunks: Optional[list[AgentStreamChunk]] = None,
    ) -> None:
        self.events = events
        self.closed = False
        self._chunks = iter(chunks or [])

    async def astart(self) -> None:
        self.events.append("consumer-start")

    async def aclose(self) -> None:
        if not self.closed:
            self.events.append("consumer-close")
            self.closed = True

    def __aiter__(self) -> "_StreamConsumer":
        return self

    async def __anext__(self) -> AgentStreamChunk:
        try:
            return next(self._chunks)
        except StopIteration:
            raise StopAsyncIteration


def _make_agent_state(
    events: list[str],
    *,
    mcp_enabled: bool = True,
    server_names: Optional[list[str]] = None,
) -> DurableAgent:
    agent = object.__new__(DurableAgent)
    agent.name = "stream-lifecycle-agent"
    agent._mcp_config = AgentMCPConfig(enabled=mcp_enabled)
    agent._mcp_tools_connected = False
    agent._discovered_mcpserver_names = list(server_names or [])
    agent.tool_executor = AgentToolExecutor(tools=[])
    agent.execution = SimpleNamespace(tool_choice=None)
    agent._infra = None
    agent._approvals_possible = False
    agent._activations = []
    agent._activation_window_open = True
    agent._started = False
    agent.instrumentor = None
    return agent


def _make_agent(
    events: list[str],
    *,
    mcp_enabled: bool = True,
    server_names: Optional[list[str]] = None,
) -> DurableAgent:
    agent = _make_agent_state(
        events,
        mcp_enabled=mcp_enabled,
        server_names=server_names,
    )

    def start() -> None:
        if agent._started:
            events.append("agent-start-existing")
            raise RuntimeError("already started")
        agent._started = True
        events.append("agent-start")

    def stop() -> None:
        if agent._started:
            events.append("agent-stop")
        agent._started = False

    agent.start = start
    agent.stop = stop
    return agent


def _make_borrowed_runtime_agent(
    events: list[str],
    runtime: Any,
) -> DurableAgent:
    agent = _make_agent_state(events)
    agent._runtime = runtime
    agent._runtime_owned = False
    agent._registered = True
    agent.configuration = None
    agent._infra = SimpleNamespace(registry_state=None)
    agent._hooks = None
    return agent


def _make_runner(
    events: list[str],
    *,
    on_schedule: Optional[Callable[[], None]] = None,
    consumer_chunks: Optional[list[AgentStreamChunk]] = None,
) -> tuple[AgentRunner, list[_StreamConsumer]]:
    runner = AgentRunner(
        wf_client=MagicMock(),
        client_factory=lambda: MagicMock(),
    )
    consumers: list[_StreamConsumer] = []

    def build_consumer(**_kwargs: Any) -> _StreamConsumer:
        consumer = _StreamConsumer(events, list(consumer_chunks or []))
        consumers.append(consumer)
        return consumer

    async def schedule_workflow(*_args: Any, **_kwargs: Any) -> str:
        events.append("workflow-schedule")
        if on_schedule is not None:
            on_schedule()
        return "stream-instance"

    runner._build_stream_consumer = build_consumer
    runner.discover_entry = MagicMock(return_value=lambda: None)
    runner.run_workflow_async = schedule_workflow
    return runner, consumers


async def _drain_stream(runner: AgentRunner, agent: DurableAgent) -> None:
    async for _ in runner.run_stream(
        agent,
        payload={"task": "test"},
        listener={"type": "in_process"},
    ):
        pass


async def _consume(stream: Any) -> None:
    async for _ in stream:
        pass


def _mcp_tool(server_name: str = "tool-server") -> MCPToolDef:
    return MCPToolDef(
        name="lookup",
        description="Look up a value.",
        input_schema={
            "type": "object",
            "properties": {"key": {"type": "string"}},
            "required": ["key"],
        },
        server_name=server_name,
        call_tool_workflow=f"dapr.internal.mcp.{server_name}.CallTool.lookup",
    )


def _stream_chunk() -> AgentStreamChunk:
    return AgentStreamChunk(
        sequence=1,
        type=StreamChunkType.CONTENT_DELTA,
        agent="stream-lifecycle-agent",
        workflow_instance_id="stream-instance",
        turn=0,
        root_instance_id="stream-instance",
    )


def _install_mcp_client(
    monkeypatch: pytest.MonkeyPatch,
    client_type: type,
) -> None:
    module = ModuleType("dapr.ext.workflow.aio")
    module.DaprMCPClient = client_type
    monkeypatch.setitem(sys.modules, module.__name__, module)


def test_run_stream_initializes_tools_and_activation_before_schedule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    connect_calls: list[str] = []

    class FakeDaprMCPClient:
        def __init__(self, **_kwargs: Any) -> None:
            self.connected: list[str] = []

        async def connect(self, server_name: str) -> None:
            connect_calls.append(server_name)
            events.append(f"mcp-connect:{server_name}")
            self.connected.append(server_name)

        def get_all_tools(self) -> list[MCPToolDef]:
            return [_mcp_tool()]

        def get_connected_servers(self) -> list[str]:
            return self.connected

    _install_mcp_client(monkeypatch, FakeDaprMCPClient)

    agent = _make_agent(events, server_names=["tool-server"])
    activation_contexts: list[ActivationContext] = []
    closer_calls: list[int] = []

    def activate(context: ActivationContext) -> Callable[[], None]:
        events.append("activation")
        activation_contexts.append(context)
        return lambda: closer_calls.append(1)

    agent.add_activation(activate)

    def assert_initialized() -> None:
        assert agent.tool_executor.get_tool("lookup") is not None
        assert agent.execution.tool_choice == "auto"
        assert len(activation_contexts) == 1

    runner, consumers = _make_runner(events, on_schedule=assert_initialized)
    stream = runner.run_stream(
        agent,
        payload={"task": "test"},
        listener={"type": "in_process"},
    )

    assert events == []
    asyncio.run(_consume(stream))

    assert events == [
        "mcp-connect:tool-server",
        "agent-start",
        "activation",
        "consumer-start",
        "workflow-schedule",
        "consumer-close",
    ]
    assert activation_contexts[0].app is None
    assert connect_calls == ["tool-server"]
    assert len(consumers) == 1
    assert consumers[0].closed
    assert closer_calls == []

    asyncio.run(_drain_stream(runner, agent))

    assert connect_calls == ["tool-server"]
    assert len(activation_contexts) == 1
    assert agent.tool_executor.get_tool("lookup") is not None
    assert agent.tool_executor.get_tool_names() == ["lookup"]
    assert events[-4:] == [
        "agent-start-existing",
        "consumer-start",
        "workflow-schedule",
        "consumer-close",
    ]
    assert len(consumers) == 2
    assert all(consumer.closed for consumer in consumers)
    assert closer_calls == []

    runner.shutdown(agent)

    assert closer_calls == [1]
    assert not agent._started


def test_closing_stream_early_only_closes_stream_consumer() -> None:
    events: list[str] = []
    closer_calls: list[int] = []
    agent = _make_agent(events)
    agent.add_activation(lambda _context: lambda: closer_calls.append(1))
    runner, consumers = _make_runner(
        events,
        consumer_chunks=[_stream_chunk()],
    )

    async def consume_one_chunk() -> None:
        stream = runner.run_stream(
            agent,
            payload={"task": "test"},
            listener={"type": "in_process"},
        )
        chunk = await anext(stream)

        assert chunk.sequence == 1
        assert len(consumers) == 1
        assert not consumers[0].closed
        assert closer_calls == []
        assert agent._started

        await stream.aclose()

    asyncio.run(consume_one_chunk())

    assert consumers[0].closed
    assert closer_calls == []
    assert agent._started

    runner.shutdown(agent)

    assert closer_calls == [1]
    assert not agent._started


@pytest.mark.parametrize("existing_registration", [False, True])
def test_cancelling_first_iteration_during_schedule(
    existing_registration: bool,
) -> None:
    events: list[str] = []
    agent = _make_agent(events, mcp_enabled=False)
    runner = AgentRunner(wf_client=MagicMock(), client_factory=lambda: MagicMock())
    runner.discover_entry = MagicMock(return_value=lambda: None)
    registry_key = "stream-schedule-cancellation"

    async def cancel_first_iteration() -> None:
        scheduling = asyncio.Event()
        release_schedule = asyncio.Event()
        original_queue = (
            register_in_process_queue(registry_key) if existing_registration else None
        )

        async def schedule_workflow(*_args: Any, **_kwargs: Any) -> str:
            scheduling.set()
            await release_schedule.wait()
            return "stream-instance"

        runner.run_workflow_async = schedule_workflow
        stream = runner.run_stream(
            agent,
            payload={"task": "test"},
            instance_id="stream-instance",
            listener={"type": "in_process", "registry_key": registry_key},
        )
        first = asyncio.create_task(anext(stream))
        try:
            await asyncio.wait_for(scheduling.wait(), timeout=5)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            await stream.aclose()
            if original_queue is not None:
                assert _get_in_process_queue(registry_key) is original_queue
                assert original_queue.empty()
            else:
                with pytest.raises(LookupError, match="No in-process queue"):
                    _get_in_process_queue(registry_key)
            assert agent._started
        finally:
            release_schedule.set()
            if not first.done():
                first.cancel()
                await asyncio.gather(first, return_exceptions=True)
            await stream.aclose()
            unregister_in_process_queue(registry_key)

    try:
        asyncio.run(cancel_first_iteration())
    finally:
        runner.shutdown(agent)


@pytest.mark.asyncio
async def test_run_stream_does_not_schedule_after_pubsub_startup_failure(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    agent = _make_agent([], mcp_enabled=False)
    workflow_client = MagicMock()
    workflow_client.schedule_new_workflow.return_value = "stream-instance"
    runner = AgentRunner(wf_client=workflow_client, client_factory=MagicMock)
    runner.discover_entry = MagicMock(return_value=lambda: None)
    dapr_client = MagicMock()
    startup_error = ConnectionError("subscription initialization failed")
    dapr_client.__enter__.return_value.subscribe.side_effect = startup_error
    monkeypatch.setattr("dapr.clients.DaprClient", lambda: dapr_client)
    consumer = PubSubStreamConsumer(
        pubsub_name="bus", topic="stream-topic", root_instance_id="stream-instance"
    )
    monkeypatch.setattr(runner, "_build_stream_consumer", lambda **_kwargs: consumer)
    stream = runner.run_stream(
        agent,
        payload={"task": "test"},
        instance_id="stream-instance",
        listener={"type": "pubsub", "pubsub_name": "bus", "topic": "stream-topic"},
    )
    try:
        with pytest.raises(PubSubStreamStartupError, match="stream-topic") as exc_info:
            await asyncio.wait_for(anext(stream), timeout=5)
        assert exc_info.value.__cause__ is startup_error
        assert consumer._stop_event.is_set()
        workflow_client.schedule_new_workflow.assert_not_called()
        dapr_client.__exit__.assert_called_once()
        (startup_log,) = (
            record
            for record in caplog.records
            if record.name == "dapr_agents.streaming.consumers"
        )
        assert startup_log.levelno == logging.WARNING
        assert startup_log.exc_info is None
    finally:
        await stream.aclose()
        runner.shutdown(agent)


@pytest.mark.asyncio
async def test_run_stream_closes_consumer_when_startup_is_cancelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    agent = _make_agent(events, mcp_enabled=False)
    runner, consumers = _make_runner(events)
    startup_entered = asyncio.Event()

    async def block_startup(_consumer: _StreamConsumer) -> None:
        startup_entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(_StreamConsumer, "astart", block_startup)
    stream = runner.run_stream(agent, listener={"type": "in_process"})
    first = asyncio.create_task(anext(stream))
    try:
        await asyncio.wait_for(startup_entered.wait(), timeout=5)
        first.cancel("stream startup cancelled")
        with pytest.raises(asyncio.CancelledError, match="stream startup cancelled"):
            await first
        (consumer,) = consumers
        assert consumer.closed
        assert "workflow-schedule" not in events
    finally:
        if not first.done():
            first.cancel()
            await asyncio.gather(first, return_exceptions=True)
        await stream.aclose()
        runner.shutdown(agent)


@pytest.mark.parametrize("media_type", ["text/event-stream", "application/x-ndjson"])
@pytest.mark.asyncio
async def test_serve_reports_pubsub_startup_failure(
    monkeypatch: pytest.MonkeyPatch, media_type: str
) -> None:
    agent = _make_agent([], mcp_enabled=False)
    workflow_client = MagicMock()
    workflow_client.get_workflow_state.return_value = SimpleNamespace(
        runtime_status="RUNNING"
    )
    runner = AgentRunner(wf_client=workflow_client, client_factory=MagicMock)
    runner.discover_entry = MagicMock(return_value=lambda: None)
    runner._wire_pubsub_routes = MagicMock()
    runner._wire_http_routes = MagicMock()
    dapr_client = MagicMock()
    subscribe = dapr_client.__enter__.return_value.subscribe
    subscribe.side_effect = ConnectionError("subscription initialization failed")
    monkeypatch.setattr("dapr.clients.DaprClient", lambda: dapr_client)
    app = runner.serve(agent, app=FastAPI())
    agent._infra = SimpleNamespace(
        message_bus_name="bus", stream_topic_name=lambda _instance_id: "stream-topic"
    )

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            start = await client.post(
                "/agent/run/stream",
                headers={"Accept": media_type},
                json={
                    "task": "test",
                    "listener": {
                        "type": "pubsub",
                        "pubsub_name": "bus",
                        "topic": "stream-topic",
                    },
                },
            )
            reattach = await client.get(
                "/agent/instances/stream-instance/stream",
                headers={"Accept": media_type},
            )

        # A start request is already in the streaming response when startup fails.
        assert start.status_code == 200
        assert start.headers["content-type"].startswith(media_type)
        if media_type == "text/event-stream":
            event, data, end = start.text.split("\n", maxsplit=2)
            assert event == "event: error"
            assert data.startswith("data: ")
            assert end == "\n"
            chunk = json.loads(data.removeprefix("data: "))
        else:
            chunk = start.json()
        assert chunk["type"] == StreamChunkType.ERROR.value
        assert "stream-topic" in chunk["error"]["message"]

        # Reattach opens its subscription before starting the streaming response.
        assert reattach.status_code == 503
        assert reattach.headers["content-type"] == "application/json"
        assert reattach.json() == {"detail": "The Pub/Sub stream is unavailable."}
        workflow_client.schedule_new_workflow.assert_not_called()
        assert subscribe.call_count == 2
        assert dapr_client.__exit__.call_count == 2
    finally:
        runner.shutdown(agent)


def test_run_stream_propagates_mcp_failure_before_hosting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    class FailingDaprMCPClient:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        async def connect(self, server_name: str) -> None:
            events.append(f"mcp-connect:{server_name}")
            raise ConnectionError("MCP unavailable")

        def get_all_tools(self) -> list[MCPToolDef]:
            return []

        def get_connected_servers(self) -> list[str]:
            return []

    _install_mcp_client(monkeypatch, FailingDaprMCPClient)

    agent = _make_agent(events, server_names=["tool-server"])
    activation_calls: list[int] = []
    agent.add_activation(lambda _context: activation_calls.append(1))
    runner, consumers = _make_runner(events)

    with pytest.raises(AgentError, match="Failed to connect to MCPServer"):
        asyncio.run(_drain_stream(runner, agent))

    assert events == ["mcp-connect:tool-server"]
    assert activation_calls == []
    assert consumers == []
    assert agent not in runner._managed_agents
    assert not agent._started

    runner.shutdown()


def test_failed_activation_does_not_shutdown_borrowed_runtime() -> None:
    events: list[str] = []
    runtime = MagicMock()
    runtime.start.side_effect = RuntimeError("already running")
    agent = _make_borrowed_runtime_agent(events, runtime)

    def fail_activation(_context: ActivationContext) -> None:
        raise ValueError("activation unavailable")

    agent.add_activation(fail_activation)
    runner, consumers = _make_runner(events)

    with pytest.raises(RuntimeError, match="failed during hosting"):
        asyncio.run(_drain_stream(runner, agent))

    runtime.start.assert_called_once_with()
    runtime.shutdown.assert_not_called()
    assert not agent._started
    assert agent not in runner._managed_agents
    assert id(agent) not in runner._activated_agent_ids
    assert consumers == []
    assert "workflow-schedule" not in events

    runner.shutdown()
    runtime.shutdown.assert_not_called()


def test_run_stream_rolls_back_failed_activation_and_can_retry() -> None:
    events: list[str] = []
    activation_calls: list[ActivationContext] = []
    closer_calls: list[int] = []
    agent = _make_agent(events)

    def activate(context: ActivationContext) -> Optional[Callable[[], None]]:
        activation_calls.append(context)
        events.append("activation")
        if len(activation_calls) == 1:
            raise ValueError("activation unavailable")
        return lambda: closer_calls.append(1)

    agent.add_activation(activate)
    runner, consumers = _make_runner(events)

    with pytest.raises(RuntimeError, match="failed during hosting"):
        asyncio.run(_drain_stream(runner, agent))

    assert events == ["agent-start", "activation", "agent-stop"]
    assert consumers == []
    assert agent not in runner._managed_agents
    assert id(agent) not in runner._activated_agent_ids

    asyncio.run(_drain_stream(runner, agent))

    assert len(activation_calls) == 2
    assert events[-5:] == [
        "agent-start",
        "activation",
        "consumer-start",
        "workflow-schedule",
        "consumer-close",
    ]
    assert closer_calls == []

    runner.shutdown(agent)
    assert closer_calls == [1]


@pytest.mark.parametrize(
    ("mcp_enabled", "server_names"),
    [
        (False, ["ignored-server"]),
        (True, []),
    ],
)
def test_run_stream_handles_disabled_or_empty_discovery(
    monkeypatch: pytest.MonkeyPatch,
    mcp_enabled: bool,
    server_names: list[str],
) -> None:
    events: list[str] = []

    class UnexpectedDaprMCPClient:
        def __init__(self, **_kwargs: Any) -> None:
            raise AssertionError("MCP client should not be created")

    _install_mcp_client(monkeypatch, UnexpectedDaprMCPClient)

    agent = _make_agent(
        events,
        mcp_enabled=mcp_enabled,
        server_names=server_names,
    )
    runner, consumers = _make_runner(events)

    asyncio.run(_drain_stream(runner, agent))

    assert agent._mcp_tools_connected
    assert "workflow-schedule" in events
    assert len(consumers) == 1
    assert consumers[0].closed

    runner.shutdown(agent)


def test_stream_after_serve_keeps_original_activation_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    class UnexpectedDaprMCPClient:
        def __init__(self, **_kwargs: Any) -> None:
            raise AssertionError("MCP client should not be created")

    _install_mcp_client(monkeypatch, UnexpectedDaprMCPClient)

    agent = _make_agent(events)
    activation_contexts: list[ActivationContext] = []
    closer_calls: list[int] = []

    def activate(context: ActivationContext) -> Callable[[], None]:
        activation_contexts.append(context)
        return lambda: closer_calls.append(1)

    agent.add_activation(activate)
    runner, consumers = _make_runner(events)
    runner._wire_pubsub_routes = MagicMock()
    runner._wire_http_routes = MagicMock()
    runner._mount_service_routes = MagicMock()
    runner._mount_hitl_routes = MagicMock()
    app = FastAPI()

    assert runner.serve(agent, app=app) is app
    asyncio.run(_drain_stream(runner, agent))

    assert len(activation_contexts) == 1
    assert activation_contexts[0].app is app
    assert len(consumers) == 1
    assert consumers[0].closed
    assert closer_calls == []
    assert agent._started

    runner.shutdown(agent)

    assert closer_calls == [1]
    assert not agent._started
