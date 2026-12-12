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

"""Tests for the opt-in A2A server (``AgentRunner.serve(a2a=True)``)."""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

pytest.importorskip("a2a")

from a2a.server.context import ServerCallContext  # noqa: E402
from a2a.types.a2a_pb2 import ListTasksRequest, Task, TaskState, TaskStatus  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from dapr_agents.a2a import (  # noqa: E402
    A2AServerConfig,
    DaprStateTaskStore,
    build_agent_card,
    mount_a2a_routes,
)
from dapr_agents.a2a.workflow_status import workflow_outcome  # noqa: E402

A2A_HEADERS = {"A2A-Version": "1.0"}


class DictStateStore:
    """In-memory stand-in for ``StateStoreService`` (load, save, delete)."""

    def __init__(self) -> None:
        self.data: Dict[str, Any] = {}

    def load(self, *, key: str, default: Any = None, **_: Any) -> Any:
        return copy.deepcopy(self.data.get(key, default))

    def save(self, *, key: str, value: Any, **_: Any) -> None:
        self.data[key] = copy.deepcopy(value)

    def delete(self, *, key: str, **_: Any) -> None:
        self.data.pop(key, None)


def _workflow_state(status: str, output: Optional[Dict[str, Any]] = None) -> Any:
    return SimpleNamespace(
        runtime_status=SimpleNamespace(name=status),
        serialized_output=json.dumps(output) if output is not None else None,
        failure_details=None,
    )


class FakeWorkflowClient:
    """Returns the queued workflow states, then repeats the last one."""

    def __init__(self, states: List[Any]) -> None:
        self.states = list(states)
        self.terminated: List[str] = []

    def get_workflow_state(self, instance_id: str, *, fetch_payloads: bool = True):
        if len(self.states) > 1:
            return self.states.pop(0)
        return self.states[0] if self.states else None

    def terminate_workflow(self, instance_id: str, *, output: Any = None) -> None:
        self.terminated.append(instance_id)


class FakeRunner:
    def __init__(self, wf_client: FakeWorkflowClient) -> None:
        self._wf_client = wf_client
        self.runs: List[Dict[str, Any]] = []

    def workflow_client(self) -> FakeWorkflowClient:
        return self._wf_client

    async def run(self, agent: Any, payload: Any = None, **kwargs: Any) -> str:
        self.runs.append({"payload": payload, **kwargs})
        return kwargs["instance_id"]


def _agent(store: Optional[DictStateStore]) -> Any:
    return SimpleNamespace(
        name="Weather Agent",
        profile=SimpleNamespace(role="Forecaster", goal="Answer weather questions."),
        state_store=store,
    )


def _rpc(client: TestClient, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
    response = client.post(
        "/a2a",
        json={"jsonrpc": "2.0", "id": "1", "method": method, "params": params},
        headers=A2A_HEADERS,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert "error" not in body, body
    return body["result"]


def _send(client: TestClient, text: str) -> Dict[str, Any]:
    result = _rpc(
        client,
        "SendMessage",
        {
            "message": {
                "messageId": "m-1",
                "role": "ROLE_USER",
                "parts": [{"text": text}],
            }
        },
    )
    return result["task"]


def test_card_is_built_from_name_role_and_goal():
    card = build_agent_card(
        _agent(None), A2AServerConfig(url="https://agents.example.com/")
    )

    assert card.name == "Weather Agent"
    assert card.description == "Answer weather questions."
    assert card.supported_interfaces[0].url == "https://agents.example.com/a2a"
    assert card.supported_interfaces[0].protocol_binding == "JSONRPC"
    assert card.capabilities.streaming is False
    assert card.skills[0].id == "weather-agent"
    assert card.skills[0].name == "Forecaster"


@pytest.mark.parametrize(
    "status, expected",
    [
        ("RUNNING", None),
        ("PENDING", None),
        ("COMPLETED", (TaskState.TASK_STATE_COMPLETED, "Sunny.")),
        ("TERMINATED", (TaskState.TASK_STATE_CANCELED, None)),
        ("FAILED", (TaskState.TASK_STATE_FAILED, None)),
    ],
)
def test_workflow_outcome(status, expected):
    outcome = workflow_outcome(
        _workflow_state(status, {"role": "assistant", "content": "Sunny."})
    )

    if expected is None:
        assert outcome is None
        return
    assert outcome is not None
    assert outcome[0] == expected[0]
    if expected[1] is not None:
        assert outcome[1] == expected[1]


def test_send_message_runs_the_workflow_with_the_task_id():
    store = DictStateStore()
    runner = FakeRunner(
        FakeWorkflowClient(
            [
                _workflow_state("RUNNING"),
                _workflow_state(
                    "COMPLETED", {"role": "assistant", "content": "Sunny."}
                ),
            ]
        )
    )
    app = FastAPI()
    mount_a2a_routes(
        fastapi_app=app,
        runner=runner,
        agent=_agent(store),
        config=A2AServerConfig(poll_interval_seconds=0.01),
    )

    with TestClient(app) as client:
        card = client.get("/.well-known/agent-card.json").json()
        assert card["name"] == "Weather Agent"

        task = _send(client, "Weather in Seattle?")
        assert task["status"]["state"] == "TASK_STATE_COMPLETED"
        assert task["artifacts"][0]["parts"][0]["text"] == "Sunny."

        # The workflow instance id is the A2A task id.
        assert runner.runs == [
            {
                "payload": {"task": "Weather in Seattle?"},
                "instance_id": task["id"],
                "wait": False,
                "log": False,
            }
        ]

        # GetTask is answered from the Dapr state store.
        fetched = _rpc(client, "GetTask", {"id": task["id"]})
        assert fetched["status"]["state"] == "TASK_STATE_COMPLETED"
        assert f"a2a:task:{task['id']}" in store.data


def test_terminated_workflow_is_reported_as_canceled():
    runner = FakeRunner(FakeWorkflowClient([_workflow_state("TERMINATED")]))
    app = FastAPI()
    mount_a2a_routes(
        fastapi_app=app,
        runner=runner,
        agent=_agent(DictStateStore()),
        config=A2AServerConfig(poll_interval_seconds=0.01),
    )

    with TestClient(app) as client:
        task = _send(client, "Weather in Seattle?")

    assert task["status"]["state"] == "TASK_STATE_CANCELED"


def _working_task(task_id: str) -> Task:
    return Task(
        id=task_id,
        context_id="ctx-1",
        status=TaskStatus(state=TaskState.TASK_STATE_WORKING),
    )


@pytest.mark.asyncio
async def test_get_reads_the_workflow_result_after_a_restart():
    """No executor follows the task (the process restarted): get() reconciles."""
    store = DictStateStore()
    context = ServerCallContext()
    wf_client = FakeWorkflowClient(
        [_workflow_state("COMPLETED", {"role": "assistant", "content": "Sunny."})]
    )
    task_store = DaprStateTaskStore(store=store, workflow_client=wf_client)
    await task_store.save(_working_task("t-1"), context)

    task = await task_store.get("t-1", context)

    assert task is not None
    assert task.status.state == TaskState.TASK_STATE_COMPLETED
    assert task.artifacts[0].parts[0].text == "Sunny."
    # The result was written back, so the next read needs no workflow call.
    assert store.data["a2a:task:t-1"]["status"]["state"] == "TASK_STATE_COMPLETED"


@pytest.mark.asyncio
async def test_get_does_not_reconcile_a_task_that_an_executor_follows():
    store = DictStateStore()
    context = ServerCallContext()
    wf_client = FakeWorkflowClient([_workflow_state("COMPLETED", {"content": "x"})])
    task_store = DaprStateTaskStore(
        store=store, workflow_client=wf_client, is_active=lambda task_id: True
    )
    await task_store.save(_working_task("t-1"), context)

    task = await task_store.get("t-1", context)

    assert task is not None
    assert task.status.state == TaskState.TASK_STATE_WORKING


@pytest.mark.asyncio
async def test_list_and_delete():
    store = DictStateStore()
    context = ServerCallContext()
    task_store = DaprStateTaskStore(store=store)
    await task_store.save(_working_task("t-1"), context)
    await task_store.save(_working_task("t-2"), context)

    listed = await task_store.list(ListTasksRequest(), context)
    assert sorted(task.id for task in listed.tasks) == ["t-1", "t-2"]

    await task_store.delete("t-1", context)
    assert await task_store.get("t-1", context) is None
    listed = await task_store.list(ListTasksRequest(), context)
    assert [task.id for task in listed.tasks] == ["t-2"]


class RecordingQueue:
    def __init__(self) -> None:
        self.events: List[Any] = []

    async def enqueue_event(self, event: Any) -> None:
        self.events.append(event)


@pytest.mark.asyncio
async def test_cancel_terminates_the_workflow():
    from dapr_agents.a2a import DurableAgentExecutor

    wf_client = FakeWorkflowClient([_workflow_state("RUNNING")])
    terminated: List[str] = []
    agent = _agent(None)
    agent.mark_workflow_terminated = terminated.append
    executor = DurableAgentExecutor(runner=FakeRunner(wf_client), agent=agent)
    queue = RecordingQueue()

    await executor.cancel(SimpleNamespace(task_id="t-1", context_id="ctx-1"), queue)

    assert wf_client.terminated == ["t-1"]
    assert terminated == ["t-1"]
    assert queue.events[-1].status.state == TaskState.TASK_STATE_CANCELED


# ---------------------------------------------------------------------------
# Streaming (``A2AServerConfig(streaming=True)``)
# ---------------------------------------------------------------------------


def _chunk(
    kind: Any,
    instance_id: str,
    sequence: int,
    *,
    turn: int = 1,
    text: Optional[str] = None,
    depth: int = 0,
    event_data: Optional[Dict[str, Any]] = None,
) -> Any:
    from dapr_agents.types.streaming import AgentStreamChunk, StreamDelta

    return AgentStreamChunk(
        sequence=sequence,
        type=kind,
        agent="Weather Agent",
        workflow_instance_id=instance_id if depth == 0 else "child-1",
        root_instance_id=instance_id,
        turn=turn,
        depth=depth,
        delta=StreamDelta(content=text) if text is not None else None,
        event_data=event_data,
    )


class FakeStreamingRunner(FakeRunner):
    """``run_stream`` yields the chunks that ``script`` builds for the task id."""

    def __init__(
        self,
        wf_client: FakeWorkflowClient,
        script: Any,
        *,
        never_ends: bool = False,
        fails: bool = False,
    ) -> None:
        super().__init__(wf_client)
        self._script = script
        self._never_ends = never_ends
        self._fails = fails
        self.stream_closed = False

    async def run_stream(self, agent: Any, payload: Any = None, **kwargs: Any):
        import asyncio

        self.runs.append({"payload": payload, **kwargs})
        try:
            if self._fails:
                raise RuntimeError("no stream listener")
            for chunk in self._script(kwargs["instance_id"]):
                yield chunk
                await asyncio.sleep(0)
            if self._never_ends:
                await asyncio.Event().wait()
        finally:
            self.stream_closed = True


def _two_turn_script(instance_id: str) -> List[Any]:
    from dapr_agents.types.streaming import StreamChunkType as T

    return [
        _chunk(T.START, instance_id, 1),
        _chunk(T.CONTENT_DELTA, instance_id, 2, text="I will look it up."),
        _chunk(T.TURN_COMPLETE, instance_id, 3),
        _chunk(T.CONTENT_DELTA, "x", 4, turn=1, text="from a child", depth=1),
        _chunk(T.CONTENT_DELTA, instance_id, 5, turn=2, text="Sunny "),
        _chunk(T.CONTENT_DELTA, instance_id, 6, turn=2, text="in Seattle."),
        _chunk(T.TURN_COMPLETE, instance_id, 7, turn=2),
        _chunk(T.SESSION_COMPLETE, instance_id, 8, turn=2),
    ]


def _streaming_app(runner: FakeRunner, **settings: Any) -> FastAPI:
    app = FastAPI()
    mount_a2a_routes(
        fastapi_app=app,
        runner=runner,
        agent=_agent(DictStateStore()),
        config=A2AServerConfig(streaming=True, poll_interval_seconds=0.01, **settings),
    )
    return app


def _artifact_text(task: Dict[str, Any]) -> str:
    assert len(task["artifacts"]) == 1, task["artifacts"]
    assert task["artifacts"][0]["artifactId"] == "response"
    return "".join(part["text"] for part in task["artifacts"][0]["parts"])


def _completed(content: str) -> List[Any]:
    return [
        _workflow_state("RUNNING"),
        _workflow_state("COMPLETED", {"role": "assistant", "content": content}),
    ]


def test_card_says_streaming_when_it_is_enabled():
    card = build_agent_card(_agent(None), A2AServerConfig(streaming=True))

    assert card.capabilities.streaming is True


def test_streamed_task_keeps_the_text_of_the_last_turn():
    runner = FakeStreamingRunner(
        FakeWorkflowClient(_completed("Sunny in Seattle.")), _two_turn_script
    )

    with TestClient(_streaming_app(runner)) as client:
        task = _send(client, "Weather in Seattle?")

    assert task["status"]["state"] == "TASK_STATE_COMPLETED"
    assert _artifact_text(task) == "Sunny in Seattle."
    assert runner.runs == [
        {"payload": {"task": "Weather in Seattle?"}, "instance_id": task["id"]}
    ]
    assert runner.stream_closed


def test_send_streaming_message_sends_the_text_as_artifact_chunks():
    runner = FakeStreamingRunner(
        FakeWorkflowClient(_completed("Sunny in Seattle.")), _two_turn_script
    )
    events: List[Dict[str, Any]] = []

    with TestClient(_streaming_app(runner)) as client:
        with client.stream(
            "POST",
            "/a2a",
            json={
                "jsonrpc": "2.0",
                "id": "1",
                "method": "SendStreamingMessage",
                "params": {
                    "message": {
                        "messageId": "m-1",
                        "role": "ROLE_USER",
                        "parts": [{"text": "Weather in Seattle?"}],
                    }
                },
            },
            headers=A2A_HEADERS,
        ) as response:
            assert response.status_code == 200
            for line in response.iter_lines():
                if line.startswith("data:"):
                    body = json.loads(line[len("data:") :])
                    assert "error" not in body, body
                    events.append(body["result"])

    chunks = [
        (
            event["artifactUpdate"]["artifact"]["parts"][0]["text"],
            event["artifactUpdate"].get("append", False),
        )
        for event in events
        if "artifactUpdate" in event
    ]
    assert chunks == [
        ("I will look it up.", False),
        ("Sunny ", False),
        ("in Seattle.", True),
    ]
    assert events[-1]["statusUpdate"]["status"]["state"] == "TASK_STATE_COMPLETED"


def test_workflow_output_replaces_streamed_text_that_is_different():
    runner = FakeStreamingRunner(
        FakeWorkflowClient(_completed("Rain in Seattle.")), _two_turn_script
    )

    with TestClient(_streaming_app(runner)) as client:
        task = _send(client, "Weather in Seattle?")

    assert _artifact_text(task) == "Rain in Seattle."


def test_stream_with_no_text_uses_the_workflow_output():
    from dapr_agents.types.streaming import StreamChunkType as T

    runner = FakeStreamingRunner(
        FakeWorkflowClient(_completed("Sunny.")),
        lambda instance_id: [
            _chunk(T.START, instance_id, 1),
            _chunk(T.TURN_COMPLETE, instance_id, 2),
            _chunk(T.SESSION_COMPLETE, instance_id, 3),
        ],
    )

    with TestClient(_streaming_app(runner)) as client:
        task = _send(client, "Weather in Seattle?")

    assert task["status"]["state"] == "TASK_STATE_COMPLETED"
    assert task["artifacts"][0]["parts"][0]["text"] == "Sunny."


def test_failed_workflow_ends_a_stream_that_does_not_end():
    from dapr_agents.types.streaming import StreamChunkType as T

    runner = FakeStreamingRunner(
        FakeWorkflowClient([_workflow_state("RUNNING"), _workflow_state("FAILED")]),
        lambda instance_id: [_chunk(T.START, instance_id, 1)],
        never_ends=True,
    )

    with TestClient(_streaming_app(runner, stream_drain_seconds=0.05)) as client:
        task = _send(client, "Weather in Seattle?")

    assert task["status"]["state"] == "TASK_STATE_FAILED"
    assert runner.stream_closed


@pytest.mark.asyncio
async def test_stream_that_cannot_start_raises_and_stops_the_poll():
    from dapr_agents.a2a import DurableAgentExecutor

    wf_client = FakeWorkflowClient([None])
    runner = FakeStreamingRunner(wf_client, lambda instance_id: [], fails=True)
    executor = DurableAgentExecutor(
        runner=runner, agent=_agent(None), poll_interval_seconds=0.01, streaming=True
    )

    with pytest.raises(RuntimeError, match="no stream listener"):
        await executor._run_streaming("t-1", "Weather in Seattle?", None)
    assert runner.stream_closed


def test_stream_that_breaks_after_the_start_does_not_fail_the_task():
    from dapr_agents.types.streaming import StreamChunkType as T

    def script(instance_id: str) -> Any:
        yield _chunk(T.CONTENT_DELTA, instance_id, 1, text="Sun")
        raise RuntimeError("listener closed")

    runner = FakeStreamingRunner(FakeWorkflowClient(_completed("Sunny.")), script)

    with TestClient(_streaming_app(runner)) as client:
        task = _send(client, "Weather in Seattle?")

    assert task["status"]["state"] == "TASK_STATE_COMPLETED"
    assert _artifact_text(task) == "Sunny."


@pytest.mark.asyncio
async def test_question_for_the_user_is_sent_as_a_working_status():
    from a2a.server.tasks import TaskUpdater

    from dapr_agents.a2a.executor import _ChunkForwarder
    from dapr_agents.types.streaming import StreamChunkType as T

    queue = RecordingQueue()
    forwarder = _ChunkForwarder("t-1", TaskUpdater(queue, "t-1", "ctx-1"))

    await forwarder.handle(
        _chunk(
            T.USER_INPUT_REQUESTED,
            "t-1",
            1,
            event_data={"request_id": "r-1", "question": "Which city?"},
        )
    )

    assert forwarder.streamed is None
    status = queue.events[-1].status
    assert status.state == TaskState.TASK_STATE_WORKING
    assert status.message.parts[0].text == "Which city?"
