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
    # The last artifact update is the workflow output as one part. It
    # replaces the chunks (append is false), then the task completes.
    assert chunks == [
        ("I will look it up.", False),
        ("Sunny ", False),
        ("in Seattle.", True),
        ("Sunny in Seattle.", False),
    ]
    assert "artifactUpdate" in events[-2]
    assert events[-1]["statusUpdate"]["status"]["state"] == "TASK_STATE_COMPLETED"


def test_streamed_answer_is_stored_as_one_part():
    from dapr_agents.types.streaming import StreamChunkType as T

    words = ["It ", "is ", "sunny ", "in ", "Seattle."]
    runner = FakeStreamingRunner(
        FakeWorkflowClient(_completed("".join(words))),
        lambda instance_id: [
            _chunk(T.START, instance_id, 1),
            *[
                _chunk(T.CONTENT_DELTA, instance_id, 2 + i, text=word)
                for i, word in enumerate(words)
            ],
            _chunk(T.TURN_COMPLETE, instance_id, 7),
            _chunk(T.SESSION_COMPLETE, instance_id, 8),
        ],
    )

    with TestClient(_streaming_app(runner)) as client:
        task = _send(client, "Weather in Seattle?")
        fetched = _rpc(client, "GetTask", {"id": task["id"]})

    for stored in (task, fetched):
        assert stored["status"]["state"] == "TASK_STATE_COMPLETED"
        assert len(stored["artifacts"]) == 1
        assert stored["artifacts"][0]["artifactId"] == "response"
        assert stored["artifacts"][0]["parts"] == [{"text": "It is sunny in Seattle."}]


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

    from dapr_agents.a2a.executor import _ChunkForwarder, _StreamSession

    session = _StreamSession(
        runner.run_stream(None, payload={"task": "x"}, instance_id="t-1"),
        _ChunkForwarder("t-1", None),
    )
    with pytest.raises(RuntimeError, match="no stream listener"):
        await executor._follow("t-1", session, first=True)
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


# ---------------------------------------------------------------------------
# Questions for the user (``ask_user`` -> input-required -> second message)
# ---------------------------------------------------------------------------

QUESTION = {
    "request_id": "r-1",
    "question": "Which city?",
    "target_instance_id": None,  # set to the task id by the script
    "timeout_seconds": 600,
}


class QuestionWorkflow(FakeWorkflowClient):
    """
    A workflow that runs until an event is raised for it, then is completed.

    ``finish()`` ends it with no event, as a question that timed out does.
    """

    def __init__(self, final: str = "Sunny in Seattle.") -> None:
        super().__init__([])
        self.final = final
        self.events: List[Dict[str, Any]] = []
        self.done = False
        self.status = "COMPLETED"

    def get_workflow_state(self, instance_id: str, *, fetch_payloads: bool = True):
        if not self.done:
            return _workflow_state("RUNNING")
        return _workflow_state(
            self.status, {"role": "assistant", "content": self.final}
        )

    def raise_workflow_event(
        self, instance_id: str, event_name: str, *, data: Any = None
    ) -> None:
        self.events.append(
            {"instance_id": instance_id, "event_name": event_name, "data": data}
        )
        self.done = True

    def terminate_workflow(self, instance_id: str, *, output: Any = None) -> None:
        super().terminate_workflow(instance_id, output=output)
        self.status = "TERMINATED"
        self.done = True

    def finish(self) -> None:
        self.done = True


class QuestionRunner(FakeRunner):
    """``run_stream`` asks one question, waits for the workflow, then answers."""

    def __init__(self, wf_client: QuestionWorkflow) -> None:
        super().__init__(wf_client)
        self.stream_closed = False

    async def run_stream(self, agent: Any, payload: Any = None, **kwargs: Any):
        import asyncio

        from dapr_agents.types.streaming import StreamChunkType as T

        instance_id = kwargs["instance_id"]
        self.runs.append({"payload": payload, **kwargs})
        try:
            yield _chunk(T.CONTENT_DELTA, instance_id, 1, text="Let me ask.")
            yield _chunk(
                T.USER_INPUT_REQUESTED,
                instance_id,
                2,
                event_data={**QUESTION, "target_instance_id": instance_id},
            )
            while not self._wf_client.done:
                await asyncio.sleep(0.005)
            yield _chunk(T.CONTENT_DELTA, instance_id, 3, turn=2, text="Sunny ")
            yield _chunk(T.CONTENT_DELTA, instance_id, 4, turn=2, text="in Seattle.")
            yield _chunk(T.SESSION_COMPLETE, instance_id, 5, turn=2)
        finally:
            self.stream_closed = True


def _question_agent(store: DictStateStore, pending: Optional[Dict[str, Any]]) -> Any:
    """An agent whose workflow state lists ``pending`` as its open questions."""
    agent = _agent(store)
    if pending is not None:
        agent._infra = SimpleNamespace(
            get_state=lambda instance_id: SimpleNamespace(pending_inputs=pending)
        )
    return agent


def _question_app(runner: FakeRunner, agent: Any) -> FastAPI:
    app = FastAPI()
    mount_a2a_routes(
        fastapi_app=app,
        runner=runner,
        agent=agent,
        config=A2AServerConfig(streaming=True, poll_interval_seconds=0.01),
    )
    return app


def _reply(client: TestClient, task: Dict[str, Any], text: str) -> Dict[str, Any]:
    result = _rpc(
        client,
        "SendMessage",
        {
            "message": {
                "messageId": "m-2",
                "taskId": task["id"],
                "role": "ROLE_USER",
                "parts": [{"text": text}],
            }
        },
    )
    return result["task"]


def _wait_until(condition: Any, seconds: float = 2.0) -> None:
    import time

    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "condition not met"
        time.sleep(0.01)


@pytest.mark.asyncio
async def test_forwarder_returns_the_question_and_sends_no_event():
    from a2a.server.tasks import TaskUpdater

    from dapr_agents.a2a.executor import _ChunkForwarder
    from dapr_agents.types.streaming import StreamChunkType as T

    queue = RecordingQueue()
    forwarder = _ChunkForwarder("t-1", TaskUpdater(queue, "t-1", "ctx-1"))

    question = await forwarder.handle(
        _chunk(
            T.USER_INPUT_REQUESTED,
            "t-1",
            1,
            event_data={"request_id": "r-1", "question": "Which city?"},
        )
    )
    from_child = await forwarder.handle(
        _chunk(
            T.USER_INPUT_REQUESTED,
            "t-1",
            2,
            depth=1,
            event_data={"request_id": "r-2", "question": "Which day?"},
        )
    )

    assert question == {"request_id": "r-1", "question": "Which city?"}
    assert from_child is None
    assert queue.events == []


def test_question_makes_the_task_input_required_and_a_second_message_answers_it():
    wf_client = QuestionWorkflow()
    runner = QuestionRunner(wf_client)
    app = _question_app(runner, _question_agent(DictStateStore(), None))

    with TestClient(app) as client:
        task = _send(client, "Weather?")

        assert task["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"
        assert task["status"]["message"]["parts"][0]["text"] == "Which city?"
        assert wf_client.events == []
        assert not runner.stream_closed

        done = _reply(client, task, "Seattle")

    # The client sent only the text. The ids come from the question.
    assert wf_client.events == [
        {
            "instance_id": task["id"],
            "event_name": "user_input_response:r-1",
            "data": "Seattle",
        }
    ]
    assert done["id"] == task["id"]
    assert done["status"]["state"] == "TASK_STATE_COMPLETED"
    # The text after the answer came from the same stream.
    assert _artifact_text(done) == "Sunny in Seattle."
    assert runner.stream_closed
    assert len(runner.runs) == 1


def test_answer_after_a_restart_uses_the_question_in_the_workflow_state():
    store = DictStateStore()
    wf_client = QuestionWorkflow()
    pending = {"r-1": {**QUESTION, "target_instance_id": "wf-child"}}

    with TestClient(
        _question_app(QuestionRunner(wf_client), _question_agent(store, pending))
    ) as client:
        task = _send(client, "Weather?")
    assert task["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"

    # A new process: same state store, no stream for the task.
    runner = QuestionRunner(wf_client)
    with TestClient(_question_app(runner, _question_agent(store, pending))) as client:
        done = _reply(client, task, "Seattle")

    assert wf_client.events == [
        {
            "instance_id": "wf-child",
            "event_name": "user_input_response:r-1",
            "data": "Seattle",
        }
    ]
    assert done["status"]["state"] == "TASK_STATE_COMPLETED"
    assert _artifact_text(done) == "Sunny in Seattle."
    assert runner.runs == []


def test_answer_that_is_too_long_keeps_the_question_open():
    from dapr_agents.tool.workflow.ask_user_tool import ASK_USER_ANSWER_MAX_LEN

    wf_client = QuestionWorkflow()
    app = _question_app(
        QuestionRunner(wf_client), _question_agent(DictStateStore(), None)
    )

    with TestClient(app) as client:
        task = _send(client, "Weather?")
        again = _reply(client, task, "x" * (ASK_USER_ANSWER_MAX_LEN + 1))

        assert again["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"
        assert "longer than" in again["status"]["message"]["parts"][0]["text"]
        assert wf_client.events == []

        done = _reply(client, task, "Seattle")

    assert done["status"]["state"] == "TASK_STATE_COMPLETED"
    assert [event["data"] for event in wf_client.events] == ["Seattle"]


def test_message_for_a_closed_question_is_not_given_to_the_workflow():
    wf_client = QuestionWorkflow()
    # The agent's record has no open question: it timed out.
    app = _question_app(
        QuestionRunner(wf_client), _question_agent(DictStateStore(), {})
    )

    with TestClient(app) as client:
        task = _send(client, "Weather?")
        assert task["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"
        wf_client.status = "RUNNING"
        wf_client.done = True  # the stream continues, the workflow still runs

        import threading

        threading.Timer(0.1, lambda: setattr(wf_client, "status", "COMPLETED")).start()
        done = _reply(client, task, "Seattle")

    assert wf_client.events == []
    assert done["status"]["state"] == "TASK_STATE_COMPLETED"
    assert _artifact_text(done) == "Sunny in Seattle."


def test_workflow_that_ends_with_no_answer_closes_the_stream_and_the_task():
    wf_client = QuestionWorkflow(final="I could not get the city.")
    runner = QuestionRunner(wf_client)
    app = _question_app(runner, _question_agent(DictStateStore(), None))

    with TestClient(app) as client:
        task = _send(client, "Weather?")
        assert task["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"

        wf_client.finish()  # the question timed out and the agent gave up
        _wait_until(lambda: runner.stream_closed)

        fetched = _rpc(client, "GetTask", {"id": task["id"]})

    assert fetched["status"]["state"] == "TASK_STATE_COMPLETED"
    assert "message" not in fetched["status"]
    # The text that was streamed before the question is not the answer.
    assert _artifact_text(fetched) == "I could not get the city."
    assert wf_client.events == []


def test_cancel_of_a_task_that_waits_for_an_answer_closes_the_stream():
    wf_client = QuestionWorkflow()
    runner = QuestionRunner(wf_client)
    app = _question_app(runner, _question_agent(DictStateStore(), None))

    with TestClient(app) as client:
        task = _send(client, "Weather?")
        canceled = _rpc(client, "CancelTask", {"id": task["id"]})

    assert canceled["status"]["state"] == "TASK_STATE_CANCELED"
    assert wf_client.terminated == [task["id"]]
    assert runner.stream_closed
    assert wf_client.events == []
