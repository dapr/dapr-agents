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

"""Tests for the ``workflow_client`` option on :class:`DurableAgent`."""

from types import SimpleNamespace
from typing import Any, List, Optional
from unittest.mock import MagicMock, create_autospec

import dapr.ext.workflow as wf
import grpc
import pytest

from dapr_agents.agents.configs import (
    AgentExecutionConfig,
    AgentPubSubConfig,
    AgentRegistryConfig,
    AgentStateConfig,
)
from dapr_agents.agents.durable import DurableAgent
from dapr_agents.agents.executors import (
    AgentExecutorBase,
    EchoAgentExecutor,
    ExecutorBinding,
)
from dapr_agents.hooks import Hooks
from dapr_agents.storage.daprstores.stateservice import StateStoreService
from dapr_agents.tool.workflow import agent_to_tool
from dapr_agents.types import AgentError
from tests.agents.durableagent.test_durable_executor import (  # noqa: F401
    patch_dapr_check,
    setup_env,
)
from tests.conftest import RealDaprWorkflowClient


class _RecordingExecutor(EchoAgentExecutor):
    """Echo executor that can pause on tools and records its bindings."""

    supports_tool_approval = True

    def __init__(self) -> None:
        super().__init__()
        self.bindings: List[ExecutorBinding] = []

    def bind(self, binding: ExecutorBinding) -> "_RecordingExecutor":
        self.bindings.append(binding)
        return self


@pytest.fixture
def default_client_calls(monkeypatch) -> List[Any]:
    """Record every default ``DaprWorkflowClient`` the agent constructs."""
    calls: List[Any] = []

    def _factory(*args: Any, **kwargs: Any) -> MagicMock:
        client = MagicMock(spec=RealDaprWorkflowClient)
        calls.append(client)
        return client

    monkeypatch.setattr(wf, "DaprWorkflowClient", _factory)
    return calls


def _running_state() -> SimpleNamespace:
    return SimpleNamespace(runtime_status=wf.WorkflowStatus.RUNNING)


def _make_agent(
    *,
    executor: Optional[AgentExecutorBase] = None,
    hooks: Optional[Hooks] = None,
    workflow_client: Optional[wf.DaprWorkflowClient] = None,
) -> DurableAgent:
    return DurableAgent(
        name="ClientAgent",
        role="Test Agent",
        goal="Exercise the workflow client option",
        executor=executor or EchoAgentExecutor(),
        hooks=hooks,
        workflow_client=workflow_client,
        pubsub=AgentPubSubConfig(pubsub_name="testpubsub", agent_topic="ClientAgent"),
        state=AgentStateConfig(store=StateStoreService(store_name="teststatestore")),
        registry=AgentRegistryConfig(
            store=StateStoreService(store_name="testregistry")
        ),
        execution=AgentExecutionConfig(max_iterations=1),
    )


class _FakeWorkflowClient:
    """Records scheduled workflows and completes them immediately.

    The client is a ``create_autospec`` of the real ``DaprWorkflowClient``, so
    a call that does not match the real method signatures fails the test.
    """

    def __init__(self) -> None:
        self.scheduled: List[tuple] = []
        self.raised: List[dict] = []
        self.queried: List[str] = []
        self._states: dict = {}
        self.client = create_autospec(RealDaprWorkflowClient, instance=True)
        self.client.schedule_new_workflow.side_effect = self._schedule_new_workflow
        self.client.get_workflow_state.side_effect = self._get_workflow_state
        self.client.wait_for_workflow_completion.side_effect = (
            self._wait_for_workflow_completion
        )
        self.client.raise_workflow_event.side_effect = self._raise_workflow_event

    def mark_running(self, instance_id: str) -> None:
        self._states[instance_id] = _running_state()

    def _schedule_new_workflow(self, workflow, *, input=None, instance_id=None, **_):
        self.scheduled.append((workflow, input, instance_id))
        self._states[instance_id] = SimpleNamespace(
            runtime_status=SimpleNamespace(name="COMPLETED"),
            serialized_output='{"role": "assistant", "content": "done"}',
            failure_details=None,
        )
        return instance_id

    def _get_workflow_state(self, instance_id, **_):
        self.queried.append(instance_id)
        return self._states.get(instance_id)

    def _wait_for_workflow_completion(self, instance_id, **_):
        return self._states.get(instance_id)

    def _raise_workflow_event(self, instance_id, event_name, *, data=None, **_):
        self.raised.append(
            {"instance_id": instance_id, "event_name": event_name, "data": data}
        )


class TestSuppliedWorkflowClient:
    def test_supplied_client_is_used_and_no_default_is_built(
        self, default_client_calls
    ):
        fake = _FakeWorkflowClient()
        agent = _make_agent(executor=_RecordingExecutor(), workflow_client=fake.client)
        assert agent._wf_client is fake.client
        assert agent._get_wf_client() is fake.client
        assert default_client_calls == []

    def test_supplied_client_kept_without_approvals(self, default_client_calls):
        fake = _FakeWorkflowClient()
        agent = _make_agent(workflow_client=fake.client)
        assert agent._get_wf_client() is fake.client
        assert default_client_calls == []

    async def test_workflow_tool_start_goes_through_supplied_client(
        self, default_client_calls
    ):
        fake = _FakeWorkflowClient()
        executor = _RecordingExecutor()
        agent = _make_agent(executor=executor, workflow_client=fake.client)
        agent.tool_executor.register_tool(agent_to_tool("helper", "Helps"))

        agent._bind_executor("parent", 0, None)
        (helper,) = [t for t in executor.bindings[-1].tools if t.name == "helper"]
        await helper.arun(task="summarize")

        assert len(fake.scheduled) == 1
        workflow, payload, _ = fake.scheduled[0]
        assert workflow.endswith("helper.workflow")
        assert payload["task"] == "summarize"
        assert default_client_calls == []

    def test_history_read_goes_through_supplied_client(self, default_client_calls):
        fake = _FakeWorkflowClient()
        # The agent reads history through the durabletask client the workflow
        # client wraps: the public accessor drops activity payloads.
        durabletask_client = MagicMock()
        durabletask_client.get_instance_history.return_value = ["started"]
        fake.client._DaprWorkflowClient__obj = durabletask_client
        agent = _make_agent(workflow_client=fake.client)

        assert agent._instance_history("wf-1") == ["started"]
        durabletask_client.get_instance_history.assert_called_once_with("wf-1")
        assert default_client_calls == []

    def test_history_larger_than_one_message_names_the_setting(self):
        class TooLarge(grpc.RpcError):
            def code(self) -> grpc.StatusCode:
                return grpc.StatusCode.RESOURCE_EXHAUSTED

        fake = _FakeWorkflowClient()
        fake.client._DaprWorkflowClient__obj = MagicMock()
        fake.client._DaprWorkflowClient__obj.get_instance_history.side_effect = (
            TooLarge()
        )
        agent = _make_agent(workflow_client=fake.client)

        with pytest.raises(AgentError, match="WorkflowGrpcOptions"):
            agent._instance_history("wf-1")

    def test_approval_event_goes_through_supplied_client(self, default_client_calls):
        fake = _FakeWorkflowClient()
        agent = _make_agent(
            hooks=Hooks(before_tool_call=[lambda ctx: None]),
            workflow_client=fake.client,
        )
        agent._persist_pending_approvals = MagicMock()  # type: ignore[method-assign]
        agent._pending_approvals["appr-1"] = {"instance_id": "wf-1"}
        fake.mark_running("wf-1")

        agent.raise_approval_event(
            instance_id="wf-1", approval_request_id="appr-1", approved=True
        )

        assert fake.queried == ["wf-1"]
        assert fake.raised[0]["instance_id"] == "wf-1"
        assert fake.raised[0]["event_name"] == "approval_response_appr-1"
        assert default_client_calls == []

    def test_restore_pending_approvals_queries_supplied_client(
        self, default_client_calls, monkeypatch
    ):
        fake = _FakeWorkflowClient()
        agent = _make_agent(
            hooks=Hooks(before_tool_call=[lambda ctx: None]),
            workflow_client=fake.client,
        )
        fake.mark_running("wf-1")
        monkeypatch.setattr(
            agent.state_store,
            "load",
            lambda **kwargs: {"appr-1": {"instance_id": "wf-1"}},
        )

        agent._restore_pending_approvals()

        assert fake.queried == ["wf-1"]
        assert "appr-1" in agent._pending_approvals
        assert default_client_calls == []


class TestDefaultWorkflowClient:
    def test_default_client_built_when_approvals_possible(self, default_client_calls):
        agent = _make_agent(hooks=Hooks(before_tool_call=[lambda ctx: None]))
        assert len(default_client_calls) == 1
        assert agent._wf_client is default_client_calls[0]

    def test_default_client_built_lazily_otherwise(self, default_client_calls):
        agent = _make_agent()
        assert agent._wf_client is None
        assert default_client_calls == []
        client = agent._get_wf_client()
        assert default_client_calls == [client]
        assert agent._get_wf_client() is client
