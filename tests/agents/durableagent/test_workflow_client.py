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
from unittest.mock import MagicMock

import dapr.ext.workflow as wf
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
from tests.agents.durableagent.test_durable_executor import (  # noqa: F401
    patch_dapr_check,
    setup_env,
)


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
        client = MagicMock(spec=wf.DaprWorkflowClient)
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
    """Records scheduled workflows and completes them immediately."""

    def __init__(self) -> None:
        self.scheduled: List[tuple] = []
        self.raised: List[dict] = []
        self.queried: List[str] = []
        self._states: dict = {}

    def mark_running(self, instance_id: str) -> None:
        self._states[instance_id] = _running_state()

    def schedule_new_workflow(self, workflow, input=None, instance_id=None):
        self.scheduled.append((workflow, input, instance_id))
        self._states[instance_id] = SimpleNamespace(
            runtime_status=SimpleNamespace(name="COMPLETED"),
            serialized_output='{"role": "assistant", "content": "done"}',
            failure_details=None,
        )
        return instance_id

    def get_workflow_state(self, instance_id, fetch_payloads=True):
        self.queried.append(instance_id)
        return self._states.get(instance_id)

    def wait_for_workflow_completion(
        self, instance_id, fetch_payloads=True, timeout_in_seconds=0
    ):
        return self._states.get(instance_id)

    def raise_workflow_event(self, instance_id, event_name, data=None):
        self.raised.append(
            {"instance_id": instance_id, "event_name": event_name, "data": data}
        )


class TestSuppliedWorkflowClient:
    def test_supplied_client_is_used_and_no_default_is_built(
        self, default_client_calls
    ):
        client = _FakeWorkflowClient()
        agent = _make_agent(executor=_RecordingExecutor(), workflow_client=client)
        assert agent._wf_client is client
        assert agent._get_wf_client() is client
        assert default_client_calls == []

    def test_supplied_client_kept_without_approvals(self, default_client_calls):
        client = _FakeWorkflowClient()
        agent = _make_agent(workflow_client=client)
        assert agent._get_wf_client() is client
        assert default_client_calls == []

    async def test_workflow_tool_start_goes_through_supplied_client(
        self, default_client_calls
    ):
        client = _FakeWorkflowClient()
        executor = _RecordingExecutor()
        agent = _make_agent(executor=executor, workflow_client=client)
        agent.tool_executor.register_tool(agent_to_tool("helper", "Helps"))

        agent._bind_executor("parent", 0, SimpleNamespace(stream_context=None))
        (helper,) = [t for t in executor.bindings[-1].tools if t.name == "helper"]
        await helper.arun(task="summarize")

        assert len(client.scheduled) == 1
        workflow, payload, _ = client.scheduled[0]
        assert workflow.endswith("helper.workflow")
        assert payload["task"] == "summarize"
        assert default_client_calls == []

    def test_approval_event_goes_through_supplied_client(self, default_client_calls):
        client = _FakeWorkflowClient()
        agent = _make_agent(
            hooks=Hooks(before_tool_call=[lambda ctx: None]), workflow_client=client
        )
        agent._persist_pending_approvals = MagicMock()  # type: ignore[method-assign]
        agent._pending_approvals["appr-1"] = {"instance_id": "wf-1"}
        client.mark_running("wf-1")

        agent.raise_approval_event(
            instance_id="wf-1", approval_request_id="appr-1", approved=True
        )

        assert client.queried == ["wf-1"]
        assert client.raised[0]["instance_id"] == "wf-1"
        assert client.raised[0]["event_name"] == "approval_response_appr-1"
        assert default_client_calls == []

    def test_restore_pending_approvals_queries_supplied_client(
        self, default_client_calls, monkeypatch
    ):
        client = _FakeWorkflowClient()
        agent = _make_agent(
            hooks=Hooks(before_tool_call=[lambda ctx: None]), workflow_client=client
        )
        client.mark_running("wf-1")
        monkeypatch.setattr(
            agent.state_store,
            "load",
            lambda **kwargs: {"appr-1": {"instance_id": "wf-1"}},
        )

        agent._restore_pending_approvals()

        assert client.queried == ["wf-1"]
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
