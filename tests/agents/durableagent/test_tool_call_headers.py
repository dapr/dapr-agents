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

"""Tests for DurableAgent(tool_call_headers=...).

The run_tool activities are scheduled with history propagation only when the
option is set, and inside the activity the headers derived from the run's
start event are the tool call's headers (dapr_agents.tool.headers).
"""

import json
import os
from datetime import timedelta
from types import SimpleNamespace
from typing import Dict, List, Mapping, Optional
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
from dapr.ext.workflow import DaprWorkflowContext, PropagationScope

from dapr_agents.agents.configs import (
    AgentExecutionConfig,
    AgentPubSubConfig,
    AgentStateConfig,
    ToolExecutionMode,
)
from dapr_agents.agents.durable import DurableAgent
from dapr_agents.llm import OpenAIChatClient
from dapr_agents.storage.daprstores.stateservice import StateStoreService
from dapr_agents.tool.base import AgentTool
from dapr_agents.tool.headers import get_tool_call_headers
from dapr_agents.types import WorkflowRunStart

GRANT_TAG = "example.com/grant"


@pytest.fixture(autouse=True)
def patch_dapr_check(monkeypatch):
    import dapr.ext.workflow as wf

    mock_runtime = Mock(spec=wf.WorkflowRuntime)
    monkeypatch.setattr(wf, "WorkflowRuntime", lambda: mock_runtime)

    class MockRetryPolicy:
        def __init__(
            self,
            max_number_of_attempts=1,
            first_retry_interval=timedelta(seconds=1),
            max_retry_interval=timedelta(seconds=60),
            backoff_coefficient=2.0,
            retry_timeout: Optional[timedelta] = None,
        ):
            pass

    monkeypatch.setattr(wf, "RetryPolicy", MockRetryPolicy)
    yield mock_runtime


class MockDaprClient:
    def __init__(self, *args, **kwargs):
        self.get_state = MagicMock(return_value=Mock(data=None, json=lambda: {}))
        self.save_state = MagicMock()
        self.delete_state = MagicMock()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def __call__(self, *args, **kwargs):
        return self

    def get_metadata(self):
        resp = MagicMock()
        resp.registered_components = []
        resp.application_id = "test-app"
        return resp


@pytest.fixture(autouse=True)
def setup_env(monkeypatch):
    os.environ["OPENAI_API_KEY"] = "test-key"
    mock_client = MockDaprClient()
    monkeypatch.setattr("dapr.clients.DaprClient", lambda *a, **kw: mock_client)
    monkeypatch.setattr(
        "dapr_agents.storage.daprstores.base.default_dapr_client_factory",
        lambda: mock_client,
    )
    yield
    os.environ.pop("OPENAI_API_KEY", None)


@pytest.fixture
def mock_llm():
    m = Mock(spec=OpenAIChatClient)
    m.generate = AsyncMock()
    m.prompt_template = None
    m.__class__.__name__ = "MockLLMClient"
    m.provider = "MockProvider"
    m.api = "MockAPI"
    m.model = "gpt-4o-mock"
    return m


@pytest.fixture
def mock_ctx():
    ctx = DaprWorkflowContext()
    ctx.instance_id = "wf-headers-test"
    ctx.is_replaying = False
    ctx.is_patched = Mock(return_value=False)  # old path
    ctx.call_activity = Mock()
    ctx.set_custom_status = Mock()
    ctx.current_utc_datetime = Mock()
    ctx.current_utc_datetime.isoformat = Mock(return_value="2024-01-01T00:00:00.000000")
    return ctx


def grant_headers(start: WorkflowRunStart) -> Mapping[str, str]:
    """A header provider: the run's grant tag and execution, or nothing."""
    grant = start.tags.get(GRANT_TAG)
    if not grant:
        return {}
    return {"x-grant": grant, "x-execution": start.execution_id}


def echo_headers() -> str:
    """Return the headers this tool call would send, as JSON."""
    return json.dumps(get_tool_call_headers(), sort_keys=True)


def make_agent(mock_llm, tool_call_headers=None, mode=ToolExecutionMode.PARALLEL):
    return DurableAgent(
        name="HeadersTestAgent",
        role="Headers Tester",
        goal="Test tool call headers",
        instructions=[],
        llm=mock_llm,
        tools=[
            AgentTool(
                name="EchoHeaders",
                description="Return the tool call's headers",
                func=echo_headers,
            )
        ],
        pubsub=AgentPubSubConfig(
            pubsub_name="testpubsub", agent_topic="HeadersTestAgent"
        ),
        state=AgentStateConfig(store=StateStoreService(store_name="teststatestore")),
        execution=AgentExecutionConfig(max_iterations=3, tool_execution_mode=mode),
        tool_call_headers=tool_call_headers,
    )


def tool_call(call_id: str = "call-1") -> Dict:
    return {"id": call_id, "function": {"name": "EchoHeaders", "arguments": "{}"}}


def run_tool_calls(agent: DurableAgent, ctx) -> List:
    """Drive one tool-bearing turn and return the run_tool call_activity calls."""
    gen = agent.agent_workflow(ctx, {"task": "do something"})
    next(gen)  # record_initial_entry
    gen.send(None)  # call_llm
    gen.send({"tool_calls": [tool_call("a"), tool_call("b")]})  # run_tool
    gen.close()
    return [
        c
        for c in ctx.call_activity.call_args_list
        if c[0][0] == agent._activity_name(agent.run_tool)
    ]


def activity_ctx(tags: Optional[Dict[str, str]], workflow_id: str = "run-1"):
    """A run_tool activity context; ``tags=None`` means no propagated history.

    The history holds the run's start event alone, as START_EVENT_ONLY
    propagation delivers it.
    """
    history = None
    if tags is not None:
        started = SimpleNamespace(
            tags=tags,
            workflowInstance=SimpleNamespace(
                executionId=SimpleNamespace(value="exec-1")
            ),
        )
        start_event = SimpleNamespace(
            HasField=lambda name: name == "executionStarted",
            executionStarted=started,
        )
        history = SimpleNamespace(
            get_events_by_instance_id=lambda instance_id: (
                [start_event] if instance_id == workflow_id else []
            )
        )
    return SimpleNamespace(
        workflow_id=workflow_id, get_propagated_history=Mock(return_value=history)
    )


def run_echo_tool(agent: DurableAgent, ctx) -> str:
    result = agent.run_tool(
        ctx,
        {"tool_call": tool_call(), "instance_id": ctx.workflow_id, "order": 0},
    )
    return result["content"]


# -- Scheduling --------------------------------------------------------------


@pytest.mark.parametrize(
    "mode", [ToolExecutionMode.PARALLEL, ToolExecutionMode.SEQUENTIAL]
)
def test_run_tool_requests_propagation_when_configured(mock_llm, mock_ctx, mode):
    agent = make_agent(mock_llm, tool_call_headers=grant_headers, mode=mode)

    calls = run_tool_calls(agent, mock_ctx)

    assert calls, "no run_tool activity was scheduled"
    for c in calls:
        assert c[1]["propagation"] is PropagationScope.START_EVENT_ONLY


@pytest.mark.parametrize(
    "mode", [ToolExecutionMode.PARALLEL, ToolExecutionMode.SEQUENTIAL]
)
def test_run_tool_requests_no_propagation_by_default(mock_llm, mock_ctx, mode):
    agent = make_agent(mock_llm, mode=mode)

    calls = run_tool_calls(agent, mock_ctx)

    assert calls, "no run_tool activity was scheduled"
    for c in calls:
        assert "propagation" not in c[1]


def test_other_activities_request_no_propagation(mock_llm, mock_ctx):
    agent = make_agent(mock_llm, tool_call_headers=grant_headers)

    run_tool_calls(agent, mock_ctx)

    others = [
        c
        for c in mock_ctx.call_activity.call_args_list
        if c[0][0] != agent._activity_name(agent.run_tool)
    ]
    assert others
    for c in others:
        assert "propagation" not in c[1]


# -- Headers inside run_tool ---------------------------------------------------


def test_run_tool_sends_headers_derived_from_the_start_event(mock_llm):
    agent = make_agent(mock_llm, tool_call_headers=grant_headers)

    content = run_echo_tool(agent, activity_ctx({GRANT_TAG: "g-123"}))

    assert json.loads(content) == {"x-execution": "exec-1", "x-grant": "g-123"}


def test_start_event_only_history_yields_the_same_headers_as_own_history(mock_llm):
    agent = make_agent(mock_llm, tool_call_headers=grant_headers)
    start_only = activity_ctx({GRANT_TAG: "g-123"})
    start_event = start_only.get_propagated_history().get_events_by_instance_id(
        "run-1"
    )[0]
    other_event = SimpleNamespace(HasField=lambda name: name == "taskScheduled")
    own_history = activity_ctx({GRANT_TAG: "g-123"})
    own_history.get_propagated_history.return_value = SimpleNamespace(
        # The start event sits mid-history, so the reader must scan for it.
        get_events_by_instance_id=lambda instance_id: (
            [other_event] * 3 + [start_event] + [other_event] * 50
        )
    )

    from_start_only = json.loads(run_echo_tool(agent, start_only))
    from_own_history = json.loads(run_echo_tool(agent, own_history))

    assert from_start_only == {"x-execution": "exec-1", "x-grant": "g-123"}
    assert from_start_only == from_own_history


def test_run_tool_sends_no_headers_when_the_start_event_lacks_the_tag(mock_llm):
    agent = make_agent(mock_llm, tool_call_headers=grant_headers)

    content = run_echo_tool(agent, activity_ctx({"unrelated": "x"}))

    assert json.loads(content) == {}


def test_run_tool_sends_no_headers_without_propagated_history(mock_llm, caplog):
    agent = make_agent(mock_llm, tool_call_headers=grant_headers)

    content = run_echo_tool(agent, activity_ctx(None))

    assert json.loads(content) == {}
    assert "propagated no start event" in caplog.text


def test_run_tool_reads_no_history_when_not_configured(mock_llm):
    agent = make_agent(mock_llm)
    ctx = activity_ctx({GRANT_TAG: "g-123"})

    content = run_echo_tool(agent, ctx)

    assert json.loads(content) == {}
    ctx.get_propagated_history.assert_not_called()


def test_headers_do_not_outlive_the_tool_call(mock_llm):
    agent = make_agent(mock_llm, tool_call_headers=grant_headers)

    run_echo_tool(agent, activity_ctx({GRANT_TAG: "g-123"}))

    assert get_tool_call_headers() == {}


def test_non_string_header_value_fails_the_tool_call_without_echoing_it(mock_llm):
    agent = make_agent(mock_llm, tool_call_headers=lambda start: {"x-grant": 42})

    content = run_echo_tool(agent, activity_ctx({GRANT_TAG: "g-123"}))

    assert "TypeError" in content
    assert "x-grant" in content
    assert "42" not in content
