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

"""Tests for DurableAgent(tool_call_headers=...) on the history-derived conversation.

``test_tool_call_headers`` holds the old path's copy of the scheduling tests;
at the contract release the old copy goes and this module takes its name. The
tests there that call the run_tool activity directly cover both paths.
"""

from typing import List
from unittest.mock import AsyncMock, Mock

import pytest
from dapr.ext.workflow import DaprWorkflowContext, PropagationScope

from dapr_agents.agents.configs import ToolExecutionMode
from dapr_agents.agents.durable import DurableAgent
from dapr_agents.llm import OpenAIChatClient
from tests.agents.durableagent.test_tool_call_headers import (  # noqa: F401
    grant_headers,
    make_agent,
    patch_dapr_check,
    setup_env,
    tool_call,
)

pytestmark = pytest.mark.usefixtures("history_path_only")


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
    ctx.call_activity = Mock()
    ctx.set_custom_status = Mock()
    ctx.current_utc_datetime = Mock()
    ctx.current_utc_datetime.isoformat = Mock(return_value="2024-01-01T00:00:00.000000")
    return ctx


def run_tool_calls(agent: DurableAgent, ctx) -> List:
    """Drive one tool-bearing turn and return the run_tool call_activity calls."""
    gen = agent.agent_workflow(ctx, {"task": "do something"})
    next(gen)  # call_llm
    gen.send({"tool_calls": [tool_call("a"), tool_call("b")]})  # run_tool
    gen.close()
    return [
        c
        for c in ctx.call_activity.call_args_list
        if c[0][0] == agent._activity_name(agent.run_tool)
    ]


@pytest.mark.parametrize(
    "mode", [ToolExecutionMode.PARALLEL, ToolExecutionMode.SEQUENTIAL]
)
def test_run_tool_requests_propagation_when_configured(mock_llm, mock_ctx, mode):
    agent = make_agent(mock_llm, tool_call_headers=grant_headers, mode=mode)

    calls = run_tool_calls(agent, mock_ctx)

    assert calls, "no run_tool activity was scheduled"
    for c in calls:
        assert c[1]["propagation"] is PropagationScope.OWN_HISTORY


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
