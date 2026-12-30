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

"""Large tool results in an agent run."""

import json
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from dapr_agents.agents.configs import AgentExecutionConfig, ToolExecutionMode
from dapr_agents.agents.durable import DurableAgent
from dapr_agents.tool.base import AgentTool
from dapr_agents.tool.results import MAX_TURN_BYTES
from dapr_agents.types import AssistantMessage
from dapr_agents.types.message import FunctionCall, ToolCall
from tests.agents.durableagent.test_conversation_history import (
    _response,
    _ScriptedLLM,
    _Sidecar,
)
from tests.agents.durableagent.test_durable_executor import (  # noqa: F401
    patch_dapr_check,
    setup_env,
)

pytestmark = pytest.mark.usefixtures("history_path_only")

ROWS = "\n".join(f"row {i}: order {i * 7} is paid" for i in range(100_000))


def _export(size: int) -> str:
    """Export the orders."""
    return ROWS[:size]


def _call(name: str, **arguments: Any):
    call = FunctionCall(name=name, arguments=json.dumps(arguments))
    return _response(
        AssistantMessage(
            content=None,
            tool_calls=[ToolCall(id="c1", type="function", function=call)],
        )
    )


def _answer(text: str = "done"):
    return _response(AssistantMessage(content=text))


def _agent(llm: _ScriptedLLM) -> DurableAgent:
    return DurableAgent(
        name="A",
        llm=llm.mock,
        tools=[AgentTool.from_func(_export)],
        execution=AgentExecutionConfig(
            tool_execution_mode=ToolExecutionMode.SEQUENTIAL
        ),
    )


def _tool_replies(prompt: List[Dict[str, Any]]) -> List[str]:
    return [m["content"] for m in prompt if m["role"] == "tool"]


def test_a_normal_result_reaches_the_model_whole(caplog):
    llm = _ScriptedLLM([_call("Export", size=1_000_000), _answer()])

    _Sidecar(_agent(llm)).run("export")

    assert _tool_replies(llm.prompts[-1]) == [ROWS[:1_000_000]]
    assert "shortened the tool results" not in caplog.text


def test_a_turn_dapr_cannot_carry_is_shortened(caplog):
    llm = _ScriptedLLM([_call("Export", size=2_500_000), _answer()])
    sidecar = _Sidecar(_agent(llm))

    sidecar.run("export")

    assert len(json.dumps(sidecar.llm_inputs()[-1])) < MAX_TURN_BYTES
    assert "are left out here" in _tool_replies(llm.prompts[-1])[0]
    assert "shortened the tool results of one turn" in caplog.text


def test_replay_does_not_repeat_the_warning(caplog):
    agent = _agent(_ScriptedLLM([]))
    ctx = SimpleNamespace(is_replaying=True, instance_id="run-1")

    agent._shorten_replies(ctx, [{"role": "tool", "content": "x" * 2_500_000}])

    assert "shortened the tool results" not in caplog.text
