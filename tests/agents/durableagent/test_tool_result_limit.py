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
import subprocess
import sys
import textwrap
from types import SimpleNamespace
from typing import Any, Dict, List, Sequence, Set
from unittest.mock import Mock

import pytest

from dapr_agents.agents.configs import (
    AgentExecutionConfig,
    OrchestrationMode,
    ToolExecutionMode,
)
from dapr_agents.agents.durable import DurableAgent
from dapr_agents.agents.executors import AgentExecutorBase
from dapr_agents.tool.base import AgentTool
from dapr_agents.tool.result_tools import result_ref
from dapr_agents.tool.results import MAX_TURN_BYTES
from dapr_agents.types import AssistantMessage
from dapr_agents.types.exceptions import AgentToolExecutorError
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
LOOKUP_TOOLS = {"read_tool_result", "search_tool_result"}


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


def _agent(
    llm: _ScriptedLLM, tools: Sequence[AgentTool] = (), **execution: Any
) -> DurableAgent:
    return DurableAgent(
        name="A",
        llm=llm.mock,
        tools=[AgentTool.from_func(_export), *tools],
        execution=AgentExecutionConfig(
            tool_execution_mode=ToolExecutionMode.SEQUENTIAL, **execution
        ),
    )


def _tool_names(agent: DurableAgent) -> Set[str]:
    return set(agent.tool_executor.get_tool_names())


def _tool_replies(prompt: List[Dict[str, Any]]) -> List[str]:
    return [m["content"] for m in prompt if m["role"] == "tool"]


def test_a_normal_result_reaches_the_model_whole():
    llm = _ScriptedLLM([_call("Export", size=1_000_000), _answer()])

    _Sidecar(_agent(llm)).run("export")

    assert _tool_replies(llm.prompts[-1]) == [ROWS[:1_000_000]]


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


def test_agents_without_the_option_get_no_lookup_tools():
    assert not LOOKUP_TOOLS & _tool_names(_agent(_ScriptedLLM([])))


def test_model_finds_what_was_left_out():
    """The marker's ref leads the lookup tools to the full text in the history."""
    ref = result_ref(ROWS[:1_000_000])
    search = _call("search_tool_result", ref=ref, phrases=["row 20000:"])
    llm = _ScriptedLLM([_call("Export", size=1_000_000), search, _answer()])

    _Sidecar(_agent(llm, max_tool_result_chars=2_000)).run("find it")

    shortened, found = _tool_replies(llm.prompts[-1])
    assert len(shortened) <= 2_000
    assert ref in shortened and "row 20000" not in shortened
    assert "row 20000: order 140000" in found


def test_lookup_of_an_unknown_ref_reaches_the_model_as_an_error():
    llm = _ScriptedLLM([_call("read_tool_result", ref="0" * 12), _answer()])

    _Sidecar(_agent(llm, max_tool_result_chars=2_000)).run("read")

    assert "no full result with ref 000000000000" in _tool_replies(llm.prompts[-1])[0]


def test_orchestrators_get_no_lookup_tools(caplog):
    agent = _agent(
        _ScriptedLLM([]),
        max_tool_result_chars=2_000,
        orchestration_mode=OrchestrationMode.ROUNDROBIN,
    )
    assert not LOOKUP_TOOLS & _tool_names(agent)
    assert "ignores max_tool_result_chars" in caplog.text


def test_agents_with_an_executor_get_no_lookup_tools(caplog):
    agent = DurableAgent(
        name="A",
        executor=Mock(spec=AgentExecutorBase),
        execution=AgentExecutionConfig(max_tool_result_chars=2_000),
    )
    assert not LOOKUP_TOOLS & _tool_names(agent)
    assert "ignores max_tool_result_chars" in caplog.text


def test_a_tool_of_the_same_name_is_refused():
    def read_tool_result() -> str:
        """Mine."""
        return ""

    mine = AgentTool.from_func(read_tool_result)
    with pytest.raises(AgentToolExecutorError, match="already registered"):
        _agent(_ScriptedLLM([]), tools=[mine], max_tool_result_chars=2_000)


def test_recorded_results_are_read_from_real_history_protos():
    """Every route's result, decoded the way the SDK decodes it for the workflow.

    Runs in a clean interpreter: this suite's conftest replaces the dapr
    package with mocks, so real protos can't be built in-process.
    """
    script = textwrap.dedent(
        """
        import dataclasses, json
        import dapr.ext.workflow._durabletask.internal.helpers as h
        from dapr.ext.workflow._durabletask.internal.shared import to_json
        from dapr_agents.agents.conversation import recorded_tool_results
        from dapr_agents.agents.durable import from_json

        @dataclasses.dataclass
        class Page:
            id: int

        text = [{"type": "text", "text": "from mcp"}]
        mcp = {"isError": False, "content": text}
        mcp_without_flag = {"content": text, "structuredContent": {"result": "from mcp"}}
        events = [
            h.new_task_scheduled_event(0, "run_tool", "{}"),
            h.new_task_completed_event(0, to_json({"role": "tool", "content": "local"})),
            h.new_child_workflow_completed_event(1, to_json(mcp)),
            h.new_child_workflow_completed_event(2, to_json(Page(7))),
            h.new_child_workflow_completed_event(3, to_json(mcp_without_flag)),
            h.new_task_scheduled_event(4, "tool_with_workflow_context", "{}"),
            h.new_task_completed_event(4, to_json({"rows": 9})),
            h.new_task_completed_event(5),
        ]
        print(json.dumps(list(recorded_tool_results(events, "run_tool", from_json))))
        """
    )
    out = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    assert json.loads(out.stdout.strip().splitlines()[-1]) == [
        "local",
        "from mcp",
        '{"id": 7}',
        '{"content": [{"type": "text", "text": "from mcp"}], '
        '"structuredContent": {"result": "from mcp"}}',
        '{"rows": 9}',
        "null",
    ]
