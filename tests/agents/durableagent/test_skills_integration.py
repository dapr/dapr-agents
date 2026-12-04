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

import json
import os
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest
from dapr.ext.workflow import WorkflowActivityContext
from dapr_agents.agents.configs import (
    AgentExecutionConfig,
    AgentPubSubConfig,
    AgentStateConfig,
)
from dapr_agents.agents.durable import DurableAgent
from dapr_agents.hooks import (
    Deny,
    Hooks,
    Mutate,
    Proceed,
    RequireApproval,
    Skip,
    ToolHookContext,
)
from dapr_agents.llm import OpenAIChatClient
from dapr_agents.skills import Skill, SkillResource
from dapr_agents.storage.daprstores.stateservice import StateStoreService
from dapr_agents.types import AssistantMessage, LLMChatCandidate, LLMChatResponse
from tests.agents.durableagent.test_durable_agent import MockDaprClient


@pytest.fixture(autouse=True)
def dapr_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    os.environ["OPENAI_API_KEY"] = "test-api-key"
    client = MockDaprClient()
    monkeypatch.setattr("dapr.clients.DaprClient", lambda: client)
    monkeypatch.setattr(
        "dapr_agents.storage.daprstores.base.default_dapr_client_factory",
        lambda: client,
    )
    yield
    os.environ.pop("OPENAI_API_KEY", None)


def _agent(*, hooks: Hooks | None = None) -> DurableAgent:
    llm = Mock(spec=OpenAIChatClient)
    llm.generate = AsyncMock()
    llm.prompt_template = None
    llm.__class__.__name__ = "MockLLMClient"
    llm.provider = "MockOpenAIProvider"
    llm.api = "MockOpenAIAPI"
    llm.model = "gpt-4o-mock"
    return DurableAgent(
        name="SkillsMetadataAgent",
        role="Skill assistant",
        goal="Use skills",
        llm=llm,
        skills=[
            Skill(
                name="incident-investigation",
                description="Investigate incidents.",
                instructions="Keep this content out of registry metadata.",
                resources={
                    "reference.md": SkillResource(
                        path="reference.md",
                        content="private resource",
                        media_type="text/markdown",
                    )
                },
            )
        ],
        pubsub=AgentPubSubConfig(
            pubsub_name="testpubsub", agent_topic="SkillsMetadataAgent"
        ),
        state=AgentStateConfig(store=StateStoreService(store_name="teststatestore")),
        execution=AgentExecutionConfig(max_iterations=2),
        hooks=hooks,
    )


def test_agent_metadata_contains_static_skill_tool_definitions_only() -> None:
    agent = _agent()

    tool_names = {tool.name for tool in agent.agent_metadata.tools or []}
    serialized = agent.agent_metadata.model_dump_json()

    assert {"load_skill", "read_skill_resource"}.issubset(tool_names)
    assert "Keep this content out of registry metadata." not in serialized
    assert "private resource" not in serialized
    assert "_skill_runtime" not in serialized


def test_parallel_skill_tools_activate_before_resource_read() -> None:
    """Same-turn resource reads wait for matching skill activation."""
    agent = _agent()
    ctx = MagicMock()
    ctx.instance_id = "workflow-1"
    ctx.is_patched.return_value = True
    ctx.current_utc_datetime.isoformat.return_value = "2026-01-01T00:00:00+00:00"
    ctx.call_activity.side_effect = lambda *args, **kwargs: MagicMock(name=args[0])
    ctx.call_child_workflow.return_value = MagicMock()

    skill_name = "incident-investigation"
    # The dependent read deliberately precedes activation in model output.
    tool_calls = [
        {
            "id": "read",
            "function": {
                "name": "read_skill_resource",
                "arguments": json.dumps({"name": skill_name, "path": "reference.md"}),
            },
        },
        {
            "id": "load",
            "function": {
                "name": "load_skill",
                "arguments": json.dumps({"name": skill_name}),
            },
        },
    ]
    load_result = {
        "role": "tool",
        "name": "load_skill",
        "tool_call_id": "load",
        "content": "loaded",
    }
    read_result = {
        "role": "tool",
        "name": "read_skill_resource",
        "tool_call_id": "read",
        "content": "read",
    }

    workflow = agent.agent_workflow(ctx, {"task": "use skills"})
    next(workflow)
    workflow.send(None)
    workflow.send(
        [
            {
                "name": skill_name,
                "description": "Investigate incidents.",
                "_source_id": f"direct:{skill_name}",
            }
        ]
    )

    with patch("dapr.ext.workflow.when_all", side_effect=["load-phase", "read-phase"]):
        workflow.send({"tool_calls": tool_calls})

        run_tool_name = agent._activity_name(agent.run_tool)
        run_tool_calls = [
            call
            for call in ctx.call_activity.call_args_list
            if call.args[0] == run_tool_name
        ]
        assert [call.kwargs["input"]["tool_call"]["id"] for call in run_tool_calls] == [
            "load"
        ]

        workflow.send([load_result])
        run_tool_calls = [
            call
            for call in ctx.call_activity.call_args_list
            if call.args[0] == run_tool_name
        ]
        assert [call.kwargs["input"]["tool_call"]["id"] for call in run_tool_calls] == [
            "load",
            "read",
        ]

        workflow.send([read_result])

        save_tool_results_name = agent._activity_name(agent.save_tool_results)
        save_calls = [
            call
            for call in ctx.call_activity.call_args_list
            if call.args[0] == save_tool_results_name
        ]
        assert [
            result["tool_call_id"]
            for result in save_calls[-1].kwargs["input"]["tool_results"]
        ] == ["read", "load"]

    workflow.close()


def test_mutated_skill_activation_updates_dependency_barrier() -> None:
    """The barrier uses the post-hook skill name for activation dependencies."""

    def mutate_activation(context: ToolHookContext) -> Mutate | None:
        if context.step_name == "load_skill":
            return Mutate(payload={"name": "incident-investigation"})
        return None

    agent = _agent(hooks=Hooks(before_tool_call=[mutate_activation]))
    ctx = MagicMock()
    ctx.instance_id = "workflow-1"
    ctx.is_patched.return_value = True
    ctx.current_utc_datetime.isoformat.return_value = "2026-01-01T00:00:00+00:00"
    ctx.call_activity.side_effect = lambda *args, **kwargs: MagicMock(name=args[0])
    ctx.call_child_workflow.return_value = MagicMock()

    tool_calls = [
        {
            "id": "read",
            "function": {
                "name": "read_skill_resource",
                "arguments": json.dumps(
                    {"name": "incident-investigation", "path": "reference.md"}
                ),
            },
        },
        {
            "id": "load",
            "function": {
                "name": "load_skill",
                "arguments": json.dumps({"name": "other-skill"}),
            },
        },
    ]

    workflow = agent.agent_workflow(ctx, {"task": "use skills"})
    next(workflow)
    workflow.send(None)
    workflow.send(
        [
            {
                "name": "incident-investigation",
                "description": "Investigate incidents.",
                "_source_id": "direct:incident-investigation",
            }
        ]
    )

    with patch("dapr.ext.workflow.when_all", return_value="phase"):
        workflow.send({"tool_calls": tool_calls})

    run_tool_name = agent._activity_name(agent.run_tool)
    run_tool_calls = [
        call
        for call in ctx.call_activity.call_args_list
        if call.args[0] == run_tool_name
    ]
    # The hook changes the activation name before planning, so the dependent
    # read is deferred even though the model emitted it first.
    assert [call.kwargs["input"]["tool_call"]["id"] for call in run_tool_calls] == [
        "load"
    ]
    assert json.loads(
        run_tool_calls[0].kwargs["input"]["tool_call"]["function"]["arguments"]
    ) == {"name": "incident-investigation"}
    workflow.close()


def _start_skill_workflow(agent: DurableAgent, ctx: MagicMock):
    workflow = agent.agent_workflow(ctx, {"task": "use skills"})
    next(workflow)
    workflow.send(None)
    workflow.send(
        [
            {
                "name": "incident-investigation",
                "description": "Investigate incidents.",
                "_source_id": "direct:incident-investigation",
            }
        ]
    )
    return workflow


@pytest.mark.parametrize(
    "tool_name, arguments, decision, expected_content",
    [
        (
            "load_skill",
            {"name": "incident-investigation"},
            Deny(reason="blocked by policy"),
            "not executed",
        ),
        (
            "load_skill",
            {"name": "incident-investigation"},
            Skip(result="cached skill result"),
            "cached skill result",
        ),
        (
            "read_skill_resource",
            {"name": "incident-investigation", "path": "reference.md"},
            Deny(reason="blocked by policy"),
            "not executed",
        ),
        (
            "read_skill_resource",
            {"name": "incident-investigation", "path": "reference.md"},
            Skip(result="cached resource result"),
            "cached resource result",
        ),
    ],
    ids=["deny-load", "skip-load", "deny-read", "skip-read"],
)
def test_skill_hook_decisions_bypass_skill_runtime(
    tool_name: str,
    arguments: dict[str, str],
    decision: Deny | Skip,
    expected_content: str,
) -> None:
    """Deny and Skip apply before a skill call reaches the runtime activity."""
    seen: list[str] = []

    def hook(context: ToolHookContext):
        seen.append(context.step_name)
        return decision

    agent = _agent(hooks=Hooks(before_tool_call=[hook]))
    ctx = MagicMock()
    ctx.instance_id = "workflow-1"
    ctx.is_patched.return_value = True
    ctx.current_utc_datetime.isoformat.return_value = "2026-01-01T00:00:00+00:00"
    ctx.call_activity.side_effect = lambda *args, **kwargs: MagicMock(name=args[0])
    ctx.call_child_workflow.return_value = MagicMock()

    workflow = _start_skill_workflow(agent, ctx)
    tool_call = {
        "id": "skill-tool",
        "function": {"name": tool_name, "arguments": json.dumps(arguments)},
    }
    workflow.send({"tool_calls": [tool_call]})

    called_names = [call.args[0] for call in ctx.call_activity.call_args_list]
    assert seen == [tool_name]
    assert agent._activity_name(agent.run_tool) not in called_names
    save_call = next(
        call
        for call in ctx.call_activity.call_args_list
        if call.args[0] == agent._activity_name(agent.save_tool_results)
    )
    assert expected_content in save_call.kwargs["input"]["tool_results"][0]["content"]
    workflow.close()


def test_skill_hook_proceed_reaches_skill_runtime() -> None:
    """Proceed leaves the normal skill runtime/activity route unchanged."""
    agent = _agent(hooks=Hooks(before_tool_call=[lambda _: Proceed()]))
    ctx = MagicMock()
    ctx.instance_id = "workflow-1"
    ctx.is_patched.return_value = True
    ctx.current_utc_datetime.isoformat.return_value = "2026-01-01T00:00:00+00:00"
    ctx.call_activity.side_effect = lambda *args, **kwargs: MagicMock(name=args[0])
    ctx.call_child_workflow.return_value = MagicMock()

    workflow = _start_skill_workflow(agent, ctx)
    tool_call = {
        "id": "load",
        "function": {
            "name": "load_skill",
            "arguments": json.dumps({"name": "incident-investigation"}),
        },
    }
    with patch("dapr.ext.workflow.when_all", return_value="phase"):
        workflow.send({"tool_calls": [tool_call]})

    run_tool_call = next(
        call
        for call in ctx.call_activity.call_args_list
        if call.args[0] == agent._activity_name(agent.run_tool)
    )
    assert run_tool_call.kwargs["input"]["tool_call"] == tool_call
    workflow.close()


@pytest.mark.parametrize("approved", [False, True], ids=["denied", "approved"])
def test_skill_hook_approval_controls_skill_runtime(approved: bool) -> None:
    """Approval gates the skill runtime just like other tool execution."""
    event_task = MagicMock()
    event_task.get_result.return_value = {
        "approval_request_id": "approval-1",
        "approved": approved,
    }

    def hook(_: ToolHookContext):
        return RequireApproval(reason="skill access requires approval")

    agent = _agent(hooks=Hooks(before_tool_call=[hook]))
    ctx = MagicMock()
    ctx.instance_id = "workflow-1"
    ctx.is_patched.return_value = True
    ctx.current_utc_datetime.isoformat.return_value = "2026-01-01T00:00:00+00:00"
    ctx.call_activity.side_effect = lambda *args, **kwargs: MagicMock(name=args[0])
    ctx.call_child_workflow.return_value = MagicMock()
    ctx.wait_for_external_event.return_value = event_task
    ctx.create_timer.return_value = MagicMock()

    workflow = _start_skill_workflow(agent, ctx)
    tool_call = {
        "id": "load",
        "function": {
            "name": "load_skill",
            "arguments": json.dumps({"name": "incident-investigation"}),
        },
    }
    with patch("dapr.ext.workflow.when_any", return_value=event_task):
        workflow.send({"tool_calls": [tool_call]})
        workflow.send(None)
        workflow.send(event_task)

    run_tool_calls = [
        call
        for call in ctx.call_activity.call_args_list
        if call.args[0] == agent._activity_name(agent.run_tool)
    ]
    assert bool(run_tool_calls) is approved
    workflow.close()


def test_mutated_skill_resource_updates_dependency_barrier_and_dispatch() -> None:
    """Mutated resource arguments must drive both planning and execution."""

    def mutate_resource(context: ToolHookContext) -> Mutate | None:
        if context.step_name == "read_skill_resource":
            return Mutate(
                payload={
                    "name": "incident-investigation",
                    "path": "reference.md",
                }
            )
        return None

    agent = _agent(hooks=Hooks(before_tool_call=[mutate_resource]))
    ctx = MagicMock()
    ctx.instance_id = "workflow-1"
    ctx.is_patched.return_value = True
    ctx.current_utc_datetime.isoformat.return_value = "2026-01-01T00:00:00+00:00"
    ctx.call_activity.side_effect = lambda *args, **kwargs: MagicMock(name=args[0])
    ctx.call_child_workflow.return_value = MagicMock()

    tool_calls = [
        {
            "id": "read",
            "function": {
                "name": "read_skill_resource",
                "arguments": json.dumps({"name": "other-skill", "path": "wrong.md"}),
            },
        },
        {
            "id": "load",
            "function": {
                "name": "load_skill",
                "arguments": json.dumps({"name": "incident-investigation"}),
            },
        },
    ]
    workflow = _start_skill_workflow(agent, ctx)

    with patch("dapr.ext.workflow.when_all", side_effect=["load-phase", "read-phase"]):
        workflow.send({"tool_calls": tool_calls})
        run_tool_name = agent._activity_name(agent.run_tool)
        initial_calls = [
            call
            for call in ctx.call_activity.call_args_list
            if call.args[0] == run_tool_name
        ]
        assert [call.kwargs["input"]["tool_call"]["id"] for call in initial_calls] == [
            "load"
        ]

        workflow.send(
            [
                {
                    "role": "tool",
                    "name": "load_skill",
                    "tool_call_id": "load",
                    "content": "loaded",
                }
            ]
        )
        read_call = [
            call
            for call in ctx.call_activity.call_args_list
            if call.args[0] == run_tool_name
        ][-1]
        effective_call = read_call.kwargs["input"]["tool_call"]
        assert json.loads(effective_call["function"]["arguments"]) == {
            "name": "incident-investigation",
            "path": "reference.md",
        }
        assert agent._skill_runtime is not None
        assert read_call.kwargs["input"]["skill_operation_key"] == (
            agent._skill_runtime.operation_key("workflow-1", 1, 0, effective_call)
        )

        workflow.send(
            {
                "role": "tool",
                "name": "read_skill_resource",
                "tool_call_id": "read",
                "content": "read",
            }
        )
    workflow.close()


@pytest.mark.parametrize(
    "blocked_decision",
    [Deny(reason="blocked by policy"), Skip(result="activation skipped")],
    ids=["deny", "skip"],
)
def test_blocked_skill_activation_does_not_authorize_dependent_read(
    blocked_decision: Deny | Skip,
) -> None:
    """A blocked activation cannot satisfy a same-turn resource dependency."""

    def hook(context: ToolHookContext) -> Deny | Skip | Proceed:
        if context.step_name == "load_skill":
            return blocked_decision
        return Proceed()

    agent = _agent(hooks=Hooks(before_tool_call=[hook]))
    ctx = MagicMock()
    ctx.instance_id = "workflow-1"
    ctx.is_patched.return_value = True
    ctx.current_utc_datetime.isoformat.return_value = "2026-01-01T00:00:00+00:00"
    ctx.call_activity.side_effect = lambda *args, **kwargs: MagicMock(name=args[0])
    ctx.call_child_workflow.return_value = MagicMock()

    workflow = _start_skill_workflow(agent, ctx)
    tool_calls = [
        {
            "id": "read",
            "function": {
                "name": "read_skill_resource",
                "arguments": json.dumps(
                    {"name": "incident-investigation", "path": "reference.md"}
                ),
            },
        },
        {
            "id": "load",
            "function": {
                "name": "load_skill",
                "arguments": json.dumps({"name": "incident-investigation"}),
            },
        },
    ]
    with patch("dapr.ext.workflow.when_all", return_value="phase"):
        workflow.send({"tool_calls": tool_calls})

    run_tool_name = agent._activity_name(agent.run_tool)
    run_tool_calls = [
        call
        for call in ctx.call_activity.call_args_list
        if call.args[0] == run_tool_name
    ]
    assert [call.kwargs["input"]["tool_call"]["id"] for call in run_tool_calls] == [
        "read"
    ]
    workflow.close()


def test_skill_runtime_plans_activation_before_dependent_reads() -> None:
    """The planner detects dependencies regardless of tool-call order."""
    agent = _agent()
    assert agent._skill_runtime is not None

    plan = agent._skill_runtime._skill_dispatch_plan(
        [
            {
                "function": {
                    "name": "read_skill_resource",
                    "arguments": json.dumps(
                        {"name": "incident-investigation", "path": "reference.md"}
                    ),
                }
            },
            {
                "function": {
                    "name": "load_skill",
                    "arguments": json.dumps({"name": "incident-investigation"}),
                }
            },
        ]
    )

    assert plan.activation_indexes == frozenset({1})
    assert plan.deferred_resource_indexes == frozenset({0})


def test_catalog_is_not_injected_without_a_run_catalog() -> None:
    agent = _agent()
    messages = agent.prompting_helper.build_initial_messages(chat_history=[])

    assert not any(
        message.get("content", "").startswith("# Available Skills")
        for message in messages
        if isinstance(message, dict)
    )


@pytest.mark.parametrize("patched", [False, True])
def test_agent_workflow_patches_skill_discovery_activity(patched: bool) -> None:
    """Discovery is version-gated so old workflow histories keep their activity order."""
    agent = _agent()
    ctx = MagicMock()
    ctx.instance_id = "workflow-1"
    ctx.is_patched.return_value = patched
    ctx.current_utc_datetime.isoformat.return_value = "2026-01-01T00:00:00+00:00"
    ctx.call_activity.side_effect = lambda *args, **kwargs: MagicMock()
    ctx.call_child_workflow.return_value = MagicMock()

    workflow = agent.agent_workflow(ctx, {"task": "use skills"})
    next(workflow)
    workflow.send(None)

    activity_names = [call.args[0] for call in ctx.call_activity.call_args_list]
    discovery_name = agent._activity_name(agent.discover_skill_catalog)
    if patched:
        assert discovery_name in activity_names
        # Initial state recording must remain before patched skill discovery.
        assert activity_names.index(discovery_name) == 1
    else:
        assert discovery_name not in activity_names
    workflow.close()
    ctx.is_patched.assert_called_once_with("dapr-agents-skills-v1")


def test_empty_catalog_is_omitted_from_llm_activity_input() -> None:
    agent = _agent()
    ctx = MagicMock()
    ctx.instance_id = "workflow-1"
    ctx.is_patched.return_value = True
    ctx.current_utc_datetime.isoformat.return_value = "2026-01-01T00:00:00+00:00"
    ctx.call_activity.side_effect = lambda *args, **kwargs: MagicMock()
    ctx.call_child_workflow.return_value = MagicMock()

    workflow = agent.agent_workflow(ctx, {"task": "use skills"})
    next(workflow)
    workflow.send(None)
    workflow.send([])

    call_llm_name = agent._activity_name(agent.call_llm)
    call_llm_calls = [
        call
        for call in ctx.call_activity.call_args_list
        if call.args[0] == call_llm_name
    ]

    assert len(call_llm_calls) == 1
    assert "skill_catalog" not in call_llm_calls[0].kwargs["input"]
    workflow.close()


def test_call_llm_without_catalog_filters_skill_tools() -> None:
    agent = _agent()
    agent.llm.generate = Mock(
        return_value=LLMChatResponse(
            results=[
                LLMChatCandidate(
                    message=AssistantMessage(content="done"), finish_reason="stop"
                )
            ]
        )
    )
    agent._infra.get_state = Mock(
        return_value=MagicMock(messages=[], stream_context=None)
    )
    agent._reconstruct_conversation_history = Mock(return_value=[])
    agent._sync_system_messages_with_state = Mock()
    agent._process_user_message = Mock()
    agent._save_assistant_message = Mock()
    agent.save_state = Mock()
    agent._get_last_user_message = Mock(return_value=None)
    agent.text_formatter = Mock()
    ctx = Mock(spec=WorkflowActivityContext)
    ctx.workflow_id = "wf-1"
    ctx.task_id = 1

    agent.call_llm(
        ctx,
        {"instance_id": "wf-1", "task": None, "source": "direct"},
    )

    tools = agent.llm.generate.call_args.kwargs.get("tools", [])
    assert {tool.name for tool in tools}.isdisjoint(
        {"load_skill", "read_skill_resource"}
    )
