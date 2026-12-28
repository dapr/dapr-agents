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

# TODO(@Sicoyle): this test file is a bit of a mess, and needs to be refactored when we clean the remaining classes up.
# Right now we have to do a bunch of patching at the class-level instead of patching at the instance-level.
# In future, we should do dependency injection instead of patching at the class-level to make it easier to test.
# This applies to all areas in this file where we have with patch.object()...
"""Tests for the history-derived conversation path.

``test_durable_agent`` holds the old path's copy; at the contract release
the old copy goes and this module takes its name.
"""

from datetime import timedelta
import asyncio
import json
import os
from typing import Any, Dict, Optional
from unittest.mock import AsyncMock, Mock, patch, MagicMock

import pytest
from dapr.ext.workflow import DaprWorkflowContext

from dapr_agents.agents.durable import DurableAgent
from dapr_agents.agents.constants import AGENT_DEFAULT_MAX_ITERATIONS
from dapr_agents.agents.configs import (
    AgentPubSubConfig,
    AgentStateConfig,
    AgentRegistryConfig,
    AgentMemoryConfig,
    AgentExecutionConfig,
    BuiltinTool,
    ToolExecutionMode,
    WorkflowRetryPolicy,
)
from dapr_agents.agents.schemas import (
    AgentWorkflowEntry,
)
from dapr_agents.llm import OpenAIChatClient
from dapr_agents.memory import ConversationDaprStateMemory
from dapr_agents.storage.daprstores.stateservice import StateStoreService
from dapr_agents.tool.base import AgentTool
from dapr_agents.tool.workflow.agent_tool import agent_to_tool
from dapr_agents.tool.workflow.tool_context import WorkflowContextInjectedTool
from dapr_agents.types import AgentError


pytestmark = pytest.mark.usefixtures("history_path_only")


def _activity_method_name(activity: object) -> str:
    """Return the trailing method segment of an activity reference.

    Activities are registered with agent-scoped names like
    ``dapr.agents.<AgentName>.<method>``; tests assert on the method
    segment so they are insensitive to the scoping prefix. Accepts a
    scoped string name, a bound method, or a function reference.
    """
    if hasattr(activity, "__name__"):
        name = activity.__name__
    elif hasattr(activity, "__func__"):
        name = activity.__func__.__name__
    else:
        name = str(activity)
    return name.rsplit(".", 1)[-1] if "." in name else name


# We need this otherwise these tests all fail since they require Dapr to be available.
@pytest.fixture(autouse=True)
def patch_dapr_check(monkeypatch):
    """Mock Dapr dependencies to prevent requiring a running Dapr instance."""
    from unittest.mock import Mock
    import dapr.ext.workflow as wf

    # Mock WorkflowRuntime to prevent Dapr checks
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
            self.max_number_of_attempts = max_number_of_attempts
            self.first_retry_interval = first_retry_interval
            self.max_retry_interval = max_retry_interval
            self.backoff_coefficient = backoff_coefficient
            self.retry_timeout = retry_timeout

    monkeypatch.setattr(wf, "RetryPolicy", MockRetryPolicy)

    # Return the mock runtime for tests that need it
    yield mock_runtime


class MockDaprClient:
    """Mock DaprClient that supports context manager protocol"""

    def __init__(self, http_timeout_seconds=10):
        self.get_state = MagicMock(return_value=Mock(data=None, json=lambda: {}))
        self.save_state = MagicMock()
        self.delete_state = MagicMock()
        self.query_state = MagicMock()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass

    def __call__(self, *args, **kwargs):
        return self

    def get_metadata(self):
        """Mock get_metadata that returns empty metadata."""
        from unittest.mock import MagicMock

        response = MagicMock()
        response.registered_components = []
        response.application_id = "test-app-id"
        return response


class TestSequentialToolDispatch:
    """Regression coverage for core sequential tool scheduling."""

    @pytest.fixture(autouse=True)
    def setup_env(self, monkeypatch):
        os.environ["OPENAI_API_KEY"] = "test-api-key"
        mock_client = MockDaprClient()
        monkeypatch.setattr("dapr.clients.DaprClient", lambda: mock_client)
        monkeypatch.setattr(
            "dapr_agents.storage.daprstores.base.default_dapr_client_factory",
            lambda: mock_client,
        )
        yield
        os.environ.pop("OPENAI_API_KEY", None)

    @pytest.fixture
    def mock_llm(self):
        mock = Mock(spec=OpenAIChatClient)
        mock.generate = AsyncMock()
        mock.prompt_template = None
        mock.__class__.__name__ = "MockLLMClient"
        mock.provider = "MockOpenAIProvider"
        mock.api = "MockOpenAIAPI"
        mock.model = "gpt-4o-mock"
        return mock

    @pytest.fixture
    def mock_workflow_context(self):
        context = DaprWorkflowContext()
        context.instance_id = "sequential-dispatch-test"
        context.is_replaying = False
        context.call_activity = Mock()
        context.call_child_workflow = Mock()
        context.wait_for_external_event = Mock()
        context.set_custom_status = Mock()
        context.current_utc_datetime = Mock()
        context.current_utc_datetime.isoformat = Mock(
            return_value="2024-01-01T00:00:00.000000"
        )
        return context

    @staticmethod
    def _make_agent(mock_llm, tools):
        return DurableAgent(
            name="SequentialTestAgent",
            role="Sequential Tool Tester",
            goal="Test sequential dispatch",
            instructions=[],
            llm=mock_llm,
            tools=tools,
            pubsub=AgentPubSubConfig(
                pubsub_name="testpubsub",
                agent_topic="SequentialTestAgent",
            ),
            state=AgentStateConfig(
                store=StateStoreService(store_name="teststatestore")
            ),
            execution=AgentExecutionConfig(
                max_iterations=3,
                tool_execution_mode=ToolExecutionMode.SEQUENTIAL,
            ),
        )

    @staticmethod
    def _tool_call(name, *, call_id, args=None):
        return {
            "id": call_id,
            "function": {
                "name": name,
                "arguments": json.dumps(args or {}),
            },
        }

    def test_regular_tools_wait_for_previous_result(
        self, mock_llm, mock_workflow_context
    ):
        mock_workflow_context.current_utc_datetime.isoformat.side_effect = [
            "execution-time",
            "llm-time",
            "save-time",
            "get-time",
            "next-llm-time",
        ]
        tools = [
            AgentTool(
                name="SaveState",
                description="Save state",
                func=lambda value: value,
            ),
            AgentTool(
                name="GetState",
                description="Get state",
                func=lambda: "value",
            ),
        ]
        agent = self._make_agent(mock_llm, tools)
        tool_calls = [
            self._tool_call("SaveState", call_id="save", args={"value": "new"}),
            self._tool_call("GetState", call_id="get"),
        ]
        gen = agent.agent_workflow(mock_workflow_context, {"task": "save then read"})

        next(gen)  # call_llm
        gen.send({"tool_calls": tool_calls})

        run_tool_name = agent._activity_name(agent.run_tool)
        run_tool_calls = [
            activity_call
            for activity_call in mock_workflow_context.call_activity.call_args_list
            if activity_call[0][0] == run_tool_name
        ]
        assert [
            activity_call[1]["input"]["tool_call"]["id"]
            for activity_call in run_tool_calls
        ] == ["save"]

        gen.send(
            {
                "content": "saved",
                "role": "tool",
                "name": "SaveState",
                "tool_call_id": "save",
            }
        )
        run_tool_calls = [
            activity_call
            for activity_call in mock_workflow_context.call_activity.call_args_list
            if activity_call[0][0] == run_tool_name
        ]
        assert [
            activity_call[1]["input"]["tool_call"]["id"]
            for activity_call in run_tool_calls
        ] == ["save", "get"]
        assert [
            activity_call[1]["input"]["time"] for activity_call in run_tool_calls
        ] == ["save-time", "get-time"]

        gen.send(
            {
                "content": "value",
                "role": "tool",
                "name": "GetState",
                "tool_call_id": "get",
            }
        )
        replies = self._tool_replies(agent, mock_workflow_context)
        assert [reply["tool_call_id"] for reply in replies] == ["save", "get"]
        gen.close()

    def test_task_and_generator_workflow_tools_preserve_order(
        self, mock_llm, mock_workflow_context
    ):
        task_marker = Mock(name="task_marker")
        generator_marker = Mock(name="generator_marker")

        def task_tool(ctx, _source_agent):
            return task_marker

        def generator_tool(ctx, _source_agent):
            result = yield generator_marker
            return result

        tools = [
            WorkflowContextInjectedTool(
                name="TaskTool",
                description="Return a workflow task.",
                func=task_tool,
            ),
            WorkflowContextInjectedTool(
                name="GeneratorTool",
                description="Run a generator-bodied workflow tool.",
                func=generator_tool,
            ),
        ]
        agent = self._make_agent(mock_llm, tools)
        tool_calls = [
            self._tool_call("TaskTool", call_id="task"),
            self._tool_call("GeneratorTool", call_id="generator"),
        ]
        gen = agent.agent_workflow(
            mock_workflow_context, {"task": "run workflow tools"}
        )

        next(gen)  # call_llm
        assert gen.send({"tool_calls": tool_calls}) is task_marker
        assert gen.send("task-result") is generator_marker
        gen.send("generator-result")

        replies = self._tool_replies(agent, mock_workflow_context)
        assert [reply["tool_call_id"] for reply in replies] == ["task", "generator"]
        assert [reply["content"] for reply in replies] == [
            "task-result",
            "generator-result",
        ]
        gen.close()

    def test_agent_workflow_tools_wait_for_previous_child(
        self, mock_llm, mock_workflow_context
    ):
        first_marker = Mock(name="first_child")
        second_marker = Mock(name="second_child")
        mock_workflow_context.call_child_workflow.side_effect = [
            first_marker,
            second_marker,
        ]
        tools = [
            agent_to_tool("ResearchAgent", "Research a topic."),
            agent_to_tool("SummaryAgent", "Summarize research."),
        ]
        agent = self._make_agent(mock_llm, tools)
        tool_calls = [
            self._tool_call(
                "ResearchAgent", call_id="research", args={"task": "topic"}
            ),
            self._tool_call(
                "SummaryAgent", call_id="summary", args={"task": "results"}
            ),
        ]
        gen = agent.agent_workflow(
            mock_workflow_context, {"task": "research then summarize"}
        )

        next(gen)  # call_llm
        assert gen.send({"tool_calls": tool_calls}) is first_marker
        assert mock_workflow_context.call_child_workflow.call_count == 1

        assert gen.send("research-result") is second_marker
        assert mock_workflow_context.call_child_workflow.call_count == 2
        gen.send("summary-result")

        replies = self._tool_replies(agent, mock_workflow_context)
        assert [reply["tool_call_id"] for reply in replies] == [
            "research",
            "summary",
        ]
        gen.close()

    def test_activity_completes_before_generator_tool_starts(
        self, mock_llm, mock_workflow_context
    ):
        generator_marker = Mock(name="generator_marker")
        events = []

        def generator_tool(ctx, _source_agent):
            events.append("generator-started")
            result = yield generator_marker
            return result

        tools = [
            AgentTool(
                name="FetchData",
                description="Fetch data",
                func=lambda: "data",
            ),
            WorkflowContextInjectedTool(
                name="ProcessData",
                description="Process data in the workflow.",
                func=generator_tool,
            ),
        ]
        agent = self._make_agent(mock_llm, tools)
        tool_calls = [
            self._tool_call("FetchData", call_id="fetch"),
            self._tool_call("ProcessData", call_id="process"),
        ]
        gen = agent.agent_workflow(
            mock_workflow_context, {"task": "fetch then process"}
        )

        next(gen)  # call_llm
        gen.send({"tool_calls": tool_calls})
        assert events == []

        assert (
            gen.send(
                {
                    "content": "data",
                    "role": "tool",
                    "name": "FetchData",
                    "tool_call_id": "fetch",
                }
            )
            is generator_marker
        )
        assert events == ["generator-started"]
        gen.send("processed-data")

        replies = self._tool_replies(agent, mock_workflow_context)
        assert [reply["tool_call_id"] for reply in replies] == ["fetch", "process"]
        gen.close()

    @staticmethod
    def _tool_replies(agent, context):
        """The tool replies the latest call_llm carries as its new messages."""
        llm_call = next(
            activity_call
            for activity_call in reversed(context.call_activity.call_args_list)
            if activity_call[0][0] == agent._activity_name(agent.call_llm)
        )
        return llm_call[1]["input"]["new_messages"]


class TestDurableAgent:
    """Test cases for the DurableAgent class."""

    @pytest.fixture(autouse=True)
    def setup_env(self, monkeypatch):
        """Set up environment variables and mocks for testing."""
        os.environ["OPENAI_API_KEY"] = "test-api-key"

        # Mock DaprClient to use our context manager supporting mock
        mock_client = MockDaprClient()
        mock_client.get_state.return_value = Mock(data=None)  # Default empty state

        # Patch both the client import locations
        monkeypatch.setattr("dapr.clients.DaprClient", lambda: mock_client)
        monkeypatch.setattr(
            "dapr_agents.storage.daprstores.base.default_dapr_client_factory",
            lambda: mock_client,
        )

        yield
        if "OPENAI_API_KEY" in os.environ:
            del os.environ["OPENAI_API_KEY"]

    @pytest.fixture
    def mock_llm(self):
        """Create a mock LLM client."""
        mock = Mock(spec=OpenAIChatClient)
        mock.generate = AsyncMock()
        mock.prompt_template = None
        # Set the class name to avoid OpenAI validation
        mock.__class__.__name__ = "MockLLMClient"
        mock.provider = "MockOpenAIProvider"
        mock.api = "MockOpenAIAPI"
        mock.model = "gpt-4o-mock"
        return mock

    @pytest.fixture
    def mock_tool(self):
        """Create a mock tool."""
        tool = Mock(spec=AgentTool)
        tool.name = "test_tool"
        tool.description = "A test tool"
        tool.run = AsyncMock(return_value="test_result")
        tool._is_async = True
        return tool

    @pytest.fixture
    def mock_workflow_context(self):
        """Create a mock Dapr workflow context."""
        context = DaprWorkflowContext()
        context.instance_id = "test-instance-123"
        context.is_replaying = False
        context.call_activity = Mock()
        context.wait_for_external_event = Mock()
        context.set_custom_status = Mock()
        context.current_utc_datetime = Mock()
        context.current_utc_datetime.isoformat = Mock(
            return_value="2024-01-01T00:00:00.000000"
        )
        return context

    @pytest.fixture
    def basic_durable_agent(self, mock_llm):
        """Create a basic durable agent instance for testing."""
        return DurableAgent(
            name="TestDurableAgent",
            role="Test Durable Assistant",
            goal="Help with testing",
            instructions=["Be helpful", "Test things"],
            llm=mock_llm,
            pubsub=AgentPubSubConfig(
                pubsub_name="testpubsub",
                agent_topic="TestDurableAgent",
            ),
            state=AgentStateConfig(
                store=StateStoreService(store_name="teststatestore")
            ),
            registry=AgentRegistryConfig(
                store=StateStoreService(store_name="testregistry")
            ),
            memory=AgentMemoryConfig(
                store=ConversationDaprStateMemory(
                    store_name="teststatestore",
                    workflow_instance_id="test_session",
                )
            ),
            execution=AgentExecutionConfig(max_iterations=5),
        )

    @pytest.fixture
    def durable_agent_with_tools(self, mock_llm, mock_tool):
        """Create a durable agent with tools for testing."""
        return DurableAgent(
            name="ToolDurableAgent",
            role="Tool Durable Assistant",
            goal="Execute tools",
            instructions=["Use tools when needed"],
            llm=mock_llm,
            pubsub=AgentPubSubConfig(
                pubsub_name="testpubsub",
                agent_topic="ToolDurableAgent",
            ),
            state=AgentStateConfig(
                store=StateStoreService(store_name="teststatestore")
            ),
            registry=AgentRegistryConfig(
                store=StateStoreService(store_name="testregistry")
            ),
            memory=AgentMemoryConfig(
                store=ConversationDaprStateMemory(
                    store_name="teststatestore",
                    workflow_instance_id="test_session",
                )
            ),
            tools=[mock_tool],
            execution=AgentExecutionConfig(max_iterations=5),
        )

    def test_durable_agent_initialization(self, mock_llm):
        """Test durable agent initialization with basic parameters."""
        agent = DurableAgent(
            name="TestDurableAgent",
            role="Test Durable Assistant",
            goal="Help with testing",
            instructions=["Be helpful"],
            llm=mock_llm,
            pubsub=AgentPubSubConfig(
                pubsub_name="testpubsub",
                agent_topic="TestDurableAgent",
            ),
            state=AgentStateConfig(
                store=StateStoreService(store_name="teststatestore")
            ),
            registry=AgentRegistryConfig(
                store=StateStoreService(store_name="testregistry")
            ),
        )

        assert agent.name == "TestDurableAgent"
        assert agent.prompting_helper.role == "Test Durable Assistant"
        assert agent.prompting_helper.goal == "Help with testing"
        assert agent.prompting_helper.instructions == ["Be helpful"]
        assert agent.execution.max_iterations == AGENT_DEFAULT_MAX_ITERATIONS
        assert agent.tool_history == []
        assert agent.pubsub.pubsub_name == "testpubsub"
        assert agent.pubsub.agent_topic == "TestDurableAgent"

    def test_durable_agent_initialization_with_custom_topic(self, mock_llm):
        """Test durable agent initialization with custom topic name."""
        agent = DurableAgent(
            name="TestDurableAgent",
            role="Test Durable Assistant",
            goal="Help with testing",
            llm=mock_llm,
            pubsub=AgentPubSubConfig(
                pubsub_name="testpubsub",
                agent_topic="custom-topic",
            ),
            state=AgentStateConfig(
                store=StateStoreService(store_name="teststatestore")
            ),
            registry=AgentRegistryConfig(
                store=StateStoreService(store_name="testregistry")
            ),
        )

        assert agent.pubsub.agent_topic == "custom-topic"

    def test_durable_agent_initialization_name_from_role(self, mock_llm):
        """Test durable agent initialization with name derived from role."""
        agent = DurableAgent(
            name="Test Durable Assistant",
            role="Test Durable Assistant",
            goal="Help with testing",
            llm=mock_llm,
            pubsub=AgentPubSubConfig(
                pubsub_name="testpubsub",
                agent_topic="Test Durable Assistant",
            ),
            state=AgentStateConfig(
                store=StateStoreService(store_name="teststatestore")
            ),
            registry=AgentRegistryConfig(
                store=StateStoreService(store_name="testregistry")
            ),
        )

        assert agent.name == "Test Durable Assistant"
        assert agent.pubsub.agent_topic == "Test Durable Assistant"

    def test_durable_agent_metadata(self, basic_durable_agent):
        """Test durable agent metadata creation."""
        metadata = basic_durable_agent.agent_metadata

        assert metadata is not None
        assert metadata.name == "TestDurableAgent"
        assert metadata.agent.role == "Test Durable Assistant"
        assert metadata.agent.goal == "Help with testing"
        assert metadata.pubsub.agent_topic == "TestDurableAgent"
        assert metadata.pubsub.resource_name == "testpubsub"
        assert metadata.agent.orchestrator is False

    @pytest.mark.asyncio
    async def test_broadcast_to_team_activity(self, basic_durable_agent):
        """Test broadcasting message to agents activity."""
        message = {
            "type": "broadcast",
            "content": "Test broadcast message",
            "sender": "TestDurableAgent",
        }

        # Mock the activity context
        mock_ctx = Mock()

        # The basic_durable_agent fixture doesn't have a broadcast_topic configured,
        # so this should execute without error but skip the actual broadcast
        basic_durable_agent.broadcast_to_team(mock_ctx, {"message": message})
        # Test passes if no exception is raised

    def test_run_tool(self, basic_durable_agent, mock_tool):
        """Test that run_tool executes a tool and returns the result without persisting state."""
        from datetime import datetime

        instance_id = "test-instance-123"
        tool_call = {
            "id": "call_123",
            "function": {"name": "test_tool", "arguments": '{"arg1": "value1"}'},
        }

        # Set up state: single entry in _state_model
        entry = AgentWorkflowEntry(
            source="test_source",
            triggering_workflow_instance_id=None,
            messages=[],
            tool_history=[],
        )
        basic_durable_agent._infra._state_model = entry

        # Mock the tool executor
        with (
            patch.object(
                type(basic_durable_agent.tool_executor),
                "run_tool",
                new_callable=AsyncMock,
            ) as mock_run_tool,
            patch.object(
                basic_durable_agent._infra,
                "get_state",
                side_effect=lambda wid: basic_durable_agent._infra._state_model,
            ),
        ):
            mock_run_tool.return_value = "tool_result"

            test_time = datetime.fromisoformat(
                "2024-01-01T00:00:00Z".replace("Z", "+00:00")
            )

            # Mock the activity context
            mock_ctx = Mock()

            result = basic_durable_agent.run_tool(
                mock_ctx,
                {
                    "tool_call": tool_call,
                    "instance_id": instance_id,
                    "time": test_time.isoformat(),
                    "order": 1,
                },
            )

            # Verify tool was executed and result was returned
            assert result["tool_call_id"] == "call_123"
            assert result["name"] == "test_tool"
            assert result["content"] == "tool_result"

            # Verify that instance state was NOT modified by run_tool
            entry = basic_durable_agent._state_model
            assert len(entry.messages) == 0  # No tool message added by run_tool
            assert len(entry.tool_history) == 0  # No tool history added by run_tool

    def test_run_tool_rejects_workflow_context_tool(self, basic_durable_agent):
        """AgentWorkflowTool instances can't run as activities - error clearly.

        Regression guard: historically, when an AgentWorkflowTool ended up in
        the run_tool activity (e.g. due to dispatch-loop state drift), it
        would fail with the opaque 'Missing workflow context. Pass it as
        ctx=<DaprWorkflowContext>.' error, which reads like a framework bug
        rather than a structural misuse. The run_tool guard raises an
        AgentError naming the tool and the reason, pointing the user at
        the dispatch loop.
        """
        from dapr_agents.tool.workflow.agent_tool import agent_to_tool

        workflow_tool = agent_to_tool("mongodb_agent", "MongoDB sub-agent.")
        basic_durable_agent.tool_executor.register_tool(workflow_tool)

        tool_call = {
            "id": "call_123",
            "function": {"name": "mongodb_agent", "arguments": "{}"},
        }
        mock_ctx = Mock()

        with pytest.raises(AgentError) as exc_info:
            basic_durable_agent.run_tool(
                mock_ctx,
                {
                    "tool_call": tool_call,
                    "instance_id": "test-instance-123",
                    "time": "2024-01-01T00:00:00+00:00",
                    "order": 0,
                },
            )
        msg = str(exc_info.value)
        assert "mongodb_agent" in msg.lower()
        assert "DaprWorkflowContext" in msg or "workflow context" in msg.lower()

    @staticmethod
    def _run_tool_raising(agent: DurableAgent, error: BaseException) -> Dict[str, Any]:
        """Run the ``run_tool`` activity for a tool that raises ``error``."""

        def failing_tool() -> str:
            """Always fails."""
            raise error

        agent.tool_executor.register_tool(failing_tool)
        return agent.run_tool(
            Mock(),
            {
                "tool_call": {
                    "id": "call_123",
                    "function": {"name": "FailingTool", "arguments": "{}"},
                },
            },
        )

    @pytest.mark.parametrize(
        "error, description",
        [
            (SystemExit(2), "SystemExit: 2"),
            (asyncio.CancelledError("stopped"), "CancelledError: stopped"),
            (BaseException("panic"), "BaseException: panic"),
        ],
    )
    def test_run_tool_reports_errors_that_are_not_exceptions(
        self, basic_durable_agent, error, description
    ):
        """An escaping SystemExit would stop the worker; others would hang the run."""
        result = self._run_tool_raising(basic_durable_agent, error)

        assert result["tool_call_id"] == "call_123"
        assert result["content"] == (
            f"Error executing tool 'FailingTool': {description}"
        )

    def test_run_tool_lets_keyboard_interrupt_through(self, basic_durable_agent):
        """An interrupt is meant for the process, not for the model."""
        with pytest.raises(KeyboardInterrupt):
            self._run_tool_raising(basic_durable_agent, KeyboardInterrupt())

    def test_run_tool_unwraps_kwargs_for_mcp_tools(
        self, basic_durable_agent, mock_tool
    ):
        """When tool_call arguments are wrapped as {'kwargs': {...}}, run_tool unwraps so executor gets flat kwargs."""
        instance_id = "test-instance-123"
        # Simulate LLM returning MCP-style wrapped arguments
        tool_call = {
            "id": "call_456",
            "function": {
                "name": "test_tool",
                "arguments": '{"kwargs": {"arg1": "value1"}}',
            },
        }
        entry = AgentWorkflowEntry(
            source="test_source",
            triggering_workflow_instance_id=None,
            messages=[],
            tool_history=[],
        )
        basic_durable_agent._infra._state_model = entry
        mock_ctx = Mock()
        with (
            patch.object(
                type(basic_durable_agent.tool_executor),
                "run_tool",
                new_callable=AsyncMock,
            ) as mock_run_tool,
            patch.object(
                basic_durable_agent._infra,
                "get_state",
                side_effect=lambda wid: basic_durable_agent._state_model,
            ),
        ):
            mock_run_tool.return_value = "ok"
            basic_durable_agent.run_tool(
                mock_ctx,
                {
                    "tool_call": tool_call,
                    "instance_id": instance_id,
                    "time": "2024-01-01T00:00:00Z",
                    "order": 1,
                },
            )
            mock_run_tool.assert_called_once()
            call_kwargs = mock_run_tool.call_args[1]
            assert call_kwargs == {"arg1": "value1"}, (
                "run_tool should unwrap {'kwargs': {...}} so executor receives flat kwargs"
            )

    def test_register_agentic_system(self, basic_durable_agent):
        """Test registering agentic system with per-agent key + index."""
        saved = {}
        metadata = basic_durable_agent.agent_metadata

        def fake_save(*, key, value, **kwargs):
            saved[key] = value

        def fake_load_with_etag(*, key, default=None, **kwargs):
            return (saved.get(key, default), "etag-1")

        def fake_load(*, key, default=None, **kwargs):
            return saved.get(key, default)

        with (
            patch.object(
                basic_durable_agent.registry_state, "save", side_effect=fake_save
            ),
            patch.object(
                basic_durable_agent.registry_state,
                "load_with_etag",
                side_effect=fake_load_with_etag,
            ),
            patch.object(
                basic_durable_agent.registry_state, "load", side_effect=fake_load
            ),
        ):
            basic_durable_agent.register_agentic_system(metadata=metadata)

        # Verify per-agent key was saved
        agent_key = f"agents:default:{basic_durable_agent.name}"
        assert agent_key in saved
        assert saved[agent_key] is not None

        # Verify index was updated
        index_key = "agents:default:_index"
        assert index_key in saved
        assert basic_durable_agent.name in saved[index_key]["agents"]

    def test_register_agentic_system_idempotent(self, basic_durable_agent):
        """Test that re-registering the same agent does not duplicate in the index."""
        saved = {}
        metadata = basic_durable_agent.agent_metadata

        def fake_save(*, key, value, **kwargs):
            saved[key] = value

        def fake_load_with_etag(*, key, default=None, **kwargs):
            return (saved.get(key, default), "etag-1")

        def fake_load(*, key, default=None, **kwargs):
            return saved.get(key, default)

        with (
            patch.object(
                basic_durable_agent.registry_state, "save", side_effect=fake_save
            ),
            patch.object(
                basic_durable_agent.registry_state,
                "load_with_etag",
                side_effect=fake_load_with_etag,
            ),
            patch.object(
                basic_durable_agent.registry_state, "load", side_effect=fake_load
            ),
        ):
            basic_durable_agent.register_agentic_system(metadata=metadata)
            basic_durable_agent.register_agentic_system(metadata=metadata)

        index_key = "agents:default:_index"
        agents_list = saved[index_key]["agents"]
        assert agents_list.count(basic_durable_agent.name) == 1

    def test_deregister_agentic_system(self, basic_durable_agent):
        """Test deregistering removes per-agent key and updates index."""
        saved = {
            f"agents:default:{basic_durable_agent.name}": {
                "name": basic_durable_agent.name
            },
            "agents:default:_index": {
                "agents": [basic_durable_agent.name, "other-agent"]
            },
        }
        deleted_keys = []

        def fake_save(*, key, value, **kwargs):
            saved[key] = value

        def fake_load_with_etag(*, key, default=None, **kwargs):
            return (saved.get(key, default), "etag-1")

        def fake_delete(*, key, **kwargs):
            deleted_keys.append(key)
            saved.pop(key, None)

        with (
            patch.object(
                basic_durable_agent.registry_state, "save", side_effect=fake_save
            ),
            patch.object(
                basic_durable_agent.registry_state,
                "load_with_etag",
                side_effect=fake_load_with_etag,
            ),
            patch.object(
                basic_durable_agent.registry_state, "delete", side_effect=fake_delete
            ),
        ):
            basic_durable_agent.deregister_agentic_system()

        # Per-agent key was deleted
        agent_key = f"agents:default:{basic_durable_agent.name}"
        assert agent_key in deleted_keys

        # Index no longer contains this agent but retains the other
        index_key = "agents:default:_index"
        assert basic_durable_agent.name not in saved[index_key]["agents"]
        assert "other-agent" in saved[index_key]["agents"]

    def test_get_agents_metadata_stale_index(self, basic_durable_agent):
        """Test that get_agents_metadata skips stale index entries (missing per-agent keys)."""
        stored = {
            "agents:default:_index": {"agents": ["agent-a", "agent-b", "agent-stale"]},
        }

        def fake_load(*, key, default=None, **kwargs):
            return stored.get(key, default)

        def fake_load_many(*, keys, **kwargs):
            # Only agent-a and agent-b exist; agent-stale is missing
            # Metadata structure must have "agent" key with nested metadata
            return {
                "agents:default:agent-a": {
                    "name": "agent-a",
                    "agent": {"name": "agent-a", "orchestrator": False},
                },
                "agents:default:agent-b": {
                    "name": "agent-b",
                    "agent": {"name": "agent-b", "orchestrator": False},
                },
            }

        with (
            patch.object(
                basic_durable_agent.registry_state, "load", side_effect=fake_load
            ),
            patch.object(
                basic_durable_agent.registry_state,
                "load_many",
                side_effect=fake_load_many,
            ),
        ):
            result = basic_durable_agent.get_agents_metadata(exclude_self=False)

        assert "agent-a" in result
        assert "agent-b" in result
        assert "agent-stale" not in result

    def test_get_agents_metadata_excludes_self_and_orchestrator(
        self, basic_durable_agent
    ):
        """Test that get_agents_metadata applies exclude_self and exclude_orchestrator filters."""
        stored = {
            "agents:default:_index": {
                "agents": [basic_durable_agent.name, "agent-b", "orch-agent"]
            },
        }

        def fake_load(*, key, default=None, **kwargs):
            return stored.get(key, default)

        def fake_load_many(*, keys, **kwargs):
            return {
                f"agents:default:{basic_durable_agent.name}": {
                    "name": basic_durable_agent.name,
                    "agent": {"orchestrator": False},
                },
                "agents:default:agent-b": {
                    "name": "agent-b",
                    "agent": {"orchestrator": False},
                },
                "agents:default:orch-agent": {
                    "name": "orch-agent",
                    "agent": {"orchestrator": True},
                },
            }

        with (
            patch.object(
                basic_durable_agent.registry_state, "load", side_effect=fake_load
            ),
            patch.object(
                basic_durable_agent.registry_state,
                "load_many",
                side_effect=fake_load_many,
            ),
        ):
            result = basic_durable_agent.get_agents_metadata(
                exclude_self=True, exclude_orchestrator=True
            )

        assert basic_durable_agent.name not in result
        assert "agent-b" in result
        assert "orch-agent" not in result

    def test_durable_agent_properties(self, basic_durable_agent):
        """Test durable agent properties."""
        assert basic_durable_agent.tool_executor is not None
        assert basic_durable_agent.text_formatter is not None
        assert basic_durable_agent.state is not None

    def test_durable_agent_state_initialization(self, basic_durable_agent):
        """Test that the agent state is properly initialized."""
        assert basic_durable_agent.state is not None
        # State is the current workflow entry dict (messages, tool_history, etc.)
        assert (
            "messages" in basic_durable_agent.state
            or basic_durable_agent.state is not None
        )

    def test_durable_agent_retry_policy_initialization(self, mock_llm):
        """Test that DurableAgent correctly initializes with retry policy parameters."""
        agent = DurableAgent(
            name="RetryTestAgent",
            role="Retry Test Assistant",
            llm=mock_llm,
            pubsub=AgentPubSubConfig(
                pubsub_name="testpubsub",
                agent_topic="RetryTestAgent",
            ),
            retry_policy=WorkflowRetryPolicy(
                max_attempts=5,
                initial_backoff_seconds=10,
                max_backoff_seconds=60,
                backoff_multiplier=2.0,
                retry_timeout=300,
            ),
        )

        assert agent._retry_policy is not None
        assert agent._retry_policy.max_number_of_attempts == 5
        assert agent._retry_policy.first_retry_interval.total_seconds() == 10
        assert agent._retry_policy.max_retry_interval.total_seconds() == 60
        assert agent._retry_policy.backoff_coefficient == 2.0
        assert agent._retry_policy.retry_timeout.total_seconds() == 300

    def test_durable_agent_retry_policy_defaults(self, mock_llm):
        """Test that DurableAgent uses correct default retry values."""
        agent = DurableAgent(
            name="RetryDefaultAgent",
            role="Retry Default Assistant",
            llm=mock_llm,
            pubsub=AgentPubSubConfig(
                pubsub_name="testpubsub",
                agent_topic="RetryDefaultAgent",
            ),
        )

        assert agent._retry_policy is not None
        assert agent._retry_policy.max_number_of_attempts == 3
        assert agent._retry_policy.first_retry_interval.total_seconds() == 5
        assert agent._retry_policy.max_retry_interval.total_seconds() == 30
        assert agent._retry_policy.backoff_coefficient == 1.5
        assert agent._retry_policy.retry_timeout is None

    def test_durable_agent_retry_policy_env_override(self, mock_llm, monkeypatch):
        """Test that DAPR_API_MAX_RETRIES environment variable overrides max_attempts."""
        monkeypatch.setenv("DAPR_API_MAX_RETRIES", "10")

        agent = DurableAgent(
            name="RetryEnvAgent",
            role="Retry Env Assistant",
            llm=mock_llm,
            pubsub=AgentPubSubConfig(
                pubsub_name="testpubsub",
                agent_topic="RetryEnvAgent",
            ),
            retry_policy=WorkflowRetryPolicy(max_attempts=3),
        )

        # Should use env var value over max_attempts
        assert agent._retry_policy.max_number_of_attempts == 10

    def test_durable_agent_retry_policy_invalid_env(self, mock_llm, monkeypatch):
        """Test that invalid DAPR_API_MAX_RETRIES falls back to max_attempts."""
        monkeypatch.setenv("DAPR_API_MAX_RETRIES", "invalid")

        agent = DurableAgent(
            name="RetryInvalidEnvAgent",
            role="Retry Invalid Env Assistant",
            llm=mock_llm,
            pubsub=AgentPubSubConfig(
                pubsub_name="testpubsub",
                agent_topic="RetryInvalidEnvAgent",
            ),
            retry_policy=WorkflowRetryPolicy(max_attempts=3),
        )

        # Should fall back to max_attempts since env var is invalid
        assert agent._retry_policy.max_number_of_attempts == 3

    def test_durable_agent_retry_policy_min_attempts_validation(self, mock_llm):
        """Test that max_attempts cannot be less than 1."""
        with pytest.raises(
            ValueError, match="max_attempts or DAPR_API_MAX_RETRIES must be at least 1."
        ):
            DurableAgent(
                name="RetryZeroAgent",
                role="Retry Zero Assistant",
                llm=mock_llm,
                pubsub=AgentPubSubConfig(
                    pubsub_name="testpubsub",
                    agent_topic="RetryZeroAgent",
                ),
                retry_policy=WorkflowRetryPolicy(max_attempts=0),
            )

    def test_agent_workflow_applies_retry_policy(
        self, basic_durable_agent, mock_workflow_context
    ):
        """Test that agent_workflow applies retry policy to activity calls."""
        message = {
            "task": "Test task with retries",
            "workflow_instance_id": "parent-instance-123",
        }

        call_activity_calls = []

        def track_call_activity(activity, **kwargs):
            call_activity_calls.append(
                {
                    "activity": activity,
                    "input": kwargs.get("input"),
                    "retry_policy": kwargs.get("retry_policy"),
                }
            )

            activity_name = _activity_method_name(activity)

            if activity_name == "call_llm":
                return {
                    "content": "Test response",
                    "tool_calls": [
                        {
                            "id": "call_test_123",
                            "type": "function",
                            "function": {
                                "name": "test_tool",
                                "arguments": '{"arg": "value"}',
                            },
                        }
                    ],
                    "role": "assistant",
                }
            elif activity_name == "run_tool":
                return {
                    "tool_call_id": "call_test_123",
                    "content": "tool result",
                    "role": "tool",
                    "name": "test_tool",
                }
            elif activity_name in [
                "finalize_workflow",
            ]:
                return None

        mock_workflow_context.instance_id = "test-instance-123"
        mock_workflow_context.call_activity = Mock(side_effect=track_call_activity)

        # Run the workflow generator
        workflow_gen = basic_durable_agent.agent_workflow(
            mock_workflow_context, message
        )

        # Step through the generator, sending results back
        result = None
        try:
            while True:
                result = workflow_gen.send(result)
        except StopIteration as e:
            result = e.value

        # Verify that retry_policy was passed to critical activities
        assert len(call_activity_calls) >= 5, (
            f"Expected at least 3 activity calls, got {len(call_activity_calls)}"
        )

        # All activities should have retry_policy parameter
        for call in call_activity_calls:
            assert "retry_policy" in call, f"Missing retry_policy in call: {call}"
            assert call["retry_policy"] == basic_durable_agent._retry_policy, (
                f"Expected retry_policy {basic_durable_agent._retry_policy}, got {call['retry_policy']}"
            )

        # Verify the key activities were called
        # Activities are registered under agent-scoped names
        # (dapr.agents.<AgentName>.<method>); match on the trailing method
        # segment so the assertion doesn't break if the scoping format
        # changes later.
        activity_names = []
        for call in call_activity_calls:
            raw = getattr(call["activity"], "__name__", str(call["activity"]))
            activity_names.append(raw.rsplit(".", 1)[-1] if "." in raw else raw)
        assert "call_llm" in activity_names, f"Missing call_llm in {activity_names}"
        assert "run_tool" in activity_names, f"Missing run_tool in {activity_names}"
        assert "finalize_workflow" in activity_names, (
            f"Missing finalize_workflow in {activity_names}"
        )

    def test_agent_workflow_max_iterations_sets_custom_status(
        self, basic_durable_agent, mock_workflow_context, mock_tool
    ):
        """Test that set_custom_status('max_iterations_reached') is called when max iterations is reached."""
        message = {"task": "Test task"}

        # Set up agent with max_iterations=2 and register a tool
        basic_durable_agent.execution.max_iterations = 2
        basic_durable_agent.tool_executor.register_tool(mock_tool)

        # Track call count to ensure we always return tool calls for call_llm
        call_llm_count = 0

        # Mock call_activity to return responses with tool_calls to force iterations
        def mock_call_activity(activity, **kwargs):
            nonlocal call_llm_count
            activity_name = _activity_method_name(activity)

            if activity_name == "call_llm":
                call_llm_count += 1
                # Always return tool calls to force continuation (never return final response)
                return {
                    "content": "I'll use a tool",
                    "tool_calls": [
                        {
                            "id": f"call_{call_llm_count}",
                            "type": "function",
                            "function": {
                                "name": "test_tool",
                                "arguments": "{}",
                            },
                        }
                    ],
                    "role": "assistant",
                }
            elif activity_name == "run_tool":
                return {
                    "tool_call_id": f"call_{call_llm_count}",
                    "content": "tool result",
                    "role": "tool",
                    "name": "test_tool",
                }
            elif activity_name == "load_tools":
                return []  # Empty list of registered tools
            elif activity_name in [
                "finalize_workflow",
                "broadcast_to_team",
                "return_response",
                "summarize",
            ]:
                return None
            return None

        mock_workflow_context.call_activity = Mock(side_effect=mock_call_activity)

        workflow_gen = basic_durable_agent.agent_workflow(
            mock_workflow_context, message
        )
        # Consume the generator until it completes
        result = None
        try:
            while True:
                result = workflow_gen.send(result)
        except StopIteration:
            pass

        # Verify set_custom_status was called with "max_iterations_reached"
        mock_workflow_context.set_custom_status.assert_called_once_with(
            "max_iterations_reached"
        )

    def test_agent_workflow_exception_raises_agent_error(
        self, basic_durable_agent, mock_workflow_context
    ):
        """Test that an exception in the workflow results in AgentError being raised."""
        message = {"task": "Test task"}

        # Mock call_activity to raise an exception
        test_exception = RuntimeError("Test workflow failure")

        def mock_call_activity(activity, **kwargs):
            activity_name = _activity_method_name(activity)

            if activity_name == "load_tools":
                return []  # Empty list of registered tools
            elif activity_name == "call_llm":
                # Raise exception on LLM call
                raise test_exception
            elif activity_name in [
                "broadcast_to_team",
                "return_response",
                "summarize",
                "finalize_workflow",
            ]:
                return None
            return None

        mock_workflow_context.call_activity = Mock(side_effect=mock_call_activity)

        workflow_gen = basic_durable_agent.agent_workflow(
            mock_workflow_context, message
        )
        # Consume the generator until it raises AgentError
        # The exception is caught internally, workflow continues to finalize,
        # then AgentError is raised at the end
        with pytest.raises(AgentError) as exc_info:
            try:
                while True:
                    next(workflow_gen)
            except StopIteration:
                # Should not reach here - AgentError should be raised first
                pass

        # Verify the exception message contains the original error and agent name
        assert "workflow failed" in str(exc_info.value).lower()
        assert "TestDurableAgent" in str(exc_info.value)
        # Verify it's chained to the original exception
        assert exc_info.value.__cause__ == test_exception

    @pytest.mark.parametrize(
        "memory_kwargs, expect_summarize",
        [
            ({}, True),
            ({"summarize_on_completion": True}, True),
            ({"summarize_on_completion": False}, False),
        ],
        ids=["default", "explicit-true", "opt-out"],
    )
    def test_agent_workflow_summarize_gated_by_memory_config(
        self, mock_llm, mock_workflow_context, memory_kwargs, expect_summarize
    ):
        """The end-of-run summarize activity runs unless the memory config opts out."""
        memory = AgentMemoryConfig(
            store=ConversationDaprStateMemory(
                store_name="teststatestore",
                workflow_instance_id="test_session",
            ),
            **memory_kwargs,
        )
        agent = DurableAgent(
            name="TestDurableAgent",
            role="Test Durable Assistant",
            llm=mock_llm,
            state=AgentStateConfig(
                store=StateStoreService(store_name="teststatestore")
            ),
            memory=memory,
        )
        # Opting out of the summary must not disable memory itself.
        assert agent.memory is not None

        activity_names = []

        def mock_call_activity(activity, **kwargs):
            activity_name = _activity_method_name(activity)
            activity_names.append(activity_name)
            if activity_name == "call_llm":
                return {"role": "assistant", "content": "done"}
            if activity_name == "load_tools":
                return []
            return None

        mock_workflow_context.call_activity = Mock(side_effect=mock_call_activity)

        workflow_gen = agent.agent_workflow(
            mock_workflow_context, {"task": "Test task"}
        )
        result = None
        try:
            while True:
                result = workflow_gen.send(result)
        except StopIteration:
            pass

        assert "finalize_workflow" in activity_names
        assert ("summarize" in activity_names) is expect_summarize, activity_names

    def test_first_activity_is_call_llm_with_the_task(
        self, basic_durable_agent, mock_workflow_context
    ):
        """The first call_llm carries the task as its only new message."""
        message = {"task": "Test task", "workflow_instance_id": "parent-instance-123"}
        mock_workflow_context.instance_id = "test-instance-123"

        workflow_gen = basic_durable_agent.agent_workflow(
            mock_workflow_context, message
        )
        next(workflow_gen)  # load_tools (the agent has a registry)
        workflow_gen.send([])

        activity, kwargs = mock_workflow_context.call_activity.call_args
        assert _activity_method_name(activity[0]) == "call_llm"
        assert kwargs["input"]["new_messages"] == [
            {"role": "user", "content": "Test task"}
        ]
        assert kwargs["input"]["history_len"] == 0
        assert kwargs["input"]["last_id"] is None

    def test_finalize_workflow_forgets_cached_conversations(self, basic_durable_agent):
        """finalize_workflow drops only the finished instance's cached conversation."""
        agent = basic_durable_agent
        agent._remember("wf-1", [{"role": "assistant", "content": "a", "id": "x"}])
        agent._remember("wf-2", [{"role": "assistant", "content": "b", "id": "z"}])

        agent.finalize_workflow(
            Mock(), {"instance_id": "wf-1", "final_message": {}, "stream_context": None}
        )

        assert "wf-1" not in agent._conversations
        assert "wf-2" in agent._conversations

    def test_recent_broadcasts(self, basic_durable_agent):
        """The last three team broadcasts are offered to the LLM as context."""
        basic_durable_agent.memory = Mock()
        basic_durable_agent.memory.get_messages.return_value = [
            {"role": "user", "content": f"b{i}", "createdAt": "t"} for i in range(5)
        ]

        assert basic_durable_agent._recent_broadcasts() == [
            {"role": "user", "content": "b2"},
            {"role": "user", "content": "b3"},
            {"role": "user", "content": "b4"},
        ]
        basic_durable_agent.memory.get_messages.assert_called_once_with("broadcast")


class TestCallLlmRequestShape:
    """call_llm must omit tools/tool_choice when starting a fresh structured-output
    turn (response_format set, last assistant has no tool_calls), and keep them
    otherwise. This eliminates the "model emits tool calls instead of JSON"
    failure mode without breaking mid-tool-loop message validity.
    """

    @pytest.fixture(autouse=True)
    def setup_env(self, monkeypatch):
        os.environ["OPENAI_API_KEY"] = "test-api-key"
        mock_client = MockDaprClient()
        mock_client.get_state.return_value = Mock(data=None)
        monkeypatch.setattr("dapr.clients.DaprClient", lambda: mock_client)
        monkeypatch.setattr(
            "dapr_agents.storage.daprstores.base.default_dapr_client_factory",
            lambda: mock_client,
        )
        yield
        if "OPENAI_API_KEY" in os.environ:
            del os.environ["OPENAI_API_KEY"]

    @pytest.fixture
    def mock_llm(self):
        from dapr_agents.types.message import (
            LLMChatResponse,
            LLMChatCandidate,
            AssistantMessage,
        )

        mock = Mock(spec=OpenAIChatClient)
        mock.prompt_template = None
        mock.__class__.__name__ = "MockLLMClient"
        mock.provider = "openai"
        mock.api = "MockOpenAIAPI"
        mock.model = "gpt-4o-mock"

        def _generate(**kwargs):
            return LLMChatResponse(
                results=[
                    LLMChatCandidate(
                        message=AssistantMessage(content="ok"),
                        finish_reason="stop",
                    )
                ]
            )

        mock.generate = Mock(side_effect=_generate)
        return mock

    @pytest.fixture
    def agent_with_tool(self, mock_llm):
        tool = self._make_tool()
        return DurableAgent(
            name="ShapeAgent",
            role="Test",
            goal="Test",
            instructions=["x"],
            llm=mock_llm,
            pubsub=AgentPubSubConfig(
                pubsub_name="testpubsub", agent_topic="ShapeAgent"
            ),
            state=AgentStateConfig(
                store=StateStoreService(store_name="teststatestore")
            ),
            registry=AgentRegistryConfig(
                store=StateStoreService(store_name="testregistry")
            ),
            memory=AgentMemoryConfig(
                store=ConversationDaprStateMemory(
                    store_name="teststatestore",
                    workflow_instance_id="test_session",
                )
            ),
            tools=[tool],
            execution=AgentExecutionConfig(max_iterations=5),
        )

    def _make_tool(self, name="test_tool"):
        tool = Mock(spec=AgentTool)
        tool.name = name
        tool.description = "A test tool"
        tool.run = AsyncMock(return_value="result")
        tool._is_async = True
        return tool

    def _make_agent(self, mock_llm, *, execution, tools=None):
        return DurableAgent(
            name="LateToolChoiceAgent",
            role="Test",
            goal="Test",
            instructions=["x"],
            llm=mock_llm,
            tools=tools,
            execution=execution,
        )

    def _stub_call_llm_helpers(self, agent, messages):
        """Patch internal helpers so call_llm runs with controlled messages."""
        agent._conversation = Mock(return_value=[])
        agent.prompting_helper = Mock()
        agent.prompting_helper.build_initial_messages = Mock(return_value=messages)
        agent.text_formatter = Mock()

    def _ctx(self):
        ctx = Mock(spec=DaprWorkflowContext)
        ctx.instance_id = "wf-shape-1"
        return ctx

    def _call_llm(self, agent):
        messages = [{"role": "user", "content": "hi"}]
        self._stub_call_llm_helpers(agent, messages)
        agent.call_llm(
            self._ctx(),
            payload={"instance_id": "wf-shape-1", "source": "direct", "history_len": 0},
        )
        return agent.llm.generate.call_args.kwargs

    @pytest.mark.parametrize(
        ("tool_choice", "expected"),
        [
            ("none", "none"),
            ("required", "required"),
            ("provider-specific", "provider-specific"),
            ("default", None),
            (None, None),
        ],
    )
    def test_direct_registration_preserves_tool_choice(
        self, mock_llm, tool_choice, expected
    ):
        execution = (
            AgentExecutionConfig()
            if tool_choice == "default"
            else AgentExecutionConfig(tool_choice=tool_choice)
        )
        agent = self._make_agent(
            mock_llm,
            execution=execution,
        )
        agent.tool_executor.register_tool(self._make_tool())

        kwargs = self._call_llm(agent)

        assert kwargs["tools"]
        if expected is None:
            assert "tool_choice" not in kwargs
        else:
            assert kwargs["tool_choice"] == expected

    @pytest.mark.parametrize(
        ("tool_choice", "expected"),
        [
            ("none", "none"),
            ("required", "required"),
            ("default", None),
            (None, None),
        ],
    )
    def test_builtin_registration_preserves_tool_choice(
        self, mock_llm, tool_choice, expected
    ):
        configured_choice = "auto" if tool_choice == "default" else tool_choice
        execution = AgentExecutionConfig(
            tool_choice=configured_choice,
            streaming=True,
            builtin_tools=[BuiltinTool.ASK_USER],
        )
        agent = self._make_agent(mock_llm, execution=execution)

        kwargs = self._call_llm(agent)

        assert kwargs["tools"]
        if expected is None:
            assert "tool_choice" not in kwargs
        else:
            assert kwargs["tool_choice"] == expected

    def test_default_agent_choice_does_not_override_prompty_default(self, mock_llm):
        from dapr_agents.prompt.prompty import Prompty

        prompty = Prompty.load(
            """---
name: Tool Choice Default
model:
  api: chat
  configuration:
    type: openai
    name: gpt-4o-mini
  parameters:
    tool_choice: required
---
user:
hello
"""
        )
        original_generate = mock_llm.generate
        effective_params = {}

        def generate_with_prompty(**kwargs):
            effective_params.update(
                {
                    **prompty.model.parameters.model_dump(),
                    **kwargs,
                }
            )
            return original_generate(**kwargs)

        mock_llm.prompty = prompty
        mock_llm.generate = Mock(side_effect=generate_with_prompty)
        agent = self._make_agent(
            mock_llm,
            execution=AgentExecutionConfig(),
        )
        agent.tool_executor.register_tool(self._make_tool())

        kwargs = self._call_llm(agent)

        assert "tool_choice" not in kwargs
        assert effective_params["tool_choice"] == "required"

    def test_no_response_format_passes_tools_normally(self, agent_with_tool):
        messages = [{"role": "user", "content": "hi"}]
        self._stub_call_llm_helpers(agent_with_tool, messages)

        agent_with_tool.call_llm(
            self._ctx(),
            payload={"instance_id": "wf-shape-1", "source": "direct", "history_len": 0},
        )

        kwargs = agent_with_tool.llm.generate.call_args.kwargs
        assert "tools" in kwargs and kwargs["tools"], (
            "tools should be passed in non-structured turn"
        )
        assert "tool_choice" in kwargs
        assert "response_format" not in kwargs

    def test_response_format_without_prior_tool_calls_omits_tools(
        self, agent_with_tool
    ):
        # Last assistant message has no tool_calls → fresh structured turn.
        messages = [
            {"role": "user", "content": "summarize"},
            {"role": "assistant", "content": "ok"},
        ]
        self._stub_call_llm_helpers(agent_with_tool, messages)

        agent_with_tool.call_llm(
            self._ctx(),
            payload={
                "instance_id": "wf-shape-1",
                "source": "direct",
                "history_len": 0,
                "response_format": "IterablePlanStep",
            },
        )

        kwargs = agent_with_tool.llm.generate.call_args.kwargs
        assert "response_format" in kwargs, (
            "structured request must include response_format"
        )
        assert "tools" not in kwargs, (
            "tools must be omitted on fresh structured-output turn so the model "
            "can't legitimately respond with a tool call instead of JSON"
        )
        assert "tool_choice" not in kwargs

    def test_response_format_with_prior_tool_calls_keeps_tools(self, agent_with_tool):
        # Last assistant message DID emit tool_calls → mid-loop. Tools must
        # remain attached so tool_call_id references stay valid.
        messages = [
            {"role": "user", "content": "search and summarize"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "call_1", "function": {"name": "x", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "result"},
        ]
        self._stub_call_llm_helpers(agent_with_tool, messages)

        agent_with_tool.call_llm(
            self._ctx(),
            payload={
                "instance_id": "wf-shape-1",
                "source": "direct",
                "history_len": 0,
                "response_format": "ProgressCheckOutput",
            },
        )

        kwargs = agent_with_tool.llm.generate.call_args.kwargs
        assert "response_format" in kwargs
        assert "tools" in kwargs and kwargs["tools"], (
            "tools must remain when the conversation is mid-tool-loop"
        )
        assert "tool_choice" in kwargs

    def test_structured_output_failure_wraps_with_diagnostic_context(
        self, agent_with_tool
    ):

        messages = [{"role": "user", "content": "plan"}]
        self._stub_call_llm_helpers(agent_with_tool, messages)
        agent_with_tool.llm.generate = Mock(
            side_effect=ValueError(
                "OpenAI API error (StructureError): No content found for JSON mode."
            )
        )

        with pytest.raises(AgentError) as exc_info:
            agent_with_tool.call_llm(
                self._ctx(),
                payload={
                    "instance_id": "wf-shape-1",
                    "source": "direct",
                    "history_len": 0,
                    "response_format": "IterablePlanStep",
                },
            )

        msg = str(exc_info.value)
        assert "structured-output call failed" in msg
        assert "schema='IterablePlanStep'" in msg
        assert "provider='openai'" in msg
        assert "model='gpt-4o-mock'" in msg
        assert "agent='ShapeAgent'" in msg
