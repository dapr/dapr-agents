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
from datetime import timedelta
import ast
import importlib.metadata
import json
import os
from types import SimpleNamespace
from typing import Any, Dict, Optional
from unittest.mock import AsyncMock, Mock, patch, MagicMock

import pytest
from dapr.ext.workflow import DaprWorkflowContext, WorkflowActivityContext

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
    AgentWorkflowMessage,
    AgentWorkflowEntry,
)
from dapr_agents.llm import OpenAIChatClient
from dapr_agents.memory import ConversationDaprStateMemory
from dapr_agents.storage.daprstores.stateservice import StateStoreService
from dapr_agents.tool.base import AgentTool
from dapr_agents.tool.workflow.agent_tool import agent_to_tool
from dapr_agents.tool.workflow.tool_context import WorkflowContextInjectedTool
from dapr_agents.types import AgentError, DaprWorkflowStatus
from tests.fake_state_store import FakeEtagStateStore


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
        context.is_patched = Mock(return_value=False)  # old path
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

    @staticmethod
    def _save_input(agent, context):
        save_call = next(
            activity_call
            for activity_call in reversed(context.call_activity.call_args_list)
            if activity_call[0][0] == agent._activity_name(agent.save_tool_results)
        )
        return save_call[1]["input"]

    def test_regular_tools_wait_for_previous_result(
        self, mock_llm, mock_workflow_context
    ):
        mock_workflow_context.current_utc_datetime.isoformat.side_effect = [
            "llm-time",
            "save-time",
            "get-time",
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

        next(gen)
        gen.send(None)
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
        save_input = self._save_input(agent, mock_workflow_context)
        assert [result["tool_call_id"] for result in save_input["tool_results"]] == [
            "save",
            "get",
        ]
        gen.close()

    def test_task_and_generator_workflow_tools_preserve_order_and_metadata(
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

        next(gen)
        gen.send(None)
        assert gen.send({"tool_calls": tool_calls}) is task_marker
        assert gen.send("task-result") is generator_marker
        gen.send("generator-result")

        save_input = self._save_input(agent, mock_workflow_context)
        assert [result["tool_call_id"] for result in save_input["tool_results"]] == [
            "task",
            "generator",
        ]
        assert save_input["tool_calls_by_id"]["task"]["is_agent_call"] is True
        assert save_input["tool_calls_by_id"]["generator"]["is_agent_call"] is False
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
        mock_workflow_context.current_utc_datetime.isoformat.side_effect = [
            "llm-time",
            "first-child-time",
            "second-child-time",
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

        next(gen)
        gen.send(None)
        assert gen.send({"tool_calls": tool_calls}) is first_marker
        assert mock_workflow_context.call_child_workflow.call_count == 1

        assert gen.send("research-result") is second_marker
        assert mock_workflow_context.call_child_workflow.call_count == 2
        gen.send("summary-result")

        save_input = self._save_input(agent, mock_workflow_context)
        assert [result["tool_call_id"] for result in save_input["tool_results"]] == [
            "research",
            "summary",
        ]
        expected_times = ["first-child-time", "second-child-time"]
        for index, call_id in enumerate(["research", "summary"]):
            metadata = save_input["tool_calls_by_id"][call_id]
            child_call = mock_workflow_context.call_child_workflow.call_args_list[index]
            assert metadata["is_agent_call"] is True
            assert metadata["child_instance_id"] == child_call.kwargs["instance_id"]
            assert metadata["dispatch_time"] == expected_times[index]
        gen.close()

    def test_activity_completes_before_generator_tool_starts(
        self, mock_llm, mock_workflow_context
    ):
        generator_marker = Mock(name="generator_marker")
        events = []
        mock_workflow_context.current_utc_datetime.isoformat.side_effect = [
            "llm-time",
            "activity-time",
            "generator-time",
        ]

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

        next(gen)
        gen.send(None)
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

        save_input = self._save_input(agent, mock_workflow_context)
        assert [result["tool_call_id"] for result in save_input["tool_results"]] == [
            "fetch",
            "process",
        ]
        assert save_input["tool_calls_by_id"]["fetch"]["is_agent_call"] is False
        assert save_input["tool_calls_by_id"]["process"]["is_agent_call"] is False
        assert save_input["tool_calls_by_id"]["fetch"]["dispatch_time"] == (
            "activity-time"
        )
        assert save_input["tool_calls_by_id"]["process"]["dispatch_time"] == (
            "generator-time"
        )
        gen.close()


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
        context.is_patched = Mock(return_value=False)  # old path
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

    def test_tool_calling_workflow_initialization(
        self, basic_durable_agent, mock_workflow_context
    ):
        """Test workflow initialization on first iteration."""
        message = {
            "task": "Test task",
            "iteration": 0,
            "workflow_instance_id": "parent-instance-123",
        }

        mock_workflow_context.instance_id = "test-instance-123"
        mock_workflow_context.call_activity.side_effect = [
            {"content": "Test response"},
            {"message": "Test response"},
            "stop",
        ]

        # Use AgentWorkflowEntry for state setup (single entry per instance)
        entry = AgentWorkflowEntry(
            source=None,
            triggering_workflow_instance_id="parent-instance-123",
            messages=[],
            tool_history=[],
        )
        basic_durable_agent._infra._state_model = entry
        with patch.object(
            basic_durable_agent._infra,
            "get_state",
            side_effect=lambda wid: basic_durable_agent._infra._state_model,
        ):
            workflow_gen = basic_durable_agent.agent_workflow(
                mock_workflow_context, message
            )
            try:
                next(workflow_gen)  # agent_workflow is a generator, not async
            except StopIteration:
                pass

        # State is the current workflow entry (single entry model)
        instance_data = basic_durable_agent._state_model
        assert instance_data.source is None
        assert instance_data.triggering_workflow_instance_id == "parent-instance-123"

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

    @pytest.mark.asyncio
    async def test_finish_workflow_activity(self, basic_durable_agent):
        """Test finishing workflow activity."""

        instance_id = "test-instance-123"
        final_output = "Final response"
        entry = AgentWorkflowEntry(
            source="test_source",
            triggering_workflow_instance_id=None,
            messages=[],
            tool_history=[],
        )
        basic_durable_agent._infra._state_model = entry

        # Mock the activity context and save_state
        mock_ctx = Mock()

        with (
            patch.object(basic_durable_agent, "save_state"),
            patch.object(
                basic_durable_agent._infra,
                "load_state",
            ),
            patch.object(
                basic_durable_agent._infra,
                "get_state",
                side_effect=lambda wid: basic_durable_agent._infra._state_model,
            ),
        ):
            basic_durable_agent.finalize_workflow(
                mock_ctx,
                {
                    "instance_id": instance_id,
                    "final_output": final_output,
                    "end_time": "2024-01-01T00:00:00Z",
                    "triggering_workflow_instance_id": None,
                },
            )
        assert basic_durable_agent._state_model.triggering_workflow_instance_id is None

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
        """AgentWorkflowTool instances can't run as activities — error clearly.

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

    def test_record_initial_entry(self, basic_durable_agent):
        """Test record_initial_entry helper method."""

        instance_id = "test-instance-123"
        source = "test_source"
        triggering_workflow_instance_id = "parent-instance-123"

        entry = AgentWorkflowEntry(
            source=None,
            triggering_workflow_instance_id=None,
            messages=[],
            tool_history=[],
        )
        basic_durable_agent._infra._state_model = entry

        # Mock the activity context (record_initial_entry uses ctx.workflow_id)
        mock_ctx = Mock()
        mock_ctx.workflow_id = instance_id

        with (
            patch.object(basic_durable_agent, "save_state"),
            patch.object(
                basic_durable_agent._infra,
                "get_state",
                side_effect=lambda wid: basic_durable_agent._infra._state_model,
            ),
        ):
            basic_durable_agent.record_initial_entry(
                mock_ctx,
                {
                    "instance_id": instance_id,
                    "source": source,
                    "triggering_workflow_instance_id": triggering_workflow_instance_id,
                    "trace_context": None,
                },
            )

        # Verify instance was updated
        assert basic_durable_agent._state_model.source == source
        assert (
            basic_durable_agent._state_model.triggering_workflow_instance_id
            == triggering_workflow_instance_id
        )

    def test_process_user_message(self, basic_durable_agent):
        """Test _process_user_message helper method."""

        instance_id = "test-instance-123"
        task = "Hello, world!"
        user_message_copy = {"role": "user", "content": "Hello, world!"}

        entry = AgentWorkflowEntry(
            source="test_source",
            triggering_workflow_instance_id=None,
            messages=[],
            tool_history=[],
        )
        basic_durable_agent._infra._state_model = entry

        # Mock memory.add_message and save_state
        with (
            patch.object(type(basic_durable_agent.memory), "add_message"),
            patch.object(basic_durable_agent, "save_state"),
            patch.object(
                basic_durable_agent._infra,
                "get_state",
                side_effect=lambda wid: basic_durable_agent._infra._state_model,
            ),
        ):
            basic_durable_agent._process_user_message(
                instance_id, task, user_message_copy
            )

        # Verify message was added to instance
        entry = basic_durable_agent._state_model
        assert len(entry.messages) == 1
        assert entry.messages[0].role == "user"
        assert entry.messages[0].content == "Hello, world!"
        assert entry.last_message.role == "user"

    def test_save_assistant_message(self, basic_durable_agent):
        """Test _save_assistant_message helper method."""

        instance_id = "test-instance-123"
        assistant_message = {"role": "assistant", "content": "Hello back!"}

        entry = AgentWorkflowEntry(
            source="test_source",
            triggering_workflow_instance_id=None,
            messages=[],
            tool_history=[],
        )
        basic_durable_agent._infra._state_model = entry

        # Mock memory.add_message and save_state
        with (
            patch.object(type(basic_durable_agent.memory), "add_message"),
            patch.object(basic_durable_agent, "save_state"),
            patch.object(
                basic_durable_agent._infra,
                "get_state",
                side_effect=lambda wid: basic_durable_agent._infra._state_model,
            ),
        ):
            basic_durable_agent._save_assistant_message(instance_id, assistant_message)

        # Verify message was added to instance
        entry = basic_durable_agent._state_model
        assert len(entry.messages) == 1
        assert entry.messages[0].role == "assistant"
        assert entry.messages[0].content == "Hello back!"
        assert entry.last_message.role == "assistant"

    def test_get_last_message_from_state(self, basic_durable_agent):
        """Test accessing last_message from instance state."""

        last_msg = AgentWorkflowMessage(role="assistant", content="Last message")
        entry = AgentWorkflowEntry(
            source="test_source",
            triggering_workflow_instance_id=None,
            messages=[],
            tool_history=[],
            last_message=last_msg,
        )
        basic_durable_agent._infra._state_model = entry

        # Access last_message directly from the current state entry
        assert basic_durable_agent._state_model.last_message is not None
        assert basic_durable_agent._state_model.last_message.role == "assistant"
        assert basic_durable_agent._state_model.last_message.content == "Last message"

    def test_create_tool_message_objects(self, basic_durable_agent):
        """Test that tool message dicts are created correctly by run_tool and persisted by save_tool_results."""
        from datetime import datetime, timezone

        instance_id = "test-instance-123"
        tool_call = {
            "id": "call_123",
            "function": {"name": "test_tool", "arguments": '{"arg1": "value1"}'},
        }

        # Create entry with an assistant message with tool_calls
        # Tool messages must follow an assistant message with tool_calls (OpenAI API requirement)
        assistant_message = AgentWorkflowMessage(
            role="assistant",
            content="I'll help you",
            tool_calls=[
                {
                    "id": "call_123",
                    "type": "function",
                    "function": {"name": "test_tool", "arguments": "{}"},
                }
            ],
        )
        entry = AgentWorkflowEntry(
            source="test_source",
            triggering_workflow_instance_id=None,
            messages=[assistant_message],
            tool_history=[],
            last_message=assistant_message,  # Set last_message to the assistant message
        )
        basic_durable_agent._infra._state_model = entry

        # Mock tool executor
        with patch.object(
            type(basic_durable_agent.tool_executor), "run_tool", new_callable=AsyncMock
        ) as mock_run:
            mock_run.return_value = "tool_result"

            mock_ctx = Mock()

            result = basic_durable_agent.run_tool(
                mock_ctx,
                {
                    "tool_call": tool_call,
                    "instance_id": instance_id,
                    "time": datetime.now(timezone.utc).isoformat(),
                    "order": 1,
                },
            )

        # Verify the tool result structure
        assert result["tool_call_id"] == "call_123"
        assert result["name"] == "test_tool"
        assert result["content"] == "tool_result"

        # Now call save_tool_results to persist the results
        with (
            patch.object(basic_durable_agent, "save_state"),
            patch.object(basic_durable_agent._infra, "load_state"),
            patch.object(
                basic_durable_agent._infra,
                "get_state",
                side_effect=lambda wid: basic_durable_agent._infra._state_model,
            ),
        ):
            basic_durable_agent.save_tool_results(
                mock_ctx,
                {
                    "tool_results": [result],
                    "instance_id": instance_id,
                },
            )

        # Verify messages were added to instance by save_tool_results
        entry = basic_durable_agent._state_model
        assert len(entry.messages) == 2  # Assistant message + tool message
        # Find the tool message (last one should be the tool message)
        tool_messages = [m for m in entry.messages if m.role == "tool"]
        assert len(tool_messages) == 1
        assert (
            tool_messages[0].tool_call_id == "call_123"
        )  # Check tool_call_id, not the message UUID id
        assert tool_messages[0].name == "test_tool"

    def test_save_tool_results_records_each_call_sharing_an_id(
        self, basic_durable_agent
    ):
        """Positional tool_call_meta records every call, even when ids collide."""
        from dapr_agents.types.tools import ToolExecutionStatus

        calls = [
            {"id": "", "function": {"name": "DropTable", "arguments": "{}"}},
            {"id": "", "function": {"name": "DropTable", "arguments": "{}"}},
        ]
        assistant_message = AgentWorkflowMessage(
            role="assistant",
            content="",
            tool_calls=[{"type": "function", **c} for c in calls],
        )
        entry = AgentWorkflowEntry(
            source="test_source",
            triggering_workflow_instance_id=None,
            messages=[assistant_message],
            tool_history=[],
            last_message=assistant_message,
        )
        basic_durable_agent._infra._state_model = entry
        results = [
            {"role": "tool", "name": "DropTable", "tool_call_id": "", "content": c}
            for c in ("denied", "skipped")
        ]
        meta = [
            {"tool_call": calls[0], "is_agent_call": False, "hook_decision": "denied"},
            {"tool_call": calls[1], "is_agent_call": False, "hook_decision": "skipped"},
        ]
        with (
            patch.object(basic_durable_agent, "save_state"),
            patch.object(
                basic_durable_agent._infra,
                "get_state",
                side_effect=lambda wid: basic_durable_agent._infra._state_model,
            ),
        ):
            basic_durable_agent.save_tool_results(
                Mock(),
                {
                    "tool_results": results,
                    "instance_id": "test-instance-123",
                    # by-id metadata can hold only one of the two calls
                    "tool_calls_by_id": {"": meta[1]},
                    "tool_call_meta": meta,
                },
            )

        statuses = [r.status for r in basic_durable_agent._state_model.tool_history]
        assert statuses == [ToolExecutionStatus.DENIED, ToolExecutionStatus.SKIPPED]

    def test_append_tool_message_to_instance(self, basic_durable_agent):
        """Test that tool messages are appended to instance via save_tool_results activity."""
        instance_id = "test-instance-123"

        # Create entry with an assistant message with tool_calls
        # Tool messages must follow an assistant message with tool_calls (OpenAI API requirement)
        assistant_message = AgentWorkflowMessage(
            role="assistant",
            content="I'll help you",
            tool_calls=[
                {
                    "id": "call_123",
                    "type": "function",
                    "function": {"name": "TestToolFunc", "arguments": "{}"},
                }
            ],
        )
        entry = AgentWorkflowEntry(
            source="test_source",
            triggering_workflow_instance_id=None,
            messages=[assistant_message],
            tool_history=[],
            last_message=assistant_message,  # Set last_message to the assistant message
        )
        basic_durable_agent._infra._state_model = entry

        # Create a simple test tool
        from dapr_agents.tool.base import AgentTool

        def test_tool_func(x):
            """Test tool for verification."""
            return "tool_result"

        test_tool = AgentTool.from_func(test_tool_func)
        basic_durable_agent.tools.append(test_tool)
        # Recreate tool executor with the new tool
        from dapr_agents.tool.executor import AgentToolExecutor

        basic_durable_agent.tool_executor = AgentToolExecutor(
            tools=list(basic_durable_agent.tools)
        )

        mock_ctx = Mock()

        # Call run_tool activity which executes the tool and returns result dict
        result = basic_durable_agent.run_tool(
            mock_ctx,
            {
                "instance_id": instance_id,
                "tool_call": {
                    "id": "call_123",
                    "type": "function",
                    "function": {
                        "name": "TestToolFunc",  # Tool name is CamelCase version of function name
                        "arguments": '{"x": "test"}',  # Pass string to match type hint default
                    },
                },
            },
        )

        # run_tool does NOT persist state, so entry should still have only the assistant message
        assert len(entry.messages) == 1
        assert entry.messages[0].role == "assistant"
        assert len(entry.tool_history) == 0

        with (
            patch.object(basic_durable_agent, "save_state"),
            patch.object(basic_durable_agent._infra, "load_state"),
            patch.object(
                basic_durable_agent._infra,
                "get_state",
                side_effect=lambda wid: basic_durable_agent._infra._state_model,
            ),
        ):
            basic_durable_agent.save_tool_results(
                mock_ctx,
                {
                    "tool_results": [result],
                    "instance_id": instance_id,
                },
            )

        # Verify entry was updated with message by save_tool_results
        assert len(entry.messages) == 2  # Assistant message + tool message
        # Find the tool message (last one should be the tool message)
        tool_messages = [m for m in entry.messages if m.role == "tool"]
        assert len(tool_messages) == 1
        assert (
            tool_messages[0].tool_call_id == "call_123"
        )  # Check tool_call_id, not the message UUID id

    def _save_results(self, agent, entry, tool_results, **extra):
        agent._infra._state_model = entry
        with (
            patch.object(agent, "save_state"),
            patch.object(agent._infra, "load_state"),
            patch.object(agent._infra, "get_state", return_value=entry),
        ):
            agent.save_tool_results(
                Mock(),
                {"tool_results": tool_results, "instance_id": "wf-1", **extra},
            )

    @staticmethod
    def _assistant_calling(call_id: str) -> AgentWorkflowMessage:
        return AgentWorkflowMessage(
            role="assistant",
            content=None,
            tool_calls=[
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": "Lookup", "arguments": "{}"},
                }
            ],
        )

    @staticmethod
    def _tool_reply(call_id: str, content: str) -> Dict[str, Any]:
        return {
            "role": "tool",
            "name": "Lookup",
            "tool_call_id": call_id,
            "content": content,
        }

    def test_save_tool_results_keeps_tool_call_id_reused_in_later_turn(
        self, basic_durable_agent
    ):
        """Providers reuse ids such as "call_0" every turn; each turn's result must be saved."""
        agent = basic_durable_agent
        entry = AgentWorkflowEntry(
            source="test",
            triggering_workflow_instance_id=None,
            messages=[self._assistant_calling("call_0")],
            tool_history=[],
        )
        self._save_results(agent, entry, [self._tool_reply("call_0", "first")])

        entry.messages.append(self._assistant_calling("call_0"))
        self._save_results(agent, entry, [self._tool_reply("call_0", "second")])

        assert [m.role for m in entry.messages] == [
            "assistant",
            "tool",
            "assistant",
            "tool",
        ]
        assert entry.messages[-1].content == "second"
        assert [r.execution_result for r in entry.tool_history] == [
            "first",
            "second",
        ]

    def test_save_tool_results_rerun_in_same_turn_saves_once(self, basic_durable_agent):
        agent = basic_durable_agent
        entry = AgentWorkflowEntry(
            source="test",
            triggering_workflow_instance_id=None,
            messages=[self._assistant_calling("call_0")],
            tool_history=[],
        )
        results = [self._tool_reply("call_0", "first")]

        self._save_results(agent, entry, results)
        self._save_results(agent, entry, results)

        assert [m.role for m in entry.messages] == ["assistant", "tool"]
        assert len(entry.tool_history) == 1

    def test_save_tool_results_rerun_with_empty_ids_saves_each_once(
        self, basic_durable_agent
    ):
        """Two results with tool_call_id "" in one turn: both saved, neither twice."""
        agent = basic_durable_agent
        entry = AgentWorkflowEntry(
            source="test",
            triggering_workflow_instance_id=None,
            messages=[self._assistant_calling("")],
            tool_history=[],
        )
        results = [self._tool_reply("", "a"), self._tool_reply("", "b")]

        self._save_results(agent, entry, results)
        self._save_results(agent, entry, results)

        assert [m.content for m in entry.messages[1:]] == ["a", "b"]
        assert [r.execution_result for r in entry.tool_history] == ["a", "b"]

    def test_save_tool_results_rerun_without_assistant_message_saves_history_once(
        self, basic_durable_agent
    ):
        """When results can't follow an assistant message, tool_history still dedupes."""
        agent = basic_durable_agent
        entry = AgentWorkflowEntry(
            source="test",
            triggering_workflow_instance_id=None,
            messages=[AgentWorkflowMessage(role="user", content="hi")],
            tool_history=[],
        )
        results = [self._tool_reply("call_0", "a")]

        self._save_results(agent, entry, results)
        self._save_results(agent, entry, results)

        assert [m.role for m in entry.messages] == ["user"]
        assert len(entry.tool_history) == 1

    def test_save_tool_results_rerun_after_failed_scan_saves_nothing_new(
        self, basic_durable_agent, caplog
    ):
        """If the message scan fails, tool_history still stops a re-run from saving twice."""
        agent = basic_durable_agent
        entry = AgentWorkflowEntry(
            source="test",
            triggering_workflow_instance_id=None,
            messages=[self._assistant_calling("call_1")],
            tool_history=[],
        )
        results = [self._tool_reply("call_1", "a")]
        self._save_results(agent, entry, results)

        with (
            caplog.at_level("WARNING", logger="dapr_agents.agents.durable"),
            patch(
                "dapr_agents.agents.durable._message_field",
                side_effect=RuntimeError("unreadable message"),
            ),
        ):
            self._save_results(agent, entry, results)

        assert [m.role for m in entry.messages] == ["assistant", "tool"]
        assert len(entry.tool_history) == 1
        warnings = [r for r in caplog.records if r.levelname == "WARNING"]
        assert any(
            "falling back to tool_history dedupe" in r.getMessage()
            and "unreadable message" in r.getMessage()
            and "wf-1" in r.getMessage()
            for r in warnings
        )

    def test_save_tool_results_history_fallback_counts_each_id_once(
        self, basic_durable_agent
    ):
        """One earlier call_0 record suppresses one call_0 result, not every one."""
        agent = basic_durable_agent
        entry = AgentWorkflowEntry(
            source="test",
            triggering_workflow_instance_id=None,
            messages=[AgentWorkflowMessage(role="user", content="hi")],
            tool_history=[],
        )
        self._save_results(agent, entry, [self._tool_reply("call_0", "earlier")])

        self._save_results(
            agent,
            entry,
            [self._tool_reply("call_0", "x"), self._tool_reply("call_0", "y")],
        )

        assert [r.execution_result for r in entry.tool_history] == ["earlier", "y"]

    @pytest.mark.parametrize("call_id", ["call_0", ""])
    def test_save_tool_results_two_turns_of_repeated_ids_saved_and_idempotent(
        self, basic_durable_agent, call_id
    ):
        """Each turn answers two results with the same id; a re-run changes nothing."""
        agent = basic_durable_agent
        entry = AgentWorkflowEntry(
            source="test",
            triggering_workflow_instance_id=None,
            messages=[self._assistant_calling(call_id)],
            tool_history=[],
        )
        turn1 = [self._tool_reply(call_id, "a1"), self._tool_reply(call_id, "b1")]
        turn2 = [self._tool_reply(call_id, "a2"), self._tool_reply(call_id, "b2")]

        self._save_results(agent, entry, turn1)
        entry.messages.append(self._assistant_calling(call_id))
        self._save_results(agent, entry, turn2)
        self._save_results(agent, entry, turn2)

        assert [m.role for m in entry.messages] == [
            "assistant",
            "tool",
            "tool",
            "assistant",
            "tool",
            "tool",
        ]
        assert [r.execution_result for r in entry.tool_history] == [
            "a1",
            "b1",
            "a2",
            "b2",
        ]

    def test_save_tool_results_orchestrator_distinct_dispatches_each_saved(
        self, basic_durable_agent
    ):
        """Orchestrator ids are per-dispatch child instance ids; each is recorded once."""
        agent = basic_durable_agent
        entry = AgentWorkflowEntry(
            source="test",
            triggering_workflow_instance_id=None,
            messages=[],
            tool_history=[],
        )
        first = [self._tool_reply("child-1", "one")]
        second = [self._tool_reply("child-2", "two")]

        self._save_results(agent, entry, first, skip_messages=True)
        self._save_results(agent, entry, second, skip_messages=True)
        self._save_results(agent, entry, second, skip_messages=True)

        assert [r.execution_result for r in entry.tool_history] == ["one", "two"]

    def test_save_tool_results_orchestrator_rerun_saves_once(self, basic_durable_agent):
        agent = basic_durable_agent
        entry = AgentWorkflowEntry(
            source="test",
            triggering_workflow_instance_id=None,
            messages=[],
            tool_history=[],
        )
        results = [self._tool_reply("child-1", "done")]

        self._save_results(agent, entry, results, skip_messages=True)
        self._save_results(agent, entry, results, skip_messages=True)

        assert entry.messages == []
        assert len(entry.tool_history) == 1

    def test_update_agent_memory_and_history(self, basic_durable_agent):
        """Test that memory is updated via save_tool_results activity."""
        instance_id = "test-instance-123"

        # Create entry with an assistant message with tool_calls
        # Tool messages must follow an assistant message with tool_calls (OpenAI API requirement)
        assistant_message = AgentWorkflowMessage(
            role="assistant",
            content="I'll help you",
            tool_calls=[
                {
                    "id": "call_123",
                    "type": "function",
                    "function": {"name": "TestToolFunc", "arguments": "{}"},
                }
            ],
        )
        entry = AgentWorkflowEntry(
            source="test_source",
            triggering_workflow_instance_id=None,
            messages=[assistant_message],
            tool_history=[],
            last_message=assistant_message,  # Set last_message to the assistant message
        )
        basic_durable_agent._infra._state_model = entry

        # Create a simple test tool
        from dapr_agents.tool.base import AgentTool

        def test_tool_func(x: str) -> str:
            """Test tool for verification."""
            return "tool_result"

        test_tool = AgentTool.from_func(test_tool_func)
        basic_durable_agent.tools.append(test_tool)
        # Recreate tool executor with the new tool
        from dapr_agents.tool.executor import AgentToolExecutor

        basic_durable_agent.tool_executor = AgentToolExecutor(
            tools=list(basic_durable_agent.tools)
        )

        mock_ctx = Mock()

        # Call run_tool activity which executes the tool and returns result
        result = basic_durable_agent.run_tool(
            mock_ctx,
            {
                "instance_id": instance_id,
                "tool_call": {
                    "id": "call_123",
                    "type": "function",
                    "function": {
                        "name": "TestToolFunc",
                        "arguments": '{"x": "test"}',
                    },
                },
            },
        )

        # Verify run_tool returns proper result dict
        assert result["tool_call_id"] == "call_123"
        assert result["name"] == "TestToolFunc"
        assert result["content"] == "tool_result"

        # Mock save_state; save_tool_results persists tool results to state entry
        with (
            patch.object(basic_durable_agent, "save_state"),
            patch.object(basic_durable_agent._infra, "load_state"),
            patch.object(
                basic_durable_agent._infra,
                "get_state",
                side_effect=lambda wid: basic_durable_agent._infra._state_model,
            ),
        ):
            basic_durable_agent.save_tool_results(
                mock_ctx,
                {
                    "tool_results": [result],
                    "instance_id": instance_id,
                },
            )

        # Verify tool message was persisted to state entry
        entry = basic_durable_agent._state_model
        assert len(entry.messages) == 2  # Assistant message + tool message
        # Find the tool message (last one should be the tool message)
        tool_messages = [m for m in entry.messages if m.role == "tool"]
        assert len(tool_messages) == 1
        assert tool_messages[0].tool_call_id == "call_123"
        assert tool_messages[0].name == "TestToolFunc"

    def test_reconstruct_conversation_history(self, basic_durable_agent):
        """Test test_reconstruct_conversation_history helper method."""

        instance_id = "test-instance-123"

        entry = AgentWorkflowEntry(
            source="test_source",
            triggering_workflow_instance_id=None,
            messages=[
                AgentWorkflowMessage(role="user", content="Hello"),
                AgentWorkflowMessage(role="assistant", content="Hi there!"),
            ],
            tool_history=[],
        )
        basic_durable_agent._infra._state_model = entry

        with patch.object(
            basic_durable_agent._infra,
            "get_state",
            side_effect=lambda wid: basic_durable_agent._infra._state_model,
        ):
            messages = basic_durable_agent._reconstruct_conversation_history(
                instance_id
            )

        # Should include messages from instance history (system messages excluded from instance timeline)
        assert len(messages) >= 2  # At least the 2 instance messages
        # Messages may be Pydantic models or dicts
        user_messages = [
            m
            for m in messages
            if getattr(m, "role", m.get("role") if isinstance(m, dict) else None)
            == "user"
        ]
        assistant_messages = [
            m
            for m in messages
            if getattr(m, "role", m.get("role") if isinstance(m, dict) else None)
            == "assistant"
        ]
        assert len(user_messages) >= 1
        assert len(assistant_messages) >= 1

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
                "record_initial_entry",
                "finalize_workflow",
                "save_tool_results",
            ]:
                return None

        mock_workflow_context.instance_id = "test-instance-123"
        mock_workflow_context.call_activity = Mock(side_effect=track_call_activity)

        # Set up minimal state (single entry model)
        entry = AgentWorkflowEntry(
            source=None,
            triggering_workflow_instance_id="parent-instance-123",
            messages=[],
            tool_history=[],
        )
        basic_durable_agent._infra._state_model = entry

        # Run the workflow generator
        with patch.object(
            basic_durable_agent._infra,
            "get_state",
            side_effect=lambda wid: basic_durable_agent._infra._state_model,
        ):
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
        assert "record_initial_entry" in activity_names, (
            f"Missing record_initial_entry in {activity_names}"
        )
        assert "call_llm" in activity_names, f"Missing call_llm in {activity_names}"
        assert "run_tool" in activity_names, f"Missing run_tool in {activity_names}"
        assert "save_tool_results" in activity_names, (
            f"Missing save_tool_results in {activity_names}"
        )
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
                "record_initial_entry",
                "finalize_workflow",
                "save_tool_results",
                "broadcast_to_team",
                "return_response",
                "summarize",
            ]:
                return None
            return None

        mock_workflow_context.call_activity = Mock(side_effect=mock_call_activity)

        # Set up state
        entry = AgentWorkflowEntry(
            source="test_source",
            triggering_workflow_instance_id=None,
            messages=[],
            tool_history=[],
        )
        basic_durable_agent._infra._state_model = entry

        with (
            patch.object(
                basic_durable_agent._infra,
                "get_state",
                side_effect=lambda wid: basic_durable_agent._infra._state_model,
            ),
            patch.object(basic_durable_agent, "save_state"),
        ):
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

            if activity_name == "record_initial_entry":
                return None
            elif activity_name == "load_tools":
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

        # Set up state
        entry = AgentWorkflowEntry(
            source="test_source",
            triggering_workflow_instance_id=None,
            messages=[],
            tool_history=[],
        )
        basic_durable_agent._infra._state_model = entry

        with (
            patch.object(
                basic_durable_agent._infra,
                "get_state",
                side_effect=lambda wid: basic_durable_agent._infra._state_model,
            ),
            patch.object(basic_durable_agent, "save_state"),
        ):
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
        agent._infra._state_model = AgentWorkflowEntry(
            source="test_source",
            triggering_workflow_instance_id=None,
            messages=[],
            tool_history=[],
        )

        with (
            patch.object(
                agent._infra,
                "get_state",
                side_effect=lambda wid: agent._infra._state_model,
            ),
            patch.object(agent, "save_state"),
        ):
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
        agent._infra = Mock()
        agent._infra.get_state = Mock(
            return_value=Mock(messages=[], stream_context=None)
        )
        agent._reconstruct_conversation_history = Mock(return_value=[])
        agent.prompting_helper = Mock()
        agent.prompting_helper.build_initial_messages = Mock(return_value=messages)
        agent._sync_system_messages_with_state = Mock()
        agent._process_user_message = Mock()
        agent._save_assistant_message = Mock()
        agent.save_state = Mock()
        agent._get_last_user_message = Mock(return_value=None)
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
            payload={"instance_id": "wf-shape-1", "task": None, "source": "direct"},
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
            payload={"instance_id": "wf-shape-1", "task": None, "source": "direct"},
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
                "task": None,
                "source": "direct",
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
                "task": None,
                "source": "direct",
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
        from dapr_agents.types.exceptions import StructureError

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
                    "task": None,
                    "source": "direct",
                    "response_format": "IterablePlanStep",
                },
            )

        msg = str(exc_info.value)
        assert "structured-output call failed" in msg
        assert "schema='IterablePlanStep'" in msg
        assert "provider='openai'" in msg
        assert "model='gpt-4o-mock'" in msg
        assert "agent='ShapeAgent'" in msg


class TestCallLlmRedelivery:
    """call_llm must be safe to re-execute for the same turn.

    Dapr workflow activities are at-least-once: if the worker dies after
    call_llm saved state but before its completion reached the sidecar, the
    activity runs again with the same input. The re-run must not append the
    user's task a second time or leave the first run's assistant tool_calls
    orphaned, otherwise the next LLM request carries an assistant message whose
    tool_calls have no tool replies, which providers reject.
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
            AssistantMessage,
            LLMChatCandidate,
            LLMChatResponse,
        )

        mock = Mock(spec=OpenAIChatClient)
        mock.prompt_template = None
        mock.__class__.__name__ = "MockLLMClient"
        mock.provider = "openai"
        mock.api = "MockOpenAIAPI"
        mock.model = "gpt-4o-mock"
        calls = {"n": 0}

        def _generate(**kwargs):
            calls["n"] += 1
            return LLMChatResponse(
                results=[
                    LLMChatCandidate(
                        message=AssistantMessage(
                            content=None,
                            tool_calls=[
                                {
                                    "id": f"call_{calls['n']}",
                                    "type": "function",
                                    "function": {
                                        "name": "test_tool",
                                        "arguments": "{}",
                                    },
                                }
                            ],
                        ),
                        finish_reason="tool_calls",
                    )
                ]
            )

        mock.generate = Mock(side_effect=_generate)
        return mock

    @pytest.fixture
    def agent(self, mock_llm):
        store = FakeEtagStateStore()
        store.store_name = "teststatestore"
        return DurableAgent(
            name="RedeliveryAgent",
            role="Test",
            goal="Test",
            instructions=["x"],
            llm=mock_llm,
            state=AgentStateConfig(store=store),
        )

    @pytest.fixture
    def payload(self):
        return {
            "instance_id": "wf-redeliver-1",
            "task": "What is the weather?",
            "source": "direct",
            "time": "2026-01-01T00:00:00+00:00",
            "turn": 1,
        }

    @staticmethod
    def _activity_ctx(task_id):
        ctx = Mock(spec=WorkflowActivityContext)
        ctx.workflow_id = "wf-redeliver-1"
        ctx.task_id = task_id
        return ctx

    def test_redelivered_call_llm_returns_recorded_message(
        self, agent, mock_llm, payload
    ):
        first = agent.call_llm(self._activity_ctx(3), payload=dict(payload))
        # Same activity (same task id and input) delivered again after its
        # completion was lost.
        second = agent.call_llm(self._activity_ctx(3), payload=dict(payload))

        assert mock_llm.generate.call_count == 1
        assert second["id"] == first["id"]
        assert [tc["id"] for tc in second["tool_calls"]] == ["call_1"]

        entry = agent._infra.get_state("wf-redeliver-1")
        roles = [m.role for m in entry.messages]
        assert roles == ["user", "assistant"], (
            "re-executed call_llm duplicated the turn: "
            + str(
                [
                    m.model_dump(include={"role", "content", "tool_calls"})
                    for m in entry.messages
                ]
            )
        )

    def test_new_activity_task_still_calls_llm(self, agent, mock_llm, payload):
        agent.call_llm(self._activity_ctx(3), payload=dict(payload))
        agent.call_llm(self._activity_ctx(7), payload=dict(payload))

        assert mock_llm.generate.call_count == 2

    # -- same task id, different activity input -------------------------------

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("task", "What is the forecast?"),
            ("turn", 2),
            ("time", "2026-01-02T00:00:00+00:00"),
        ],
    )
    def test_message_id_differs_for_same_task_id_with_different_payload(
        self, payload, field, value
    ):
        other = {**payload, field: value}

        assert DurableAgent._call_llm_message_id(
            self._activity_ctx(3), payload
        ) != DurableAgent._call_llm_message_id(self._activity_ctx(3), other)

    def test_message_id_ignores_payload_key_order(self, payload):
        reordered = dict(reversed(list(payload.items())))

        assert DurableAgent._call_llm_message_id(
            self._activity_ctx(3), payload
        ) == DurableAgent._call_llm_message_id(self._activity_ctx(3), reordered)

    def test_same_task_id_with_different_payload_calls_llm_again(
        self, agent, mock_llm, payload
    ):
        # e.g. the instance id was reused for a new run whose first call_llm
        # gets the same task id as the earlier run's: the earlier run's
        # assistant message must not be returned for the new input.
        first = agent.call_llm(self._activity_ctx(3), payload=dict(payload))
        second = agent.call_llm(
            self._activity_ctx(3),
            payload={**payload, "task": "What is the forecast?"},
        )

        assert mock_llm.generate.call_count == 2
        assert second["id"] != first["id"]
        assert [tc["id"] for tc in second["tool_calls"]] == ["call_2"]
        entry = agent._infra.get_state("wf-redeliver-1")
        assert [m.id for m in entry.messages if m.role == "assistant"] == [
            first["id"],
            second["id"],
        ]

    # -- missing / non-integer task id ----------------------------------------

    @pytest.mark.parametrize(
        "ctx",
        [None, Mock(), Mock(spec=DaprWorkflowContext)],
        ids=["none", "plain-mock", "workflow-context"],
    )
    def test_non_activity_context_has_no_message_id(self, payload, ctx):
        assert DurableAgent._call_llm_message_id(ctx, payload) is None

    def test_non_activity_context_falls_back_to_calling_llm(
        self, agent, mock_llm, payload
    ):
        # Without an activity context there is nothing to key on, so call_llm
        # keeps its previous behaviour and calls the LLM on every execution.
        agent.call_llm(Mock(), payload=dict(payload))
        agent.call_llm(Mock(), payload=dict(payload))

        assert mock_llm.generate.call_count == 2
        entry = agent._infra.get_state("wf-redeliver-1")
        assert [m.role for m in entry.messages].count("assistant") == 2

    @pytest.mark.parametrize(
        "task_id",
        [None, "3", 3.0, True],
        ids=["none", "str", "float", "bool"],
    )
    def test_activity_context_with_non_int_task_id_fails_fast(self, payload, task_id):
        with pytest.raises(AgentError, match="task_id to be an int"):
            DurableAgent._call_llm_message_id(self._activity_ctx(task_id), payload)

    def test_activity_context_without_task_id_fails_fast(self, payload):
        ctx = Mock(spec=WorkflowActivityContext)
        ctx.workflow_id = "wf-redeliver-1"

        with pytest.raises(AgentError, match="got NoneType"):
            DurableAgent._call_llm_message_id(ctx, payload)

    def test_call_llm_fails_fast_before_touching_history_or_llm(
        self, agent, mock_llm, payload
    ):
        with pytest.raises(AgentError, match="task_id to be an int"):
            agent.call_llm(self._activity_ctx("3"), payload=dict(payload))

        mock_llm.generate.assert_not_called()
        entry = agent._infra.get_state("wf-redeliver-1")
        assert entry is None or not entry.messages

    # -- retries: new task id, same task_execution_id --------------------------

    @staticmethod
    def _sdk_activity_ctx(task_id, task_execution_id=""):
        # Mirrors the SDK: WorkflowActivityContext exposes task_id directly and
        # task_execution_id only on the inner durabletask ActivityContext.
        # test_sdk_exposes_task_execution_id pins that shape against the
        # installed SDK, since conftest replaces dapr with mocks.
        ctx = Mock(spec=WorkflowActivityContext)
        ctx.workflow_id = "wf-redeliver-1"
        ctx.task_id = task_id
        ctx.get_inner_context = Mock(
            return_value=SimpleNamespace(task_execution_id=task_execution_id)
        )
        return ctx

    def test_retry_after_committed_save_returns_recorded_message(
        self, agent, mock_llm, payload
    ):
        """Regression: a retry must not repeat a turn whose state was saved.

        The retry policy reschedules a failed activity under a new task_id but
        keeps its task_execution_id. If the first attempt's save committed but
        the call still failed (e.g. the state store client timed out after the
        write landed), the retry must return the recorded message rather than
        append the user turn again and call the LLM a second time.
        """
        commit_save = agent._infra.save_state

        def save_then_time_out(instance_id, entry=None):
            commit_save(instance_id, entry=entry)
            raise TimeoutError("state store write timed out after committing")

        with patch.object(agent._infra, "save_state", side_effect=save_then_time_out):
            with pytest.raises(TimeoutError):
                agent.call_llm(
                    self._sdk_activity_ctx(3, "exec-1"), payload=dict(payload)
                )

        retried = agent.call_llm(
            self._sdk_activity_ctx(4, "exec-1"), payload=dict(payload)
        )

        assert mock_llm.generate.call_count == 1
        assert [tc["id"] for tc in retried["tool_calls"]] == ["call_1"]
        entry = agent._infra.get_state("wf-redeliver-1")
        assert [m.role for m in entry.messages] == ["user", "assistant"]

    def test_message_id_is_stable_across_retries(self, payload):
        assert DurableAgent._call_llm_message_id(
            self._sdk_activity_ctx(3, "exec-1"), payload
        ) == DurableAgent._call_llm_message_id(
            self._sdk_activity_ctx(4, "exec-1"), payload
        )

    def test_message_id_differs_per_task_execution_id(self, payload):
        # Two separate call_activity calls never share a task_execution_id.
        assert DurableAgent._call_llm_message_id(
            self._sdk_activity_ctx(3, "exec-1"), payload
        ) != DurableAgent._call_llm_message_id(
            self._sdk_activity_ctx(3, "exec-2"), payload
        )

    def test_message_id_falls_back_to_task_id_without_execution_id(
        self, agent, mock_llm, payload
    ):
        # Older sidecars send an empty task_execution_id: redelivery (same
        # task_id) is still detected, and a new task_id still calls the LLM.
        agent.call_llm(self._sdk_activity_ctx(3), payload=dict(payload))
        agent.call_llm(self._sdk_activity_ctx(3), payload=dict(payload))
        assert mock_llm.generate.call_count == 1

        agent.call_llm(self._sdk_activity_ctx(4), payload=dict(payload))
        assert mock_llm.generate.call_count == 2

    def test_sdk_exposes_task_execution_id(self):
        """The installed SDK still provides what _call_llm_message_id reads.

        Without this, a rename in the SDK would quietly drop call_llm back to
        the task_id key, which does not survive retries.
        """
        # Since 1.19 the workflow extension ships inside the core dapr package.
        dist = importlib.metadata.distribution("dapr")

        def class_members(rel_path, class_name):
            source = dist.locate_file(rel_path).read_text()
            for node in ast.walk(ast.parse(source)):
                if isinstance(node, ast.ClassDef) and node.name == class_name:
                    return {n.name for n in node.body if isinstance(n, ast.FunctionDef)}
            raise AssertionError(f"{class_name} not found in {rel_path}")

        assert "get_inner_context" in class_members(
            "dapr/ext/workflow/workflow_activity_context.py",
            "WorkflowActivityContext",
        )
        assert "task_execution_id" in class_members(
            "dapr/ext/workflow/_durabletask/task.py", "ActivityContext"
        )


class TestPublishStreamEventStateConflict:
    """publish_stream_event must keep a concurrent write and still emit.

    ask_user schedules this activity without a retry policy, so a state
    conflict while recording a pending input is re-applied on fresh state
    inside the activity instead of failing it.
    """

    @pytest.fixture(autouse=True)
    def setup_env(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        mock_client = MockDaprClient()
        mock_client.get_state.return_value = Mock(data=None)
        monkeypatch.setattr("dapr.clients.DaprClient", lambda: mock_client)
        monkeypatch.setattr(
            "dapr_agents.storage.daprstores.base.default_dapr_client_factory",
            lambda: mock_client,
        )
        monkeypatch.setattr("dapr_agents.agents.components.time.sleep", lambda _: None)

    @pytest.fixture
    def store(self):
        store = FakeEtagStateStore()
        store.store_name = "teststatestore"
        return store

    @pytest.fixture
    def agent(self, store):
        llm = Mock(spec=OpenAIChatClient)
        llm.prompt_template = None
        llm.provider = "openai"
        llm.api = "MockOpenAIAPI"
        llm.model = "gpt-4o-mock"
        return DurableAgent(
            name="StreamAgent",
            role="Test",
            goal="Test",
            instructions=["x"],
            llm=llm,
            state=AgentStateConfig(store=store),
        )

    def test_conflict_reapplies_pending_input_and_emits(
        self, agent, store, monkeypatch
    ):
        instance_id = "wf-stream-1"
        entry = agent._infra.get_state(instance_id)
        entry.stream_context = {"root_instance_id": instance_id, "depth": 0}
        agent._infra.save_state(instance_id, entry=entry)
        key = f"{agent._infra.state_key_prefix}_{instance_id}".lower()

        real_save = store.save
        injected = {"done": False}

        def save_after_concurrent_write(**kwargs):
            if kwargs["key"] == key and not injected["done"]:
                # Another writer commits between our read and our save.
                injected["done"] = True
                current, _ = store.load_with_etag(key=key)
                current["pending_inputs"]["req-other"] = {"request_id": "req-other"}
                store.seed(key, current)
            real_save(**kwargs)

        monkeypatch.setattr(store, "save", save_after_concurrent_write)
        emitter = Mock()
        with patch.object(agent, "_build_stream_emitter", return_value=emitter):
            agent.publish_stream_event(
                Mock(spec=WorkflowActivityContext),
                {
                    "instance_id": instance_id,
                    "event_type": "user_input_requested",
                    "event_data": {"request_id": "req-1", "question": "q?"},
                },
            )

        pending = agent._infra.get_state(instance_id).pending_inputs
        assert set(pending) == {"req-other", "req-1"}
        emitter.emit_event.assert_called_once()
