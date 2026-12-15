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

"""Configuration for pytest."""

import pytest
import sys
import os
import json
import tempfile
import shutil
from enum import Enum
from unittest.mock import MagicMock

# Add the project root to the Python path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def create_mock_module(name: str) -> MagicMock:
    """Create a mock module with the given name."""
    mock = MagicMock()
    mock.__name__ = name
    return mock


# Import the real MCP helpers from the SDK before the blanket dapr mock below.
# `dapr_agents.tool.base` does `from dapr.ext.workflow.mcp_schema import ...` at
# module load time; the MagicMock that replaces `dapr` in sys.modules would
# otherwise hide these real submodules.
try:
    import dapr.ext.workflow.mcp as _real_mcp_module
    import dapr.ext.workflow.mcp_schema as _real_mcp_schema_module

    _HAVE_REAL_MCP = True
except ImportError:
    _real_mcp_module = None
    _real_mcp_schema_module = None
    _HAVE_REAL_MCP = False

# The real workflow client, captured before the blanket dapr mock below hides
# it, so tests can autospec fakes against its method signatures.
from dapr.ext.workflow import DaprWorkflowClient as RealDaprWorkflowClient  # noqa: E402


# Create mock modules for Dapr
mock_dapr = MagicMock()
mock_dapr.common = MagicMock()
mock_dapr.common.pubsub = MagicMock()
mock_dapr.common.pubsub.subscription = MagicMock()
mock_dapr.common.pubsub.subscription.StreamCancelledError = Exception
mock_dapr.common.pubsub.subscription.SubscriptionMessage = MagicMock


# Register the mock modules
sys.modules["dapr"] = mock_dapr
sys.modules["dapr.common"] = mock_dapr.common
sys.modules["dapr.common.pubsub"] = mock_dapr.common.pubsub
sys.modules["dapr.common.pubsub.subscription"] = mock_dapr.common.pubsub.subscription


class MockDaprPubSub:
    pass


class MockMessageRoutingMixin:
    pass


mock_messaging = MagicMock()
mock_messaging.__path__ = ["dapr_agents/workflow/messaging"]  # Make it a package
mock_messaging.__spec__ = MagicMock()
mock_messaging.DaprPubSub = MockDaprPubSub
mock_messaging.MessageRoutingMixin = MockMessageRoutingMixin

mock_routing = MagicMock()
mock_routing.MessageRoutingMixin = MockMessageRoutingMixin

# Register the messaging mocks
sys.modules["dapr_agents.workflow.messaging"] = mock_messaging
sys.modules["dapr_agents.workflow.mixins.routing"] = mock_routing


class MockWorkflowState:
    pass


class MockWorkflowRuntime:
    def activity(self, name):
        return lambda x: x


class MockDaprWorkflowClient:
    pass


class MockDaprWorkflowContext:
    """Mock DaprWorkflowContext for testing."""

    def __init__(self):
        self.instance_id = "test-instance"
        self.is_replaying = False
        self.call_activity = MagicMock()
        self.wait_for_external_event = MagicMock()
        self.create_timer = MagicMock()
        self.continue_as_new = MagicMock()
        self.set_custom_status = MagicMock()

    def is_patched(self, patch_name: str) -> bool:
        return True


@pytest.fixture
def history_path_only(monkeypatch):
    """Fail the test if it reaches a pre-patch (``_legacy``) DurableAgent method,
    also through another name (an old-path fixture aliasing it)."""
    from dapr_agents.agents.durable import DurableAgent

    for name in [
        n
        for n in dir(DurableAgent)
        if n.endswith("_legacy")
        or getattr(getattr(DurableAgent, n, None), "__name__", "").endswith("_legacy")
    ]:

        def reached(*_args, _name=name, **_kwargs):
            raise AssertionError(f"{_name} ran in a history-path test")

        monkeypatch.setattr(DurableAgent, name, reached)


class MockWorkflowActivityContext:
    pass


class MockDaprClient:
    """Mock DaprClient that supports context manager and returns properly structured responses."""

    def __init__(self, runtime_config=None, http_timeout_seconds=10):
        """Initialize mock with optional runtime config for observability tests."""
        self.runtime_config = runtime_config or {}
        self.query_state = MagicMock()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def __call__(self, *args, **kwargs):
        """Support being called as a constructor."""
        return self

    def get_state(self, store_name, key, **kwargs):
        """Return a mock state response with proper structure."""
        response = MagicMock()

        # Handle runtime config from statestore for observability tests
        if store_name == "agent-runtime" and key == "agent_runtime":
            if self.runtime_config:
                response.data = json.dumps(self.runtime_config).encode("utf-8")
            else:
                response.data = None
        else:
            response.data = None

        response.etag = None
        response.json = MagicMock(return_value={})
        return response

    def save_state(self, store_name, key, value, **kwargs):
        """Mock save_state that does nothing."""
        pass

    def delete_state(self, store_name, key, **kwargs):
        """Mock delete_state that does nothing."""
        pass

    def get_metadata(self):
        """Mock get_metadata that returns empty metadata or with runtime statestore."""
        response = MagicMock()

        components = []
        # Add runtime statestore component if runtime config is provided
        if self.runtime_config:
            runtime_component = MagicMock()
            runtime_component.type = "state.redis"
            runtime_component.name = "agent-runtime"
            components.append(runtime_component)

        response.registered_components = components
        response.application_id = "test-app-id"
        return response


class MockConversationInput:
    pass


class MockConversationResponse:
    pass


class MockStateItem:
    pass


class MockSubscription:
    pass


class StreamInactiveError(Exception):
    pass


# Copy of the real enum. The mocked SDK would import this as a MagicMock, which can't be a `match` class pattern.
class TopicEventResponseStatus(Enum):
    success = 0
    retry = 1
    drop = 2


mock_dapr.ext.workflow.WorkflowRuntime = MockWorkflowRuntime
mock_dapr.ext.workflow.DaprWorkflowClient = MockDaprWorkflowClient
mock_dapr.ext.workflow.DaprWorkflowContext = MockDaprWorkflowContext
mock_dapr.ext.workflow.WorkflowActivityContext = MockWorkflowActivityContext
mock_dapr.ext.workflow.workflow_state.WorkflowState = MockWorkflowState
mock_dapr.clients.DaprClient = MockDaprClient
mock_dapr.clients.grpc._request.ConversationInput = MockConversationInput
mock_dapr.clients.grpc._response.ConversationResponse = MockConversationResponse
mock_dapr.clients.grpc._response.TopicEventResponseStatus = TopicEventResponseStatus
mock_dapr.clients.grpc._state.StateItem = MockStateItem
mock_dapr.clients.grpc.subscription.StreamInactiveError = StreamInactiveError
mock_dapr.aio.clients.grpc.subscription.Subscription = MockSubscription

mock_modules = {
    "dapr": mock_dapr,
    "dapr.ext": mock_dapr.ext,
    "dapr.ext.fastapi": mock_dapr.ext.fastapi,
    "dapr.ext.workflow": mock_dapr.ext.workflow,
    "dapr.ext.workflow.workflow_state": mock_dapr.ext.workflow.workflow_state,
    "dapr.clients": mock_dapr.clients,
    "dapr.clients.grpc": mock_dapr.clients.grpc,
    "dapr.clients.grpc._request": mock_dapr.clients.grpc._request,
    "dapr.clients.grpc._response": mock_dapr.clients.grpc._response,
    "dapr.clients.grpc._state": mock_dapr.clients.grpc._state,
    "dapr.clients.grpc.subscription": mock_dapr.clients.grpc.subscription,
    "dapr.aio": mock_dapr.aio,
    "dapr.aio.clients": mock_dapr.aio.clients,
    "dapr.aio.clients.grpc": mock_dapr.aio.clients.grpc,
    "dapr.aio.clients.grpc.subscription": mock_dapr.aio.clients.grpc.subscription,
}

for name, mock in mock_modules.items():
    sys.modules[name] = mock

# Restore the real MCP submodules so `from dapr.ext.workflow.mcp_schema import ...`
# resolves to the real implementation (used by dapr_agents.tool.base at import
# time). The blanket dapr mock above would otherwise hide them.
if _HAVE_REAL_MCP:
    sys.modules["dapr.ext.workflow.mcp"] = _real_mcp_module
    sys.modules["dapr.ext.workflow.mcp_schema"] = _real_mcp_schema_module
    mock_dapr.ext.workflow.mcp = _real_mcp_module
    mock_dapr.ext.workflow.mcp_schema = _real_mcp_schema_module
    mock_dapr.ext.workflow.MCPToolDef = _real_mcp_module.MCPToolDef
    mock_dapr.ext.workflow.MCP_WORKFLOW_PREFIX = _real_mcp_module.MCP_WORKFLOW_PREFIX

# This file is used by pytest to configure the test environment
# and provide shared fixtures across all tests.


@pytest.fixture(scope="session")
def temp_dir():
    """Create a temporary directory for tests."""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir)


# Mark all tests in this directory as asyncio tests
def pytest_collection_modifyitems(items):
    """Add asyncio marker to all test items."""
    for item in items:
        if (
            "test_" in item.name
            and hasattr(item.function, "__code__")
            and item.function.__code__.co_flags & 0x80
        ):
            item.add_marker(pytest.mark.asyncio)


@pytest.fixture(autouse=True)
def patch_openai_client(monkeypatch):
    monkeypatch.setattr("openai.OpenAI", MagicMock())


@pytest.fixture(autouse=True)
def patch_dapr_client(monkeypatch):
    """Route the default Dapr client factory used by storage to the in-memory mock."""

    def _mock_factory() -> MockDaprClient:
        return MockDaprClient()

    monkeypatch.setattr(
        "dapr_agents.storage.daprstores.base.default_dapr_client_factory",
        _mock_factory,
    )


@pytest.fixture(autouse=True)
def set_llm_component_default_env(monkeypatch):
    """Ensure DAPR_LLM_COMPONENT_DEFAULT is set for all tests."""
    monkeypatch.setenv("DAPR_LLM_COMPONENT_DEFAULT", "openai")


@pytest.fixture(autouse=True)
def set_openai_api_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")


# Cleanup after all tests
def pytest_sessionfinish(session, exitstatus):
    """Clean up after all tests are done."""
    for name in mock_modules:
        if name in sys.modules:
            del sys.modules[name]
