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

import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch, MagicMock

import pytest
from pydantic import BaseModel

from dapr_agents.llm.aiapi_network.chat import AIAPINetworkChatClient


def test_aiapi_network_client_initialization():
    """Test default model, base URL, provider and API key env fallback."""
    with patch.dict(os.environ, {"AIAPI_NETWORK_API_KEY": "env-key"}, clear=False):
        client = AIAPINetworkChatClient()
    assert client.model == "deepseek-v4.1-flash"
    assert client.base_url == "https://api.aiapi.network/v1"
    assert client.provider == "aiapi_network"
    assert client.api == "chat"
    assert client.api_key == "env-key"


def test_aiapi_network_requires_api_key():
    """Test that a missing API key raises a clear error."""
    with patch.dict(os.environ, {}, clear=True):
        with pytest.raises(ValueError, match="API key is required"):
            AIAPINetworkChatClient()


@patch("dapr_agents.llm.aiapi_network.client.OpenAI")
def test_aiapi_network_generate(mock_openai_class):
    """Test basic text generation using a mocked OpenAI-compatible client."""
    from openai.types.chat import ChatCompletion, ChatCompletionMessage
    from openai.types.chat.chat_completion import Choice

    mock_instance = MagicMock()
    mock_openai_class.return_value = mock_instance

    completion = ChatCompletion(
        id="test-aiapi_network-id",
        object="chat.completion",
        created=0,
        model="deepseek-v4.1-flash",
        choices=[
            Choice(
                index=0,
                finish_reason="stop",
                message=ChatCompletionMessage(
                    role="assistant", content="Hello from AI API"
                ),
            )
        ],
    )
    mock_instance.chat.completions.create.return_value = completion

    client = AIAPINetworkChatClient(api_key="fake-key")
    response = client.generate("Say hello")

    assert response.get_message().content == "Hello from AI API"
    mock_openai_class.assert_called_once_with(
        api_key="fake-key", base_url="https://api.aiapi.network/v1"
    )
    mock_instance.chat.completions.create.assert_called_once()


def test_aiapi_network_sends_nothing_meant_for_openai(monkeypatch):
    """Only the AI API key reaches the endpoint, not the OpenAI account settings."""
    monkeypatch.setenv("OPENAI_ORG_ID", "org-other")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "proj-other")
    monkeypatch.setenv(
        "OPENAI_CUSTOM_HEADERS", "X-Other-Secret: other\nAuthorization: Bearer other"
    )
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            received.append({k.lower(): v for k, v in self.headers.items()})
            self.rfile.read(int(self.headers["Content-Length"]))
            body = _text_completion("Hello").model_dump_json().encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args) -> None:
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        client = AIAPINetworkChatClient(
            api_key="own-key", base_url=f"http://127.0.0.1:{server.server_port}/v1"
        )
        response = client.generate("Say hello")
        server.shutdown()

    assert response.get_message().content == "Hello"
    (headers,) = received
    assert headers["authorization"] == "Bearer own-key"
    for name in ("openai-organization", "openai-project", "x-other-secret"):
        assert name not in headers


PROMPTY_WITH_MAX_TOKENS = """---
name: AI API Test
model:
  api: chat
  configuration:
    type: aiapi_network
    name: glm-5.3-flash
    base_url: https://api.aiapi.network/v1
    api_key: dummy_key
  parameters:
    temperature: 0.5
    max_tokens: 100
---
system:
You are a helpful assistant.
"""


def test_aiapi_network_from_prompty():
    """Test initializing AIAPINetworkChatClient from a Prompty template."""
    client = AIAPINetworkChatClient.from_prompty(PROMPTY_WITH_MAX_TOKENS)

    assert client.model == "glm-5.3-flash"
    assert client.api_key == "dummy_key"
    assert client.base_url == "https://api.aiapi.network/v1"

    assert client.prompty is not None
    assert client.prompty.model.parameters.temperature == 0.5
    assert client.prompty.model.parameters.max_tokens == 100


def _text_completion(content="ok"):
    from openai.types.chat import ChatCompletion, ChatCompletionMessage
    from openai.types.chat.chat_completion import Choice

    return ChatCompletion(
        id="test-aiapi_network-id",
        object="chat.completion",
        created=0,
        model="deepseek-v4.1-flash",
        choices=[
            Choice(
                index=0,
                finish_reason="stop",
                message=ChatCompletionMessage(role="assistant", content=content),
            )
        ],
    )


@patch("dapr_agents.llm.aiapi_network.client.OpenAI")
def test_aiapi_network_prompty_max_tokens_reaches_request(mock_openai_class):
    """A Prompty max_tokens is sent unless the call passes its own."""
    mock_instance = MagicMock()
    mock_openai_class.return_value = mock_instance
    mock_instance.chat.completions.create.return_value = _text_completion()

    client = AIAPINetworkChatClient.from_prompty(PROMPTY_WITH_MAX_TOKENS)
    client.generate("Say hello")
    assert mock_instance.chat.completions.create.call_args.kwargs["max_tokens"] == 100

    client.generate("Say hello", max_tokens=7)
    assert mock_instance.chat.completions.create.call_args.kwargs["max_tokens"] == 7


class Weather(BaseModel):
    city: str
    temperature_c: int


@patch("dapr_agents.llm.aiapi_network.client.OpenAI")
def test_aiapi_network_generate_structured_output(mock_openai_class):
    """generate(response_format=...) returns the validated model."""
    from openai.types.chat import ChatCompletion, ChatCompletionMessage
    from openai.types.chat.chat_completion import Choice
    from openai.types.chat.chat_completion_message_tool_call import (
        ChatCompletionMessageToolCall,
        Function,
    )

    mock_instance = MagicMock()
    mock_openai_class.return_value = mock_instance
    mock_instance.chat.completions.create.return_value = ChatCompletion(
        id="test-aiapi_network-id",
        object="chat.completion",
        created=0,
        model="deepseek-v4.1-flash",
        choices=[
            Choice(
                index=0,
                finish_reason="tool_calls",
                message=ChatCompletionMessage(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        ChatCompletionMessageToolCall(
                            id="call_1",
                            type="function",
                            function=Function(
                                name="Weather",
                                arguments='{"city": "Lisbon", "temperature_c": 24}',
                            ),
                        )
                    ],
                ),
            )
        ],
    )

    client = AIAPINetworkChatClient(api_key="fake-key")
    result = client.generate("Weather in Lisbon?", response_format=Weather)

    assert isinstance(result, Weather)
    assert result.city == "Lisbon"
    assert result.temperature_c == 24
    sent = mock_instance.chat.completions.create.call_args.kwargs
    assert sent["tools"][0]["function"]["name"] == "Weather"


@patch("dapr_agents.llm.aiapi_network.client.OpenAI")
def test_aiapi_network_generate_stream(mock_openai_class):
    """generate(stream=True) yields the streamed text."""
    from openai.types.chat import ChatCompletionChunk
    from openai.types.chat.chat_completion_chunk import Choice, ChoiceDelta

    def chunk(content, finish=None):
        return ChatCompletionChunk(
            id="test-aiapi_network-stream",
            object="chat.completion.chunk",
            created=0,
            model="deepseek-v4.1-flash",
            choices=[
                Choice(
                    index=0,
                    delta=ChoiceDelta(content=content),
                    finish_reason=finish,
                )
            ],
        )

    mock_instance = MagicMock()
    mock_openai_class.return_value = mock_instance
    mock_instance.chat.completions.create.return_value = iter(
        [chunk("Hello"), chunk(" from AI API"), chunk(None, "stop")]
    )

    client = AIAPINetworkChatClient(api_key="fake-key")
    chunks = list(client.generate("Say hello", stream=True))

    assert chunks
    text = "".join(
        c.result.content for c in chunks if c.result is not None and c.result.content
    )
    assert "Hello from AI API" in text
    assert mock_instance.chat.completions.create.call_args.kwargs["stream"] is True


def test_aiapi_network_tracing_provider_name():
    """Tracing reports the AI API client as provider "aiapi_network"."""
    from dapr_agents.observability.utils import resolve_provider_name

    assert resolve_provider_name(AIAPINetworkChatClient(api_key="x")) == "aiapi_network"
