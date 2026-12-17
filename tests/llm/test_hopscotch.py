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
from unittest.mock import patch, MagicMock

import pytest

from dapr_agents.llm.hopscotch.chat import HopscotchChatClient


def test_hopscotch_client_initialization():
    """Test default model, base URL, provider and API key env fallback."""
    with patch.dict(os.environ, {"HOPSCOTCH_API_KEY": "env-key"}, clear=False):
        client = HopscotchChatClient()
    assert client.model == "z-ai/glm-5.3"
    assert client.base_url == "https://api.hopscotchlabs.ai/v1"
    assert client.provider == "hopscotch"
    assert client.api == "chat"
    assert client.api_key == "env-key"


def test_hopscotch_requires_api_key():
    """Test that a missing API key raises a clear error."""
    with patch.dict(os.environ, {}, clear=True):
        with pytest.raises(ValueError, match="API key is required"):
            HopscotchChatClient()


@patch("dapr_agents.llm.hopscotch.client.OpenAI")
def test_hopscotch_generate(mock_openai_class):
    """Test basic text generation using a mocked OpenAI-compatible client."""
    from openai.types.chat import ChatCompletion, ChatCompletionMessage
    from openai.types.chat.chat_completion import Choice

    mock_instance = MagicMock()
    mock_openai_class.return_value = mock_instance

    completion = ChatCompletion(
        id="test-hopscotch-id",
        object="chat.completion",
        created=0,
        model="z-ai/glm-5.3",
        choices=[
            Choice(
                index=0,
                finish_reason="stop",
                message=ChatCompletionMessage(
                    role="assistant", content="Hello from Hopscotch"
                ),
            )
        ],
    )
    mock_instance.chat.completions.create.return_value = completion

    client = HopscotchChatClient(api_key="fake-key")
    response = client.generate("Say hello")

    assert response.get_message().content == "Hello from Hopscotch"
    mock_openai_class.assert_called_once_with(
        api_key="fake-key", base_url="https://api.hopscotchlabs.ai/v1"
    )
    mock_instance.chat.completions.create.assert_called_once()


def test_hopscotch_from_prompty():
    """Test initializing HopscotchChatClient from a Prompty template."""
    prompty_content = """---
name: Hopscotch Test
model:
  api: chat
  configuration:
    type: hopscotch
    name: moonshot-kimi/kimi-k3.1-pro
    base_url: https://api.hopscotchlabs.ai/v1
    api_key: dummy_key
  parameters:
    temperature: 0.5
    max_tokens: 100
---
system:
You are a helpful assistant.
"""
    client = HopscotchChatClient.from_prompty(prompty_content)

    assert client.model == "moonshot-kimi/kimi-k3.1-pro"
    assert client.api_key == "dummy_key"
    assert client.base_url == "https://api.hopscotchlabs.ai/v1"

    assert client.prompty is not None
    assert client.prompty.model.parameters.temperature == 0.5
    assert client.prompty.model.parameters.max_tokens == 100


def _text_completion(content="ok", model="z-ai/glm-5.3"):
    from openai.types.chat import ChatCompletion, ChatCompletionMessage
    from openai.types.chat.chat_completion import Choice

    return ChatCompletion(
        id="test-hopscotch-id",
        object="chat.completion",
        created=0,
        model=model,
        choices=[
            Choice(
                index=0,
                finish_reason="stop",
                message=ChatCompletionMessage(role="assistant", content=content),
            )
        ],
    )


PROMPTY_SPEC = """---
name: Hopscotch spec
model:
  api: chat
  configuration:
    type: hopscotch
    name: moonshot-kimi/kimi-k3.1-pro
    base_url: https://api.hopscotchlabs.ai/v1
    api_key: dummy_key
  parameters:
    temperature: 0.5
    max_tokens: 100
---
system:
You are a helpful assistant.
"""


@patch("dapr_agents.llm.hopscotch.client.OpenAI")
def test_hopscotch_prompty_parameters_reach_the_request(mock_openai_class):
    """Prompty model and parameters are sent unless overridden."""
    mock_instance = MagicMock()
    mock_openai_class.return_value = mock_instance
    mock_instance.chat.completions.create.return_value = _text_completion()

    client = HopscotchChatClient.from_prompty(PROMPTY_SPEC)
    client.generate("hi")
    sent = mock_instance.chat.completions.create.call_args.kwargs
    assert sent["model"] == "moonshot-kimi/kimi-k3.1-pro"
    assert sent["max_tokens"] == 100
    assert sent["temperature"] == 0.5

    client.generate("hi", model="z-ai/glm-5.3", max_tokens=300)
    sent = mock_instance.chat.completions.create.call_args.kwargs
    assert sent["model"] == "z-ai/glm-5.3"
    assert sent["max_tokens"] == 300


@patch("dapr_agents.llm.hopscotch.client.OpenAI")
def test_hopscotch_prompty_without_name_keeps_default_model(mock_openai_class):
    """A Prompty spec without a model name falls back to the client default."""
    mock_instance = MagicMock()
    mock_openai_class.return_value = mock_instance
    mock_instance.chat.completions.create.return_value = _text_completion()

    spec = PROMPTY_SPEC.replace("    name: moonshot-kimi/kimi-k3.1-pro\n", "")
    client = HopscotchChatClient.from_prompty(spec)
    assert client.model == "z-ai/glm-5.3"
    client.generate("hi")
    assert (
        mock_instance.chat.completions.create.call_args.kwargs["model"]
        == "z-ai/glm-5.3"
    )


def test_hopscotch_rejects_empty_api_key():
    """An empty HOPSCOTCH_API_KEY raises the missing-key error."""
    with patch.dict(os.environ, {"HOPSCOTCH_API_KEY": ""}, clear=True):
        with pytest.raises(ValueError, match="API key is required"):
            HopscotchChatClient()


@patch("dapr_agents.llm.hopscotch.client.OpenAI")
def test_hopscotch_generate_sends_tools(mock_openai_class):
    """Tools passed to generate() reach the request in OpenAI tool format."""
    from dapr_agents.tool import tool

    @tool
    def get_weather(city: str) -> str:
        """Get the weather for a city."""
        return f"Sunny in {city}"

    mock_instance = MagicMock()
    mock_openai_class.return_value = mock_instance
    mock_instance.chat.completions.create.return_value = _text_completion()

    client = HopscotchChatClient(api_key="fake-key")
    client.generate("What is the weather in Paris?", tools=[get_weather])
    tools = mock_instance.chat.completions.create.call_args.kwargs["tools"]
    assert tools[0]["type"] == "function"
    assert tools[0]["function"]["name"] == "get_weather"
    assert "city" in tools[0]["function"]["parameters"]["properties"]


@patch("dapr_agents.llm.hopscotch.client.OpenAI")
def test_hopscotch_generate_structured_output(mock_openai_class):
    """response_format returns the validated model from tool_calls."""
    from pydantic import BaseModel
    from openai.types.chat import ChatCompletion, ChatCompletionMessage
    from openai.types.chat.chat_completion import Choice
    from openai.types.chat.chat_completion_message_tool_call import (
        ChatCompletionMessageToolCall,
        Function,
    )

    class City(BaseModel):
        name: str
        country: str

    mock_instance = MagicMock()
    mock_openai_class.return_value = mock_instance
    mock_instance.chat.completions.create.return_value = ChatCompletion(
        id="test-hopscotch-id",
        object="chat.completion",
        created=0,
        model="z-ai/glm-5.3",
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
                                name="City",
                                arguments=('{"name": "Ottawa", "country": "Canada"}'),
                            ),
                        )
                    ],
                ),
            )
        ],
    )

    client = HopscotchChatClient(api_key="fake-key")
    result = client.generate("Capital of Canada?", response_format=City)
    assert isinstance(result, City)
    assert result.name == "Ottawa"
    sent = mock_instance.chat.completions.create.call_args.kwargs
    assert sent["tools"][0]["function"]["name"] == "City"
