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
from pydantic import BaseModel

from dapr_agents.llm.martllm.chat import MartLLMChatClient


def test_martllm_client_initialization():
    """Test default model, base URL, provider and API key env fallback."""
    with patch.dict(os.environ, {"MARTLLM_API_KEY": "env-key"}, clear=False):
        client = MartLLMChatClient()
    assert client.model == "deepseek/deepseek-v4.1-flash"
    assert client.base_url == "https://api.martllm.com/v1"
    assert client.provider == "martllm"
    assert client.api == "chat"
    assert client.api_key == "env-key"


def test_martllm_requires_api_key():
    """Test that a missing API key raises a clear error."""
    with patch.dict(os.environ, {}, clear=True):
        with pytest.raises(ValueError, match="API key is required"):
            MartLLMChatClient()


@patch("dapr_agents.llm.martllm.client.OpenAI")
def test_martllm_generate(mock_openai_class):
    """Test basic text generation using a mocked OpenAI-compatible client."""
    from openai.types.chat import ChatCompletion, ChatCompletionMessage
    from openai.types.chat.chat_completion import Choice

    mock_instance = MagicMock()
    mock_openai_class.return_value = mock_instance

    completion = ChatCompletion(
        id="test-martllm-id",
        object="chat.completion",
        created=0,
        model="deepseek/deepseek-v4.1-flash",
        choices=[
            Choice(
                index=0,
                finish_reason="stop",
                message=ChatCompletionMessage(
                    role="assistant", content="Hello from MartLLM"
                ),
            )
        ],
    )
    mock_instance.chat.completions.create.return_value = completion

    client = MartLLMChatClient(api_key="fake-key")
    response = client.generate("Say hello")

    assert response.get_message().content == "Hello from MartLLM"
    mock_openai_class.assert_called_once_with(
        api_key="fake-key", base_url="https://api.martllm.com/v1"
    )
    mock_instance.chat.completions.create.assert_called_once()


PROMPTY_WITH_MAX_TOKENS = """---
name: MartLLM Test
model:
  api: chat
  configuration:
    type: martllm
    name: z-ai/glm-5.3
    base_url: https://api.martllm.com/v1
    api_key: dummy_key
  parameters:
    temperature: 0.5
    max_tokens: 100
---
system:
You are a helpful assistant.
"""


def test_martllm_from_prompty():
    """Test initializing MartLLMChatClient from a Prompty template."""
    client = MartLLMChatClient.from_prompty(PROMPTY_WITH_MAX_TOKENS)

    assert client.model == "z-ai/glm-5.3"
    assert client.api_key == "dummy_key"
    assert client.base_url == "https://api.martllm.com/v1"

    assert client.prompty is not None
    assert client.prompty.model.parameters.temperature == 0.5
    assert client.prompty.model.parameters.max_tokens == 100


def _text_completion(content="ok"):
    from openai.types.chat import ChatCompletion, ChatCompletionMessage
    from openai.types.chat.chat_completion import Choice

    return ChatCompletion(
        id="test-martllm-id",
        object="chat.completion",
        created=0,
        model="z-ai/glm-5.3",
        choices=[
            Choice(
                index=0,
                finish_reason="stop",
                message=ChatCompletionMessage(role="assistant", content=content),
            )
        ],
    )


@patch("dapr_agents.llm.martllm.client.OpenAI")
def test_martllm_prompty_max_tokens_reaches_request(mock_openai_class):
    """A Prompty max_tokens is sent unless the call passes its own."""
    mock_instance = MagicMock()
    mock_openai_class.return_value = mock_instance
    mock_instance.chat.completions.create.return_value = _text_completion()

    client = MartLLMChatClient.from_prompty(PROMPTY_WITH_MAX_TOKENS)
    client.generate("Say hello")
    assert mock_instance.chat.completions.create.call_args.kwargs["max_tokens"] == 100

    client.generate("Say hello", max_tokens=7)
    assert mock_instance.chat.completions.create.call_args.kwargs["max_tokens"] == 7


class Weather(BaseModel):
    city: str
    temperature_c: int


@patch("dapr_agents.llm.martllm.client.OpenAI")
def test_martllm_generate_structured_output(mock_openai_class):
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
        id="test-martllm-id",
        object="chat.completion",
        created=0,
        model="deepseek/deepseek-v4.1-flash",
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
                                arguments='{"city": "Pune", "temperature_c": 24}',
                            ),
                        )
                    ],
                ),
            )
        ],
    )

    client = MartLLMChatClient(api_key="fake-key")
    result = client.generate("Weather in Pune?", response_format=Weather)

    assert isinstance(result, Weather)
    assert result.city == "Pune"
    assert result.temperature_c == 24
    sent = mock_instance.chat.completions.create.call_args.kwargs
    assert sent["tools"][0]["function"]["name"] == "Weather"


@patch("dapr_agents.llm.martllm.client.OpenAI")
def test_martllm_generate_stream(mock_openai_class):
    """generate(stream=True) yields the streamed text."""
    from openai.types.chat import ChatCompletionChunk
    from openai.types.chat.chat_completion_chunk import Choice, ChoiceDelta

    def chunk(content, finish=None):
        return ChatCompletionChunk(
            id="test-martllm-stream",
            object="chat.completion.chunk",
            created=0,
            model="deepseek/deepseek-v4.1-flash",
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
        [chunk("Hello"), chunk(" from MartLLM"), chunk(None, "stop")]
    )

    client = MartLLMChatClient(api_key="fake-key")
    chunks = list(client.generate("Say hello", stream=True))

    assert chunks
    text = "".join(
        c.result.content for c in chunks if c.result is not None and c.result.content
    )
    assert "Hello from MartLLM" in text
    assert mock_instance.chat.completions.create.call_args.kwargs["stream"] is True


def test_martllm_tracing_provider_name():
    """Tracing reports the MartLLM client as provider "martllm"."""
    from dapr_agents.observability.utils import resolve_provider_name

    assert resolve_provider_name(MartLLMChatClient(api_key="x")) == "martllm"
