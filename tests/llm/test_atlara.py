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

from dapr_agents.llm.atlara.chat import AtlaraChatClient


def test_atlara_client_initialization():
    """Test default model, base URL, provider and API key env fallback."""
    with patch.dict(os.environ, {"ATLARA_API_KEY": "env-key"}, clear=False):
        client = AtlaraChatClient()
    assert client.model == "DeepSeek-V4.1-Flash"
    assert client.base_url == "https://api.atlara.ai/v1"
    assert client.provider == "atlara"
    assert client.api == "chat"
    assert client.api_key == "env-key"


def test_atlara_requires_api_key():
    """Test that a missing API key raises a clear error."""
    with patch.dict(os.environ, {}, clear=True):
        with pytest.raises(ValueError, match="API key is required"):
            AtlaraChatClient()


@patch("dapr_agents.llm.atlara.client.OpenAI")
def test_atlara_generate(mock_openai_class):
    """Test basic text generation using a mocked OpenAI-compatible client."""
    from openai.types.chat import ChatCompletion, ChatCompletionMessage
    from openai.types.chat.chat_completion import Choice

    mock_instance = MagicMock()
    mock_openai_class.return_value = mock_instance

    completion = ChatCompletion(
        id="test-atlara-id",
        object="chat.completion",
        created=0,
        model="DeepSeek-V4.1-Flash",
        choices=[
            Choice(
                index=0,
                finish_reason="stop",
                message=ChatCompletionMessage(
                    role="assistant", content="Hello from Atlara"
                ),
            )
        ],
    )
    mock_instance.chat.completions.create.return_value = completion

    client = AtlaraChatClient(api_key="fake-key")
    response = client.generate("Say hello")

    assert response.get_message().content == "Hello from Atlara"
    mock_openai_class.assert_called_once_with(
        api_key="fake-key", base_url="https://api.atlara.ai/v1"
    )
    mock_instance.chat.completions.create.assert_called_once()


def test_atlara_from_prompty():
    """Test initializing AtlaraChatClient from a Prompty template."""
    prompty_content = """---
name: Atlara Test
model:
  api: chat
  configuration:
    type: atlara
    name: GLM-5.3
    base_url: https://api.atlara.ai/v1
    api_key: dummy_key
  parameters:
    temperature: 0.5
    max_tokens: 100
---
system:
You are a helpful assistant.
"""
    client = AtlaraChatClient.from_prompty(prompty_content)

    assert client.model == "GLM-5.3"
    assert client.api_key == "dummy_key"
    assert client.base_url == "https://api.atlara.ai/v1"

    assert client.prompty is not None
    assert client.prompty.model.parameters.temperature == 0.5
    assert client.prompty.model.parameters.max_tokens == 100
