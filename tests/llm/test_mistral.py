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
from dapr_agents.llm.mistral.chat import MistralChatClient


def test_mistral_client_initialization():
    """Test default model, environment variable fallback, and explicit model precedence."""
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("MISTRAL_MODEL", None)
        client = MistralChatClient()
        assert client.model == "mistral-large-latest"

    with patch.dict(os.environ, {"MISTRAL_MODEL": "mistral-small"}, clear=False):
        client_env = MistralChatClient()
        assert client_env.model == "mistral-small"

        client_explicit = MistralChatClient(model="mistral-medium-latest")
        assert client_explicit.model == "mistral-medium-latest"


@patch("dapr_agents.llm.mistral.client.Mistral")
def test_mistral_generate(mock_mistral_class):
    """Test basic text generation using mocked SDK and metadata population."""
    mock_instance = MagicMock()
    mock_mistral_class.return_value = mock_instance

    mock_message = MagicMock()
    mock_message.role = "assistant"
    mock_message.content = "Hello from Mistral"

    mock_choice = MagicMock()
    mock_choice.index = 0
    mock_choice.message = mock_message
    mock_choice.finish_reason = "stop"

    mock_usage = MagicMock()
    mock_usage.model_dump.return_value = {
        "prompt_tokens": 12,
        "completion_tokens": 5,
        "total_tokens": 17,
    }

    mock_resp = MagicMock()
    mock_resp.id = "test-mistral-id"
    mock_resp.model = "mistral-large-latest"
    mock_resp.created = 1700000000
    mock_resp.choices = [mock_choice]
    mock_resp.usage = mock_usage

    mock_instance.chat.complete.return_value = mock_resp

    client = MistralChatClient(api_key="fake-key")
    response = client.generate("Say hello")

    assert response.get_message().content == "Hello from Mistral"
    assert response.metadata == {
        "provider": "mistral",
        "id": "test-mistral-id",
        "model": "mistral-large-latest",
        "created": 1700000000,
        "usage": {
            "prompt_tokens": 12,
            "completion_tokens": 5,
            "total_tokens": 17,
        },
    }
    mock_instance.chat.complete.assert_called_once()


@patch("dapr_agents.llm.mistral.client.Mistral")
def test_mistral_generate_without_usage(mock_mistral_class):
    """Test generation metadata when SDK response has no usage object."""
    mock_instance = MagicMock()
    mock_mistral_class.return_value = mock_instance

    mock_message = MagicMock()
    mock_message.role = "assistant"
    mock_message.content = "Hi"

    mock_choice = MagicMock()
    mock_choice.index = 0
    mock_choice.message = mock_message
    mock_choice.finish_reason = "stop"

    mock_resp = MagicMock()
    mock_resp.id = "test-mistral-no-usage"
    mock_resp.model = "mistral-small"
    mock_resp.choices = [mock_choice]
    mock_resp.usage = None
    mock_resp.created = None

    mock_instance.chat.complete.return_value = mock_resp

    client = MistralChatClient(api_key="fake-key", model="mistral-small")
    response = client.generate("Hi")

    assert response.metadata == {
        "provider": "mistral",
        "id": "test-mistral-no-usage",
        "model": "mistral-small",
        "usage": None,
    }


def test_mistral_from_prompty():
    """Test initializing MistralChatClient from a Prompty template with MISTRAL_MODEL set."""
    prompty_content = """---
name: Mistral Test
model:
  api: chat
  configuration:
    type: mistral
    name: mistral-small
    endpoint: https://api.mistral.ai/v1
    api_key: dummy_key
  parameters:
    temperature: 0.5
    max_tokens: 100
---
system:
You are a helpful assistant.
"""
    with patch.dict(os.environ, {"MISTRAL_MODEL": "other-model"}, clear=False):
        client = MistralChatClient.from_prompty(prompty_content)

    assert client.model == "mistral-small"
    assert client.api_key == "dummy_key"
    assert client.endpoint == "https://api.mistral.ai/v1"

    assert client.prompty is not None
    assert client.prompty.model.parameters.temperature == 0.5
    assert client.prompty.model.parameters.max_tokens == 100
