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

"""A reasoning effort set on OpenAIChatClient is part of its requests."""

from typing import Any
from unittest.mock import MagicMock

from openai.types.chat import ChatCompletion

from dapr_agents.llm.openai import OpenAIChatClient

PROMPTY = """
---
name: Basic Prompt
model:
    api: chat
    configuration:
        type: openai
        name: gpt-6-luna
        api_key: test-key
    parameters:
        temperature: 1
---
user:
{{question}}
"""

CHAT_COMPLETION = ChatCompletion.model_validate(
    {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-6-luna",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "Hello"},
            }
        ],
    }
)


def request_of(client: OpenAIChatClient, **generate_options: Any) -> dict[str, Any]:
    """Return the request that ``client.generate`` hands to the OpenAI SDK."""
    sdk_client = MagicMock()
    sdk_client.chat.completions.create.return_value = CHAT_COMPLETION
    client._client = sdk_client
    client.generate("Hi", **generate_options)
    return sdk_client.chat.completions.create.call_args.kwargs


def test_client_setting_is_sent() -> None:
    client = OpenAIChatClient(api_key="test-key", reasoning_effort="none")
    assert request_of(client)["reasoning_effort"] == "none"


def test_client_setting_is_sent_with_a_prompty_file() -> None:
    client = OpenAIChatClient.from_prompty(PROMPTY)
    client.reasoning_effort = "none"
    assert request_of(client)["reasoning_effort"] == "none"


def test_call_argument_overrides_client_setting() -> None:
    client = OpenAIChatClient(api_key="test-key", reasoning_effort="none")
    request = request_of(client, reasoning_effort="low")
    assert request["reasoning_effort"] == "low"


def test_nothing_is_sent_without_a_setting() -> None:
    client = OpenAIChatClient(api_key="test-key")
    assert "reasoning_effort" not in request_of(client)
