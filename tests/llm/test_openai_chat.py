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

"""OpenAIChatClient picks a default model and merges Prompty parameters into requests."""

from typing import Any
from unittest.mock import MagicMock

import pytest
from openai.types.chat import ChatCompletion
from pydantic import BaseModel

from dapr_agents.llm.openai import OpenAIChatClient

PROMPTY = """
---
name: Basic Prompt
model:
    api: chat
    configuration:
        type: openai
        name: gpt-5.4
    parameters:
        max_completion_tokens: 128
        temperature: 0.2
---
user:
{{question}}
"""

CHAT_COMPLETION = ChatCompletion.model_validate(
    {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-5.4",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": '{"name": "Bilbo"}'},
            }
        ],
    }
)


class Hobbit(BaseModel):
    name: str


@pytest.fixture(autouse=True)
def no_model_in_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_MODEL", raising=False)


@pytest.fixture(autouse=True)
def fake_sdk_client(monkeypatch: pytest.MonkeyPatch) -> None:
    sdk_client = MagicMock()
    sdk_client.chat.completions.create.return_value = CHAT_COMPLETION
    monkeypatch.setattr(OpenAIChatClient, "get_client", lambda self: sdk_client)


def request_of(client: OpenAIChatClient, **generate_options: Any) -> dict[str, Any]:
    """Return the request that ``client.generate`` hands to the OpenAI SDK."""
    client.generate(input_data={"question": "Who are you?"}, **generate_options)
    return client.client.chat.completions.create.call_args.kwargs


def test_default_model() -> None:
    assert OpenAIChatClient().model == "gpt-5.4"


def test_environment_variable_replaces_the_default_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_MODEL", "my-model")
    assert OpenAIChatClient().model == "my-model"


def test_azure_deployment_replaces_the_default_model() -> None:
    assert OpenAIChatClient(azure_deployment="my-deployment").model == "my-deployment"


def test_prompty_file_limits_the_completion() -> None:
    request = request_of(OpenAIChatClient.from_prompty(PROMPTY))
    assert request["max_completion_tokens"] == 128


def test_null_prompty_parameters_are_not_sent() -> None:
    request = request_of(OpenAIChatClient.from_prompty(PROMPTY))
    assert "max_tokens" not in request


def test_prompty_client_accepts_a_response_format() -> None:
    client = OpenAIChatClient.from_prompty(PROMPTY)
    request = request_of(client, response_format=Hobbit)
    assert request["response_format"]["json_schema"]["name"] == "Hobbit"
