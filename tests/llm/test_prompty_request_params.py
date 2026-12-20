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


"""Prompty model and max_tokens reach the request in every OpenAI-compatible client."""

import importlib
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

CLIENTS = [
    ("openai", "openai.chat", "OpenAIChatClient", "openai.client.openai"),
    ("nvidia", "nvidia.chat", "NVIDIAChatClient", "nvidia.client"),
    ("iflytek", "iflytek.chat", "IFlytekChatClient", "iflytek.client"),
    ("atlascloud", "atlascloud.chat", "AtlasCloudChatClient", "atlascloud.client"),
    ("atlara", "atlara.chat", "AtlaraChatClient", "atlara.client"),
]

TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    },
}

PROMPTY = """---
name: Request params
model:
  api: chat
  configuration:
    type: {provider}
    name: spec-model
    base_url: http://localhost/v1
    api_key: test-key
{parameters}---
system:
You are a helpful assistant.
"""

MAX_TOKENS_100 = "  parameters:\n    max_tokens: 100\n"
TEMPERATURE_ONLY = "  parameters:\n    temperature: 0.5\n"


@pytest.mark.parametrize("extra", [{}, {"tools": [TOOL]}], ids=["plain", "tools"])
@pytest.mark.parametrize(
    ("provider", "chat_module", "class_name", "sdk_module"),
    CLIENTS,
    ids=[client[0] for client in CLIENTS],
)
def test_prompty_model_and_max_tokens_reach_the_request(
    provider: str,
    chat_module: str,
    class_name: str,
    sdk_module: str,
    extra: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    client_class = getattr(
        importlib.import_module(f"dapr_agents.llm.{chat_module}"), class_name
    )
    with patch(f"dapr_agents.llm.{sdk_module}.OpenAI") as sdk:
        create = sdk.return_value.chat.completions.create
        create.return_value = MagicMock()
        client = client_class.from_prompty(
            PROMPTY.format(provider=provider, parameters=MAX_TOKENS_100)
        )

        # A stream is lazy, so the request can be checked without a response.
        client.generate("hi", stream=True, **extra)
        assert create.call_args.kwargs["model"] == "spec-model"
        assert create.call_args.kwargs["max_tokens"] == 100
        assert create.call_args.kwargs["stream"] is True
        assert bool(create.call_args.kwargs.get("tools")) == bool(extra)

        client.generate("hi", stream=True, model="call-model", max_tokens=7, **extra)
        assert create.call_args.kwargs["model"] == "call-model"
        assert create.call_args.kwargs["max_tokens"] == 7


@pytest.mark.parametrize(
    ("provider", "chat_module", "class_name", "sdk_module"),
    CLIENTS,
    ids=[client[0] for client in CLIENTS],
)
def test_client_default_applies_when_prompty_has_no_max_tokens(
    provider: str,
    chat_module: str,
    class_name: str,
    sdk_module: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    client_class = getattr(
        importlib.import_module(f"dapr_agents.llm.{chat_module}"), class_name
    )
    # OpenAIChatClient has no max_tokens default, so it sends none.
    field = client_class.model_fields.get("max_tokens")
    default = field.default if field else None
    with patch(f"dapr_agents.llm.{sdk_module}.OpenAI") as sdk:
        create = sdk.return_value.chat.completions.create
        create.return_value = MagicMock()
        client = client_class.from_prompty(
            PROMPTY.format(provider=provider, parameters=TEMPERATURE_ONLY)
        )

        # An unset Prompty max_tokens is dumped as None, not left out.
        dumped = client.prompty.model.parameters.model_dump()
        assert "max_tokens" in dumped and dumped["max_tokens"] is None

        client.generate("hi", stream=True)
        assert create.call_args.kwargs.get("max_tokens") == default
