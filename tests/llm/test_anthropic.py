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

import json
import os
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Iterable
from unittest.mock import MagicMock, patch

import httpx
import pytest
from anthropic import Timeout

from dapr_agents.llm.anthropic.chat import AnthropicChatClient
from dapr_agents.llm.anthropic.client import (
    DEFAULT_TIMEOUT_SECONDS,
    AnthropicClientBase,
)
from dapr_agents.types.agent import ToolChoice
from dapr_agents.types.exceptions import StructureError
from dapr_agents.types.message import (
    AssistantMessage,
    LLMChatResponse,
    LLMChatResponseChunk,
    ToolCall,
    UserMessage,
)
from tests.llm.streaming_test_harness import StreamingComplianceHarness


def _stream_cm(events: Iterable):
    """Wrap an event iterable so it behaves like the SDK's `Stream` context manager."""
    return nullcontext(iter(events))


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------


@patch("dapr_agents.llm.anthropic.client.Anthropic")
def test_anthropic_client_initialization(mock_anthropic_class):
    """Defaults + ANTHROPIC_MODEL/API_KEY/BASE_URL env fallbacks."""
    mock_anthropic_class.return_value = MagicMock()

    client = AnthropicChatClient(api_key="fake-key")
    assert client.model == "claude-sonnet-4-6"
    assert client.provider == "anthropic"

    env = {
        "ANTHROPIC_MODEL": "claude-opus-4-5",
        "ANTHROPIC_API_KEY": "env-secret",
        "ANTHROPIC_BASE_URL": "https://proxy.example/v1",
    }
    with patch.dict(os.environ, env, clear=False):
        client_env = AnthropicChatClient()
        assert client_env.model == "claude-opus-4-5"
        assert client_env.config.api_key == "env-secret"
        assert client_env.config.base_url == "https://proxy.example/v1"


# ---------------------------------------------------------------------------
# Timeout configuration
# ---------------------------------------------------------------------------


def test_anthropic_configure_timeout_numeric():
    """Numeric timeouts are converted to float."""
    assert (
        AnthropicClientBase._configure_timeout(DEFAULT_TIMEOUT_SECONDS)
        == DEFAULT_TIMEOUT_SECONDS
    )
    assert AnthropicClientBase._configure_timeout(30.5) == 30.5
    assert isinstance(
        AnthropicClientBase._configure_timeout(DEFAULT_TIMEOUT_SECONDS), float
    )
    assert AnthropicClientBase._configure_timeout(0) == 0.0
    # String numeric timeouts
    assert AnthropicClientBase._configure_timeout("45") == 45.0
    assert AnthropicClientBase._configure_timeout("60.5") == 60.5


def test_anthropic_configure_timeout_none():
    """None timeout is preserved as None."""
    assert AnthropicClientBase._configure_timeout(None) is None


def test_anthropic_configure_timeout_dict():
    """Dict timeouts are converted to SDK Timeout instances."""
    t1 = AnthropicClientBase._configure_timeout({"timeout": 45.0})
    assert isinstance(t1, Timeout)

    t2 = AnthropicClientBase._configure_timeout(
        {"connect": 5.0, "read": 10.0, "write": 15.0, "pool": 20.0}
    )
    assert isinstance(t2, Timeout)
    assert t2.connect == 5.0
    assert t2.read == 10.0

    # 'total' key aliases to 'timeout'
    t3 = AnthropicClientBase._configure_timeout({"total": 60.0})
    assert isinstance(t3, Timeout)

    # Partial dicts fall back to default timeout for unspecified dimensions
    t4 = AnthropicClientBase._configure_timeout({"connect": 5.0})
    assert isinstance(t4, Timeout)
    assert t4.connect == 5.0
    assert t4.read == DEFAULT_TIMEOUT_SECONDS

    t5 = AnthropicClientBase._configure_timeout({"connect": 5.0, "read": 30.0})
    assert isinstance(t5, Timeout)
    assert t5.connect == 5.0
    assert t5.read == 30.0
    assert t5.write == DEFAULT_TIMEOUT_SECONDS

    t6 = AnthropicClientBase._configure_timeout({"connect": "5.0", "read": "30.0"})
    assert isinstance(t6, Timeout)
    assert t6.connect == 5.0
    assert t6.read == 30.0

    # Empty dict falls back to DEFAULT_TIMEOUT_SECONDS across all dimensions
    t_empty = AnthropicClientBase._configure_timeout({})
    assert isinstance(t_empty, Timeout)
    assert t_empty.connect == DEFAULT_TIMEOUT_SECONDS
    assert t_empty.read == DEFAULT_TIMEOUT_SECONDS
    assert t_empty.write == DEFAULT_TIMEOUT_SECONDS
    assert t_empty.pool == DEFAULT_TIMEOUT_SECONDS

    # Conflicting total and timeout raises ValueError
    with pytest.raises(ValueError, match="Cannot specify both 'total' and 'timeout'"):
        AnthropicClientBase._configure_timeout({"total": 60.0, "timeout": 45.0})


def test_anthropic_configure_timeout_sdk_timeout():
    """SDK Timeout instances are returned unchanged."""
    orig = Timeout(60.0)
    res = AnthropicClientBase._configure_timeout(orig)
    assert res is orig


def test_anthropic_configure_timeout_httpx_timeout_conversion():
    """httpx.Timeout instances are converted to SDK Timeout."""
    ht = httpx.Timeout(connect=2.0, read=4.0, write=6.0, pool=8.0)
    res = AnthropicClientBase._configure_timeout(ht)
    assert isinstance(res, Timeout)
    assert res.connect == 2.0
    assert res.read == 4.0
    assert res.write == 6.0
    assert res.pool == 8.0

    ht_none = httpx.Timeout(None)
    res_none = AnthropicClientBase._configure_timeout(ht_none)
    assert isinstance(res_none, Timeout)
    assert res_none.connect is None
    assert res_none.read is None
    assert res_none.write is None
    assert res_none.pool is None

    ht_scalar = httpx.Timeout(10.0)
    res_scalar = AnthropicClientBase._configure_timeout(ht_scalar)
    assert isinstance(res_scalar, Timeout)
    assert res_scalar.connect == 10.0
    assert res_scalar.read == 10.0
    assert res_scalar.write == 10.0
    assert res_scalar.pool == 10.0


def test_anthropic_configure_timeout_invalid():
    """Invalid timeout values raise ValueError."""
    with pytest.raises(ValueError, match="booleans are not valid timeouts"):
        AnthropicClientBase._configure_timeout(True)

    with pytest.raises(ValueError, match="booleans are not valid timeouts"):
        AnthropicClientBase._configure_timeout(False)

    with pytest.raises(ValueError, match="booleans are not valid timeouts"):
        AnthropicClientBase._configure_timeout({"connect": True})

    with pytest.raises(ValueError, match="cannot be negative"):
        AnthropicClientBase._configure_timeout(-5)

    with pytest.raises(ValueError, match="cannot be negative"):
        AnthropicClientBase._configure_timeout("-10")

    with pytest.raises(ValueError, match="cannot be negative"):
        AnthropicClientBase._configure_timeout({"timeout": -1.0})

    with pytest.raises(ValueError, match="cannot be negative"):
        AnthropicClientBase._configure_timeout({"connect": "-5.0"})

    with pytest.raises(ValueError, match="Invalid timeout configuration"):
        AnthropicClientBase._configure_timeout("invalid")

    with pytest.raises(ValueError, match="Invalid timeout configuration"):
        AnthropicClientBase._configure_timeout([10])


@patch("dapr_agents.llm.anthropic.client.Anthropic")
def test_anthropic_client_timeout_forwarded(mock_anthropic_class):
    """Timeout configuration is properly passed to Anthropic SDK constructor."""
    mock_anthropic_class.return_value = MagicMock()

    # Default timeout is float DEFAULT_TIMEOUT_SECONDS, not httpx.Timeout
    AnthropicChatClient(api_key="fake-key")
    call_kwargs = mock_anthropic_class.call_args.kwargs
    assert call_kwargs["timeout"] == DEFAULT_TIMEOUT_SECONDS
    assert isinstance(call_kwargs["timeout"], float)

    # None timeout
    AnthropicChatClient(api_key="fake-key", timeout=None)
    call_kwargs = mock_anthropic_class.call_args.kwargs
    assert call_kwargs["timeout"] is None

    # Custom float timeout
    AnthropicChatClient(api_key="fake-key", timeout=30)
    call_kwargs = mock_anthropic_class.call_args.kwargs
    assert call_kwargs["timeout"] == 30.0

    # Custom dict timeout
    AnthropicChatClient(api_key="fake-key", timeout={"timeout": 60.0})
    call_kwargs = mock_anthropic_class.call_args.kwargs
    assert isinstance(call_kwargs["timeout"], Timeout)

    # Custom partial dict timeout
    AnthropicChatClient(api_key="fake-key", timeout={"connect": 10.0})
    call_kwargs = mock_anthropic_class.call_args.kwargs
    assert isinstance(call_kwargs["timeout"], Timeout)

    # Custom SDK Timeout
    sdk_t = Timeout(90.0)
    AnthropicChatClient(api_key="fake-key", timeout=sdk_t)
    call_kwargs = mock_anthropic_class.call_args.kwargs
    assert call_kwargs["timeout"] is sdk_t

    # httpx.Timeout forwarded as converted SDK Timeout
    ht = httpx.Timeout(40.0)
    AnthropicChatClient(api_key="fake-key", timeout=ht)
    call_kwargs = mock_anthropic_class.call_args.kwargs
    assert isinstance(call_kwargs["timeout"], Timeout)


@patch("dapr_agents.llm.anthropic.client.Anthropic")
def test_anthropic_from_prompty_custom_timeout(mock_anthropic_class):
    """from_prompty forwards custom timeout correctly."""
    mock_anthropic_class.return_value = MagicMock()
    prompty_yaml = """---
name: Prompty Timeout Test
model:
  api: chat
  configuration:
    type: anthropic
    name: claude-3-haiku-20240307
  parameters:
    max_tokens: 100
---
system:
Test
"""
    # Test default timeout
    client_default = AnthropicChatClient.from_prompty(prompty_yaml)
    assert client_default.timeout == DEFAULT_TIMEOUT_SECONDS

    # Test float timeout
    client = AnthropicChatClient.from_prompty(prompty_yaml, timeout=45.0)
    assert client.timeout == 45.0

    # Test None timeout
    client_none = AnthropicChatClient.from_prompty(prompty_yaml, timeout=None)
    assert client_none.timeout is None

    # Test Timeout instance
    sdk_t = Timeout(120.0)
    client_sdk = AnthropicChatClient.from_prompty(prompty_yaml, timeout=sdk_t)
    assert client_sdk.timeout is sdk_t


def test_anthropic_real_client_initialization_timeout():
    """Un-mocked AnthropicChatClient initializes real SDK client with float timeout."""
    client = AnthropicChatClient(api_key="fake-key")
    assert client.client.timeout == DEFAULT_TIMEOUT_SECONDS
    assert isinstance(client.client.timeout, (int, float))

    # Float timeout
    client_custom = AnthropicChatClient(api_key="fake-key", timeout=30.0)
    assert client_custom.client.timeout == 30.0

    # None timeout
    client_none = AnthropicChatClient(api_key="fake-key", timeout=None)
    assert client_none.client.timeout is None

    # Partial dict timeout
    client_dict = AnthropicChatClient(api_key="fake-key", timeout={"connect": 2.0})
    assert isinstance(client_dict.client.timeout, Timeout)
    assert client_dict.client.timeout.connect == 2.0

    # httpx.Timeout
    client_httpx = AnthropicChatClient(api_key="fake-key", timeout=httpx.Timeout(25.0))
    assert isinstance(client_httpx.client.timeout, Timeout)


# ---------------------------------------------------------------------------
# generate(): one-shot
# ---------------------------------------------------------------------------


def _fake_anthropic_response(text: str = "Hello from Claude", tool_use=None):
    blocks = [SimpleNamespace(type="text", text=text)]
    if tool_use:
        blocks.append(
            SimpleNamespace(
                type="tool_use",
                id=tool_use["id"],
                name=tool_use["name"],
                input=tool_use["input"],
            )
        )
    return SimpleNamespace(
        id="msg_test",
        model="claude-opus-4-5",
        content=blocks,
        stop_reason="end_turn",
        stop_sequence=None,
        usage=SimpleNamespace(
            model_dump=lambda: {"input_tokens": 7, "output_tokens": 3}
        ),
    )


@patch("dapr_agents.llm.anthropic.client.Anthropic")
def test_anthropic_generate_basic(mock_anthropic_class):
    """generate() returns an LLMChatResponse with the assistant content."""
    sdk = MagicMock()
    sdk.messages.create.return_value = _fake_anthropic_response("Hello from Claude")
    mock_anthropic_class.return_value = sdk

    client = AnthropicChatClient(api_key="fake-key")
    resp = client.generate("Say hello")

    assert isinstance(resp, LLMChatResponse)
    msg = resp.get_message()
    assert isinstance(msg, AssistantMessage)
    assert msg.content == "Hello from Claude"
    assert resp.metadata["usage"] == {"input_tokens": 7, "output_tokens": 3}
    assert resp.metadata["stop_reason"] == "end_turn"
    sdk.messages.create.assert_called_once()

    # Default model + max_tokens and the user message both made it into the request.
    kwargs = sdk.messages.create.call_args.kwargs
    assert kwargs["model"] == "claude-sonnet-4-6"
    assert kwargs["max_tokens"] == 4096
    assert kwargs["messages"] == [{"role": "user", "content": "Say hello"}]
    assert "system" not in kwargs


@patch("dapr_agents.llm.anthropic.client.Anthropic")
def test_anthropic_generate_extracts_system(mock_anthropic_class):
    """system messages are pulled into the top-level `system` param."""
    sdk = MagicMock()
    sdk.messages.create.return_value = _fake_anthropic_response("OK")
    mock_anthropic_class.return_value = sdk

    client = AnthropicChatClient(api_key="fake-key")
    client.generate(
        messages=[
            {"role": "system", "content": "you are terse"},
            {"role": "system", "content": "answer in haiku"},
            UserMessage("hi"),
        ]
    )

    kwargs = sdk.messages.create.call_args.kwargs
    assert kwargs["system"] == "you are terse\n\nanswer in haiku"
    assert kwargs["messages"] == [{"role": "user", "content": "hi"}]


@patch("dapr_agents.llm.anthropic.client.Anthropic")
def test_anthropic_generate_preserves_structured_system_blocks(mock_anthropic_class):
    """List-of-blocks system content (with cache_control) flows through verbatim."""
    sdk = MagicMock()
    sdk.messages.create.return_value = _fake_anthropic_response("ok")
    mock_anthropic_class.return_value = sdk

    cached_block = {
        "type": "text",
        "text": "long cached system prompt",
        "cache_control": {"type": "ephemeral"},
    }
    client = AnthropicChatClient(api_key="fake-key")
    client.generate(
        messages=[
            {"role": "system", "content": [cached_block]},
            UserMessage("hi"),
        ]
    )

    kwargs = sdk.messages.create.call_args.kwargs
    assert kwargs["system"] == [cached_block]


@patch("dapr_agents.llm.anthropic.client.Anthropic")
def test_anthropic_generate_mixed_system_promotes_to_blocks(mock_anthropic_class):
    """Mixing a plain-string system with a structured one yields a block list,
    so cache markers from the structured message aren't lost to stringification."""
    sdk = MagicMock()
    sdk.messages.create.return_value = _fake_anthropic_response("ok")
    mock_anthropic_class.return_value = sdk

    cached_block = {
        "type": "text",
        "text": "cached",
        "cache_control": {"type": "ephemeral"},
    }
    client = AnthropicChatClient(api_key="fake-key")
    client.generate(
        messages=[
            {"role": "system", "content": "preamble"},
            {"role": "system", "content": [cached_block]},
            UserMessage("hi"),
        ]
    )

    kwargs = sdk.messages.create.call_args.kwargs
    assert kwargs["system"] == [
        {"type": "text", "text": "preamble"},
        cached_block,
    ]


@patch("dapr_agents.llm.anthropic.client.Anthropic")
def test_anthropic_generate_tool_use_response(mock_anthropic_class):
    """tool_use content blocks are surfaced as ToolCall on the assistant message."""
    sdk = MagicMock()
    sdk.messages.create.return_value = _fake_anthropic_response(
        text="",
        tool_use={"id": "tu_1", "name": "lookup", "input": {"q": "weather"}},
    )
    mock_anthropic_class.return_value = sdk

    client = AnthropicChatClient(api_key="fake-key")
    resp = client.generate("ask")

    msg = resp.get_message()
    calls = msg.get_tool_calls()
    assert calls and len(calls) == 1
    tc = calls[0]
    assert isinstance(tc, ToolCall)
    assert tc.id == "tu_1"
    assert tc.function.name == "lookup"
    assert json.loads(tc.function.arguments) == {"q": "weather"}


@patch("dapr_agents.llm.anthropic.client.Anthropic")
def test_anthropic_generate_translates_tool_messages(mock_anthropic_class):
    """OpenAI-style tool messages convert to Anthropic tool_result blocks."""
    sdk = MagicMock()
    sdk.messages.create.return_value = _fake_anthropic_response("done")
    mock_anthropic_class.return_value = sdk

    client = AnthropicChatClient(api_key="fake-key")
    client.generate(
        messages=[
            {"role": "user", "content": "what's the weather?"},
            {
                "role": "assistant",
                "content": "let me check",
                "tool_calls": [
                    {
                        "id": "tu_1",
                        "type": "function",
                        "function": {
                            "name": "lookup",
                            "arguments": '{"q": "weather"}',
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "tu_1", "content": "sunny"},
        ]
    )

    msgs = sdk.messages.create.call_args.kwargs["messages"]
    # 3 turns: user, assistant-with-tool_use, user-with-tool_result
    assert len(msgs) == 3
    assert msgs[1]["role"] == "assistant"
    assert msgs[1]["content"][0] == {"type": "text", "text": "let me check"}
    assert msgs[1]["content"][1] == {
        "type": "tool_use",
        "id": "tu_1",
        "name": "lookup",
        "input": {"q": "weather"},
    }
    assert msgs[2]["role"] == "user"
    assert msgs[2]["content"][0] == {
        "type": "tool_result",
        "tool_use_id": "tu_1",
        "content": "sunny",
    }


@patch("dapr_agents.llm.anthropic.client.Anthropic")
def test_anthropic_generate_coalesces_parallel_tool_messages(mock_anthropic_class):
    """Consecutive tool messages from parallel tool calls coalesce into one user turn."""
    sdk = MagicMock()
    sdk.messages.create.return_value = _fake_anthropic_response("both done")
    mock_anthropic_class.return_value = sdk

    client = AnthropicChatClient(api_key="fake-key")
    client.generate(
        messages=[
            {"role": "user", "content": "check NYC and LA"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "tu_1",
                        "type": "function",
                        "function": {
                            "name": "lookup",
                            "arguments": '{"city": "NYC"}',
                        },
                    },
                    {
                        "id": "tu_2",
                        "type": "function",
                        "function": {
                            "name": "lookup",
                            "arguments": '{"city": "LA"}',
                        },
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "tu_1", "content": "70F"},
            {"role": "tool", "tool_call_id": "tu_2", "content": "80F"},
        ]
    )

    msgs = sdk.messages.create.call_args.kwargs["messages"]
    assert len(msgs) == 3
    assert msgs[1]["role"] == "assistant"
    assert [b["id"] for b in msgs[1]["content"]] == ["tu_1", "tu_2"]
    assert msgs[2] == {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "tu_1", "content": "70F"},
            {"type": "tool_result", "tool_use_id": "tu_2", "content": "80F"},
        ],
    }


@patch("dapr_agents.llm.anthropic.client.Anthropic")
def test_anthropic_rejects_assistant_tool_call_with_invalid_json_args(
    mock_anthropic_class,
):
    """An assistant `tool_calls[].arguments` that isn't valid JSON raises before the API call."""
    mock_anthropic_class.return_value = MagicMock()
    client = AnthropicChatClient(api_key="fake-key")
    with pytest.raises(ValueError, match="not valid JSON"):
        client.generate(
            messages=[
                {"role": "user", "content": "?"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "tu_1",
                            "type": "function",
                            "function": {
                                "name": "lookup",
                                "arguments": "{not json",
                            },
                        }
                    ],
                },
            ]
        )


@patch("dapr_agents.llm.anthropic.client.Anthropic")
def test_anthropic_generate_forwards_native_kwargs(mock_anthropic_class):
    """`thinking`, `top_k`, etc. flow straight through to messages.create."""
    sdk = MagicMock()
    sdk.messages.create.return_value = _fake_anthropic_response("ok")
    mock_anthropic_class.return_value = sdk

    client = AnthropicChatClient(api_key="fake-key")
    client.generate(
        "compute",
        thinking={"type": "enabled", "budget_tokens": 1024},
        top_k=40,
        max_tokens=2048,
    )

    kwargs = sdk.messages.create.call_args.kwargs
    assert kwargs["thinking"] == {"type": "enabled", "budget_tokens": 1024}
    assert kwargs["top_k"] == 40
    assert kwargs["max_tokens"] == 2048


@patch("dapr_agents.llm.anthropic.client.Anthropic")
def test_anthropic_generate_formats_tools_for_claude(mock_anthropic_class):
    """Tools are translated to Anthropic's `input_schema` shape."""
    sdk = MagicMock()
    sdk.messages.create.return_value = _fake_anthropic_response("ok")
    mock_anthropic_class.return_value = sdk

    client = AnthropicChatClient(api_key="fake-key")
    client.generate(
        "what is the weather?",
        tools=[
            {
                "name": "get_weather",
                "description": "Return the current weather.",
                "input_schema": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            }
        ],
    )

    tools = sdk.messages.create.call_args.kwargs["tools"]
    assert len(tools) == 1
    assert tools[0]["name"] == "get_weather"
    # Anthropic uses `input_schema`, not the OpenAI `parameters`/`function` wrapper.
    assert "input_schema" in tools[0]
    assert "function" not in tools[0]


# ---------------------------------------------------------------------------
# tool_choice normalization
# ---------------------------------------------------------------------------

_WEATHER_TOOL = {
    "name": "get_weather",
    "description": "Return the current weather.",
    "input_schema": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
}


# Anthropic's Messages API accepts only the types auto, any, tool and none.
# Every ToolChoice member must have an entry here, so a new member without an
# Anthropic equivalent fails the test below instead of reaching the API.
_ANTHROPIC_TOOL_CHOICE_TYPES = frozenset({"auto", "any", "tool", "none"})
_ANTHROPIC_TOOL_CHOICE: dict[ToolChoice, dict[str, str]] = {
    ToolChoice.AUTO: {"type": "auto"},
    ToolChoice.ANY: {"type": "any"},
    ToolChoice.REQUIRED: {"type": "any"},
    ToolChoice.NONE: {"type": "none"},
}


@pytest.mark.parametrize(
    "internal_value",
    [*ToolChoice, *(member.value for member in ToolChoice)],
    ids=repr,
)
@patch("dapr_agents.llm.anthropic.client.Anthropic")
def test_anthropic_generate_normalizes_string_tool_choice(
    mock_anthropic_class, internal_value
):
    """dapr-agents' internal bare-string `tool_choice` (as produced by the
    agent execution config, e.g. `"auto"`) must be translated into the
    object shape the Anthropic Messages API requires
    (`{"type": "auto"}`, etc.); a bare string is rejected by the API with
    `tool_choice: Input should be an object`. `"required"` has no Anthropic
    type of its own and is sent as its equivalent, `{"type": "any"}`.
    """
    expected = _ANTHROPIC_TOOL_CHOICE[ToolChoice(internal_value)]
    assert expected["type"] in _ANTHROPIC_TOOL_CHOICE_TYPES
    sdk = MagicMock()
    sdk.messages.create.return_value = _fake_anthropic_response("ok")
    mock_anthropic_class.return_value = sdk

    client = AnthropicChatClient(api_key="fake-key")
    client.generate(
        "what is the weather?",
        tools=[_WEATHER_TOOL],
        tool_choice=internal_value,
    )

    kwargs = sdk.messages.create.call_args.kwargs
    assert kwargs["tool_choice"] == expected


@patch("dapr_agents.llm.anthropic.client.Anthropic")
def test_anthropic_generate_passes_through_object_tool_choice(mock_anthropic_class):
    """A caller-supplied object-shaped `tool_choice` (e.g. forcing a specific
    tool) is left untouched."""
    sdk = MagicMock()
    sdk.messages.create.return_value = _fake_anthropic_response("ok")
    mock_anthropic_class.return_value = sdk

    client = AnthropicChatClient(api_key="fake-key")
    client.generate(
        "what is the weather?",
        tools=[_WEATHER_TOOL],
        tool_choice={"type": "tool", "name": "get_weather"},
    )

    kwargs = sdk.messages.create.call_args.kwargs
    assert kwargs["tool_choice"] == {"type": "tool", "name": "get_weather"}


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------


@patch("dapr_agents.llm.anthropic.client.Anthropic")
def test_anthropic_generate_streaming(mock_anthropic_class):
    """Streamed SSE events are translated into LLMChatResponseChunk objects."""
    events = [
        SimpleNamespace(
            type="message_start",
            message=SimpleNamespace(id="msg_s", model="claude-opus-4-5"),
        ),
        SimpleNamespace(
            type="content_block_start",
            index=0,
            content_block=SimpleNamespace(type="text"),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=0,
            delta=SimpleNamespace(type="text_delta", text="Hel"),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=0,
            delta=SimpleNamespace(type="text_delta", text="lo"),
        ),
        SimpleNamespace(
            type="message_delta",
            delta=SimpleNamespace(stop_reason="end_turn"),
            usage=SimpleNamespace(
                model_dump=lambda: {"input_tokens": 2, "output_tokens": 2}
            ),
        ),
    ]
    sdk = MagicMock()
    sdk.messages.create.return_value = _stream_cm(events)
    mock_anthropic_class.return_value = sdk

    client = AnthropicChatClient(api_key="fake-key")
    chunks = list(client.generate("hi", stream=True))

    StreamingComplianceHarness.assert_valid_stream_contract(chunks, "anthropic")
    StreamingComplianceHarness.assert_reconstructs_text(
        chunks, expected_text="Hello", expected_finish_reason="end_turn"
    )
    StreamingComplianceHarness.assert_snapshot_isolation(chunks)

    # metadata is enriched mid-stream from message_start + message_delta.usage
    last_meta = chunks[-1].metadata
    assert last_meta["id"] == "msg_s"
    assert last_meta["model"] == "claude-opus-4-5"
    assert last_meta["usage"] == {"input_tokens": 2, "output_tokens": 2}


@patch("dapr_agents.llm.anthropic.client.Anthropic")
def test_anthropic_generate_streaming_tool_use(mock_anthropic_class):
    """tool_use streaming: content_block_start carries id/name, input_json_delta
    streams the argument JSON, and the final message_delta surfaces stop_reason."""
    events = [
        SimpleNamespace(
            type="message_start",
            message=SimpleNamespace(id="msg_t", model="claude-opus-4-5"),
        ),
        SimpleNamespace(
            type="content_block_start",
            index=0,
            content_block=SimpleNamespace(type="tool_use", id="tu_1", name="lookup"),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=0,
            delta=SimpleNamespace(type="input_json_delta", partial_json='{"q":'),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=0,
            delta=SimpleNamespace(type="input_json_delta", partial_json=' "weather"}'),
        ),
        SimpleNamespace(
            type="message_delta",
            delta=SimpleNamespace(stop_reason="tool_use"),
            usage=SimpleNamespace(
                model_dump=lambda: {"input_tokens": 5, "output_tokens": 8}
            ),
        ),
    ]
    sdk = MagicMock()
    sdk.messages.create.return_value = _stream_cm(events)
    mock_anthropic_class.return_value = sdk

    client = AnthropicChatClient(api_key="fake-key")
    chunks = list(client.generate("ask", stream=True))

    StreamingComplianceHarness.assert_valid_stream_contract(chunks, "anthropic")
    StreamingComplianceHarness.assert_reconstructs_tool_calls(
        chunks,
        expected_tools=[{"name": "lookup", "arguments": {"q": "weather"}}],
        expected_finish_reason="tool_use",
    )
    StreamingComplianceHarness.assert_snapshot_isolation(chunks)

    # Initial chunk carries tool id and name
    first_tool_chunk = next(
        tc for c in chunks for tc in (c.result.tool_calls or []) if tc.id
    )
    assert first_tool_chunk.id == "tu_1"
    assert chunks[-1].metadata["usage"] == {"input_tokens": 5, "output_tokens": 8}


@patch("dapr_agents.llm.anthropic.client.Anthropic")
def test_anthropic_streaming_propagates_sdk_errors(mock_anthropic_class):
    """SDK errors raised on stream open propagate with their original type
    (no wrapping in ValueError)."""

    class FakeAnthropicError(RuntimeError):
        pass

    sdk = MagicMock()
    sdk.messages.create.side_effect = FakeAnthropicError("upstream 503")
    mock_anthropic_class.return_value = sdk

    client = AnthropicChatClient(api_key="fake-key")
    stream = client.generate("hi", stream=True)
    with pytest.raises(FakeAnthropicError, match="upstream 503"):
        list(stream)


@patch("dapr_agents.llm.anthropic.client.Anthropic")
def test_anthropic_non_streaming_propagates_sdk_errors(mock_anthropic_class):
    """Non-stream path also surfaces the original exception type."""

    class FakeAnthropicError(RuntimeError):
        pass

    sdk = MagicMock()
    sdk.messages.create.side_effect = FakeAnthropicError("upstream 503")
    mock_anthropic_class.return_value = sdk

    client = AnthropicChatClient(api_key="fake-key")
    with pytest.raises(FakeAnthropicError, match="upstream 503"):
        client.generate("hi")


# ---------------------------------------------------------------------------
# Structured outputs
# ---------------------------------------------------------------------------


@patch("dapr_agents.llm.anthropic.client.Anthropic")
def test_anthropic_response_format_function_call(mock_anthropic_class):
    """structured_mode='function_call' forces a single tool and parses tool_use.input back."""
    from pydantic import BaseModel

    class Out(BaseModel):
        answer: str

    sdk = MagicMock()
    sdk.messages.create.return_value = SimpleNamespace(
        id="msg_struct",
        model="claude-opus-4-5",
        content=[
            SimpleNamespace(
                type="tool_use",
                id="tu_struct",
                name="Out",
                input={"answer": "42"},
            ),
        ],
        stop_reason="tool_use",
        stop_sequence=None,
        usage=SimpleNamespace(
            model_dump=lambda: {"input_tokens": 1, "output_tokens": 1}
        ),
    )
    mock_anthropic_class.return_value = sdk

    client = AnthropicChatClient(api_key="fake-key")
    result = client.generate(
        "the meaning?", response_format=Out, structured_mode="function_call"
    )

    assert isinstance(result, Out)
    assert result.answer == "42"

    kwargs = sdk.messages.create.call_args.kwargs
    assert kwargs["tool_choice"] == {"type": "tool", "name": "Out"}
    tool_names = [t.get("name") for t in kwargs["tools"]]
    assert "Out" in tool_names
    assert "output_config" not in kwargs


@patch("dapr_agents.llm.anthropic.client.Anthropic")
def test_anthropic_response_format_json_native(mock_anthropic_class):
    """structured_mode='json' (default) uses Anthropic's native output_config and
    parses the JSON text block back into the Pydantic model."""
    from pydantic import BaseModel

    class Out(BaseModel):
        answer: str
        confidence: float

    sdk = MagicMock()
    sdk.messages.create.return_value = SimpleNamespace(
        id="msg_json",
        model="claude-opus-4-7",
        content=[
            SimpleNamespace(
                type="text",
                text='{"answer": "42", "confidence": 0.99}',
            ),
        ],
        stop_reason="end_turn",
        stop_sequence=None,
        usage=SimpleNamespace(
            model_dump=lambda: {"input_tokens": 1, "output_tokens": 1}
        ),
    )
    mock_anthropic_class.return_value = sdk

    client = AnthropicChatClient(api_key="fake-key")
    # No structured_mode kwarg — exercises the default.
    result = client.generate("the meaning?", response_format=Out)

    assert isinstance(result, Out)
    assert result.answer == "42"
    assert result.confidence == 0.99

    kwargs = sdk.messages.create.call_args.kwargs
    assert "tool_choice" not in kwargs  # native path, not the tool-call fallback
    output_format = kwargs["output_config"]["format"]
    assert output_format["type"] == "json_schema"
    schema = output_format["schema"]
    assert schema["type"] == "object"
    assert schema["additionalProperties"] is False
    assert set(schema["properties"]) == {"answer", "confidence"}
    assert set(schema["required"]) == {"answer", "confidence"}


@patch("dapr_agents.llm.anthropic.client.Anthropic")
def test_anthropic_function_call_preserves_user_tools(mock_anthropic_class):
    """function_call structured mode appends the structured tool alongside user-provided
    tools and forces tool_choice to the structured one."""
    from pydantic import BaseModel

    class Out(BaseModel):
        answer: str

    sdk = MagicMock()
    sdk.messages.create.return_value = SimpleNamespace(
        id="msg_x",
        model="claude-opus-4-5",
        content=[
            SimpleNamespace(
                type="tool_use", id="tu_x", name="Out", input={"answer": "42"}
            ),
        ],
        stop_reason="tool_use",
        stop_sequence=None,
        usage=SimpleNamespace(
            model_dump=lambda: {"input_tokens": 1, "output_tokens": 1}
        ),
    )
    mock_anthropic_class.return_value = sdk

    user_tool = {
        "name": "get_weather",
        "description": "Return the current weather.",
        "input_schema": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    }
    client = AnthropicChatClient(api_key="fake-key")
    client.generate(
        "?", tools=[user_tool], response_format=Out, structured_mode="function_call"
    )

    kwargs = sdk.messages.create.call_args.kwargs
    tool_names = [t["name"] for t in kwargs["tools"]]
    assert tool_names == ["get_weather", "Out"]
    assert kwargs["tool_choice"] == {"type": "tool", "name": "Out"}


@pytest.mark.parametrize(
    "structured_mode, content, match",
    [
        (
            "function_call",
            [SimpleNamespace(type="text", text="I refuse")],
            "No tool_calls found",
        ),
        ("json", [], "No content found"),
    ],
    ids=["function_call-missing-tool_use", "json-missing-text-block"],
)
@patch("dapr_agents.llm.anthropic.client.Anthropic")
def test_anthropic_structured_parse_raises_when_block_missing(
    mock_anthropic_class, structured_mode, content, match
):
    """Each structured-output mode raises a clear error when the expected block is absent."""
    from pydantic import BaseModel

    class Out(BaseModel):
        answer: str

    sdk = MagicMock()
    sdk.messages.create.return_value = SimpleNamespace(
        id="m",
        model="claude-opus-4-5",
        content=content,
        stop_reason="end_turn",
        stop_sequence=None,
        usage=SimpleNamespace(
            model_dump=lambda: {"input_tokens": 1, "output_tokens": 1}
        ),
    )
    mock_anthropic_class.return_value = sdk

    client = AnthropicChatClient(api_key="fake-key")
    with pytest.raises(StructureError, match=match):
        client.generate("?", response_format=Out, structured_mode=structured_mode)


@patch("dapr_agents.llm.anthropic.client.Anthropic")
def test_anthropic_response_format_list_of_model(mock_anthropic_class):
    """response_format=list[Item] wraps into `IterableItem` and parses the JSON into it."""
    from pydantic import BaseModel

    class Item(BaseModel):
        n: int

    sdk = MagicMock()
    sdk.messages.create.return_value = SimpleNamespace(
        id="m",
        model="claude-opus-4-7",
        content=[
            SimpleNamespace(type="text", text='{"objects": [{"n": 1}, {"n": 2}]}'),
        ],
        stop_reason="end_turn",
        stop_sequence=None,
        usage=SimpleNamespace(
            model_dump=lambda: {"input_tokens": 1, "output_tokens": 1}
        ),
    )
    mock_anthropic_class.return_value = sdk

    client = AnthropicChatClient(api_key="fake-key")
    result = client.generate("?", response_format=list[Item])

    assert type(result).__name__ == "IterableItem"
    items = result.objects
    assert [it.n for it in items] == [1, 2]
    assert all(isinstance(it, Item) for it in items)

    schema = sdk.messages.create.call_args.kwargs["output_config"]["format"]["schema"]
    assert "objects" in schema["properties"]


@patch("dapr_agents.llm.anthropic.client.Anthropic")
def test_anthropic_response_format_rejects_unknown_mode(mock_anthropic_class):
    """structured_mode must be one of the two supported values."""
    from pydantic import BaseModel

    mock_anthropic_class.return_value = MagicMock()
    client = AnthropicChatClient(api_key="fake-key")

    class Out(BaseModel):
        answer: str

    with pytest.raises(ValueError, match="structured_mode"):
        client.generate("hi", response_format=Out, structured_mode="grammar")


@patch("dapr_agents.llm.anthropic.client.Anthropic")
def test_anthropic_json_mode_blocked_for_unsupported_model(mock_anthropic_class):
    """structured_mode='json' raises when the SDK reports structured_outputs unsupported."""
    from pydantic import BaseModel

    sdk = MagicMock()
    sdk.models.retrieve.return_value = SimpleNamespace(
        capabilities=SimpleNamespace(
            structured_outputs=SimpleNamespace(supported=False),
        ),
    )
    mock_anthropic_class.return_value = sdk

    client = AnthropicChatClient(api_key="fake-key", model="claude-3-opus-20240229")

    class Out(BaseModel):
        answer: str

    with pytest.raises(ValueError, match="function_call"):
        client.generate("hi", response_format=Out)

    sdk.messages.create.assert_not_called()


@patch("dapr_agents.llm.anthropic.client.Anthropic")
def test_anthropic_json_mode_allows_function_call_on_unsupported_model(
    mock_anthropic_class,
):
    """The gate only blocks json mode; function_call mode goes through regardless."""
    from pydantic import BaseModel

    sdk = MagicMock()
    sdk.models.retrieve.return_value = SimpleNamespace(
        capabilities=SimpleNamespace(
            structured_outputs=SimpleNamespace(supported=False),
        ),
    )
    sdk.messages.create.return_value = SimpleNamespace(
        id="msg_x",
        model="claude-3-opus-20240229",
        content=[
            SimpleNamespace(
                type="tool_use", id="tu_x", name="Out", input={"answer": "42"}
            ),
        ],
        stop_reason="tool_use",
        stop_sequence=None,
        usage=SimpleNamespace(
            model_dump=lambda: {"input_tokens": 1, "output_tokens": 1}
        ),
    )
    mock_anthropic_class.return_value = sdk

    client = AnthropicChatClient(api_key="fake-key", model="claude-3-opus-20240229")

    class Out(BaseModel):
        answer: str

    result = client.generate("hi", response_format=Out, structured_mode="function_call")
    assert isinstance(result, Out)
    sdk.models.retrieve.assert_not_called()


@patch("dapr_agents.llm.anthropic.client.Anthropic")
def test_anthropic_json_mode_fails_open_on_sdk_error(mock_anthropic_class):
    """If the capability lookup raises, we log and let the request through."""
    from pydantic import BaseModel

    sdk = MagicMock()
    sdk.models.retrieve.side_effect = RuntimeError("network down")
    sdk.messages.create.return_value = SimpleNamespace(
        id="msg_j",
        model="claude-some-future-1",
        content=[SimpleNamespace(type="text", text='{"answer": "ok"}')],
        stop_reason="end_turn",
        stop_sequence=None,
        usage=SimpleNamespace(
            model_dump=lambda: {"input_tokens": 1, "output_tokens": 1}
        ),
    )
    mock_anthropic_class.return_value = sdk

    client = AnthropicChatClient(api_key="fake-key", model="claude-some-future-1")

    class Out(BaseModel):
        answer: str

    result = client.generate("hi", response_format=Out)
    assert isinstance(result, Out)
    assert result.answer == "ok"
    sdk.messages.create.assert_called_once()


@patch("dapr_agents.llm.anthropic.client.Anthropic")
def test_anthropic_json_mode_caches_capability_lookup(mock_anthropic_class):
    """Repeat generate() calls with the same client+model only hit models.retrieve once."""
    from pydantic import BaseModel

    sdk = MagicMock()
    sdk.models.retrieve.return_value = SimpleNamespace(
        capabilities=SimpleNamespace(
            structured_outputs=SimpleNamespace(supported=True),
        ),
    )
    sdk.messages.create.return_value = SimpleNamespace(
        id="msg_c",
        model="claude-sonnet-4-6",
        content=[SimpleNamespace(type="text", text='{"answer": "ok"}')],
        stop_reason="end_turn",
        stop_sequence=None,
        usage=SimpleNamespace(
            model_dump=lambda: {"input_tokens": 1, "output_tokens": 1}
        ),
    )
    mock_anthropic_class.return_value = sdk

    client = AnthropicChatClient(api_key="fake-key", model="claude-sonnet-4-6")

    class Out(BaseModel):
        answer: str

    client.generate("hi", response_format=Out)
    client.generate("hi again", response_format=Out)

    assert sdk.models.retrieve.call_count == 1


@patch("dapr_agents.llm.anthropic.client.Anthropic")
def test_anthropic_from_prompty(mock_anthropic_class):
    """from_prompty loads model/config/parameters from an Anthropic Prompty source."""
    mock_anthropic_class.return_value = MagicMock()
    prompty_content = """---
name: Anthropic Test
model:
  api: chat
  configuration:
    type: anthropic
    name: claude-opus-4-5
    base_url: https://api.anthropic.com
    api_key: dummy_key
  parameters:
    temperature: 0.5
    max_tokens: 256
    top_k: 40
---
system:
You are a helpful assistant.
"""
    client = AnthropicChatClient.from_prompty(prompty_content)

    assert client.model == "claude-opus-4-5"
    assert client.api_key == "dummy_key"
    assert client.base_url == "https://api.anthropic.com"

    assert client.prompty is not None
    assert client.prompty.model.parameters.temperature == 0.5
    assert client.prompty.model.parameters.max_tokens == 256
    assert client.prompty.model.parameters.top_k == 40


PROMPTY_MISSING_MODEL_NAME = """---
name: Missing Model
model:
  api: chat
  configuration:
    type: anthropic
    api_key: dummy
  parameters:
    temperature: 0.5
---
system: hi
"""

PROMPTY_WRONG_PROVIDER_TYPE = """---
name: Wrong Provider
model:
  api: chat
  configuration:
    type: openai
    name: gpt-4o
    api_key: dummy
  parameters:
    temperature: 0.5
---
system: hi
"""


@pytest.mark.parametrize(
    "prompty_yaml, match",
    [
        (PROMPTY_MISSING_MODEL_NAME, "must specify a model name"),
        (
            PROMPTY_WRONG_PROVIDER_TYPE,
            "Expected Prompty model configuration type to be 'anthropic'",
        ),
    ],
    ids=["missing-model-name", "wrong-provider-type"],
)
@patch("dapr_agents.llm.anthropic.client.Anthropic")
def test_anthropic_from_prompty_rejects_bad_config(
    mock_anthropic_class, prompty_yaml, match
):
    """from_prompty rejects Prompty configs with missing model name or wrong provider."""
    mock_anthropic_class.return_value = MagicMock()
    with pytest.raises(ValueError, match=match):
        AnthropicChatClient.from_prompty(prompty_yaml)


@patch("dapr_agents.llm.anthropic.client.Anthropic")
def test_anthropic_generate_merges_prompty_parameters(mock_anthropic_class):
    """Prompty-declared parameters flow into messages.create as defaults."""
    sdk = MagicMock()
    sdk.messages.create.return_value = _fake_anthropic_response("ok")
    mock_anthropic_class.return_value = sdk

    prompty_content = """---
name: Anthropic Test
model:
  api: chat
  configuration:
    type: anthropic
    name: claude-opus-4-5
    api_key: dummy_key
  parameters:
    temperature: 0.3
    max_tokens: 128
    top_k: 40
---
system:
be terse

user:
{{question}}
"""
    client = AnthropicChatClient.from_prompty(prompty_content)
    client.generate(messages=[UserMessage("hi")])

    kwargs = sdk.messages.create.call_args.kwargs
    assert kwargs["temperature"] == 0.3
    assert kwargs["max_tokens"] == 128
    assert kwargs["top_k"] == 40
    # Explicit call kwargs override Prompty defaults.
    sdk.messages.create.reset_mock()
    client.generate(messages=[UserMessage("hi")], temperature=0.9)
    assert sdk.messages.create.call_args.kwargs["temperature"] == 0.9


@patch("dapr_agents.llm.anthropic.client.Anthropic")
def test_anthropic_generate_requires_messages_or_input_data(mock_anthropic_class):
    mock_anthropic_class.return_value = MagicMock()
    client = AnthropicChatClient(api_key="fake-key")
    with pytest.raises(ValueError, match="Either messages or input_data"):
        client.generate()


# ---------------------------------------------------------------------------
# Feature Parity Tests (#732)
# ---------------------------------------------------------------------------


def test_anthropic_tool_formatting_aliases():
    """format_type='anthropic' is accepted as an alias for 'claude' across tool formatting utilities."""
    from pydantic import BaseModel
    from dapr_agents.tool import AgentTool
    from dapr_agents.tool.utils.function_calling import (
        to_function_call_definition,
        validate_and_format_tool,
    )
    from dapr_agents.tool.utils.tool import ToolHelper

    class DummyArgs(BaseModel):
        query: str

    definition = to_function_call_definition(
        name="search",
        description="Search docs",
        args_schema=DummyArgs,
        format_type="anthropic",
    )
    assert definition["name"] == "search"
    assert definition["description"] == "Search docs"
    assert "input_schema" in definition

    raw_tool = {
        "name": "search",
        "description": "Search docs",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    }
    validated = validate_and_format_tool(raw_tool, tool_format="anthropic")
    assert validated["name"] == "search"
    assert "input_schema" in validated

    def dummy_func(q: str) -> str:
        """Search tool."""
        return q

    tool = AgentTool.from_func(dummy_func)
    formatted = ToolHelper.format_tool(tool, tool_format="anthropic")
    assert formatted["name"] == "dummy_func"
    assert "input_schema" in formatted


def test_anthropic_stream_handler_integration():
    """StreamHandler.process_stream handles llm_provider='anthropic' and fires on_chunk."""
    from dapr_agents.llm.utils.stream import StreamHandler

    events = [
        SimpleNamespace(
            type="message_start",
            message=SimpleNamespace(id="msg_sh", model="claude-sonnet-4-6"),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=0,
            delta=SimpleNamespace(type="text_delta", text="Hello"),
        ),
        SimpleNamespace(
            type="message_delta",
            delta=SimpleNamespace(stop_reason="end_turn"),
            usage=SimpleNamespace(
                model_dump=lambda: {"input_tokens": 1, "output_tokens": 1}
            ),
        ),
    ]

    chunks = StreamingComplianceHarness.assert_on_chunk_callback_lifecycle(
        lambda on_chunk: StreamHandler.process_stream(
            stream=events,
            llm_provider="anthropic",
            on_chunk=on_chunk,
        )
    )

    StreamingComplianceHarness.assert_valid_stream_contract(chunks, "anthropic")
    StreamingComplianceHarness.assert_reconstructs_text(
        chunks, expected_text="Hello", expected_finish_reason="end_turn"
    )
    StreamingComplianceHarness.assert_snapshot_isolation(chunks)


@patch("dapr_agents.llm.anthropic.client.Anthropic")
def test_anthropic_response_handler_integration(mock_anthropic_class):
    """ResponseHandler.process_response normalizes Anthropic responses for both raw and structured modes."""
    from pydantic import BaseModel
    from dapr_agents.llm.utils.response import ResponseHandler

    class ResultModel(BaseModel):
        count: int

    fake_raw = _fake_anthropic_response("raw text")
    resp = ResponseHandler.process_response(fake_raw, llm_provider="anthropic")
    assert isinstance(resp, LLMChatResponse)
    assert resp.get_message().content == "raw text"

    fake_structured = SimpleNamespace(
        id="msg_struct",
        model="claude-opus-4-7",
        content=[
            SimpleNamespace(type="text", text='{"count": 42}'),
        ],
        stop_reason="end_turn",
        stop_sequence=None,
        usage=SimpleNamespace(
            model_dump=lambda: {"input_tokens": 1, "output_tokens": 1}
        ),
    )
    validated = ResponseHandler.process_response(
        fake_structured,
        llm_provider="anthropic",
        response_format=ResultModel,
    )
    assert isinstance(validated, ResultModel)
    assert validated.count == 42


@patch("dapr_agents.llm.anthropic.client.Anthropic")
def test_anthropic_generate_passes_on_chunk_callback(mock_anthropic_class):
    """AnthropicChatClient.generate(stream=True) fires the on_chunk callback on every delta."""
    events = [
        SimpleNamespace(
            type="message_start",
            message=SimpleNamespace(id="msg_cb", model="claude-sonnet-4-6"),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=0,
            delta=SimpleNamespace(type="text_delta", text="chunk1"),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=0,
            delta=SimpleNamespace(type="text_delta", text="chunk2"),
        ),
        SimpleNamespace(
            type="message_delta",
            delta=SimpleNamespace(stop_reason="end_turn"),
            usage=SimpleNamespace(
                model_dump=lambda: {"input_tokens": 1, "output_tokens": 2}
            ),
        ),
    ]
    sdk = MagicMock()
    sdk.messages.create.return_value = _stream_cm(events)
    mock_anthropic_class.return_value = sdk

    client = AnthropicChatClient(api_key="fake-key")
    chunks = StreamingComplianceHarness.assert_on_chunk_callback_lifecycle(
        lambda on_chunk: client.generate("hi", stream=True, on_chunk=on_chunk)
    )

    StreamingComplianceHarness.assert_valid_stream_contract(chunks, "anthropic")
    StreamingComplianceHarness.assert_reconstructs_text(
        chunks, expected_text="chunk1chunk2", expected_finish_reason="end_turn"
    )


@patch("dapr_agents.llm.anthropic.client.Anthropic")
def test_anthropic_streaming_thinking_events_captured_in_metadata(mock_anthropic_class):
    """Streaming thinking_delta and signature_delta events are collected in stream metadata with isolated snapshots."""
    events = [
        SimpleNamespace(
            type="message_start",
            message=SimpleNamespace(id="msg_think", model="claude-sonnet-4-6"),
        ),
        SimpleNamespace(
            type="content_block_start",
            index=0,
            content_block=SimpleNamespace(type="thinking", thinking="Initial thought"),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=0,
            delta=SimpleNamespace(type="thinking_delta", thinking="step 1"),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=1,
            delta=SimpleNamespace(type="text_delta", text="Partial answer 1"),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=0,
            delta=SimpleNamespace(type="thinking_delta", thinking="step 2"),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=0,
            delta=SimpleNamespace(type="signature_delta", signature="sig123"),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=1,
            delta=SimpleNamespace(type="text_delta", text="Final answer"),
        ),
        SimpleNamespace(
            type="message_delta",
            delta=SimpleNamespace(stop_reason="end_turn"),
            usage=SimpleNamespace(
                model_dump=lambda: {"input_tokens": 5, "output_tokens": 10}
            ),
        ),
    ]
    sdk = MagicMock()
    sdk.messages.create.return_value = _stream_cm(events)
    mock_anthropic_class.return_value = sdk

    client = AnthropicChatClient(api_key="fake-key")
    chunks = list(client.generate("solve puzzle", stream=True))

    StreamingComplianceHarness.assert_valid_stream_contract(
        chunks, "anthropic", expected_min_chunks=3
    )
    StreamingComplianceHarness.assert_reconstructs_text(
        chunks,
        expected_text="Partial answer 1Final answer",
        expected_finish_reason="end_turn",
    )
    StreamingComplianceHarness.assert_snapshot_isolation(chunks)

    first_chunk = chunks[0]
    last_chunk = chunks[-1]

    # Snapshot isolation: first chunk only saw "step 1", while final chunk has both
    assert first_chunk.metadata.get("thinking_deltas") == ["step 1"]
    assert last_chunk.metadata.get("thinking_blocks") == ["Initial thought"]
    assert last_chunk.metadata.get("thinking_deltas") == ["step 1", "step 2"]
    assert last_chunk.metadata.get("thinking_signature") == "sig123"


@patch("dapr_agents.llm.anthropic.client.Anthropic")
def test_anthropic_generate_structured_repairs_fenced_json(mock_anthropic_class):
    """AnthropicChatClient.generate repairs markdown code fences in structured output mode."""
    from pydantic import BaseModel

    class CountOutput(BaseModel):
        count: int
        label: str

    fenced_text = 'Here is your JSON response:\n```json\n{\n  "count": 10,\n  "label": "widgets"\n}\n```'
    sdk = MagicMock()
    sdk.models.retrieve.return_value = SimpleNamespace(
        capabilities=SimpleNamespace(structured_outputs=SimpleNamespace(supported=True))
    )
    sdk.messages.create.return_value = SimpleNamespace(
        id="msg_fenced",
        model="claude-sonnet-4-6",
        content=[SimpleNamespace(type="text", text=fenced_text)],
        stop_reason="end_turn",
        stop_sequence=None,
        usage=SimpleNamespace(
            model_dump=lambda: {"input_tokens": 10, "output_tokens": 15}
        ),
    )
    mock_anthropic_class.return_value = sdk

    client = AnthropicChatClient(api_key="fake-key")
    result = client.generate(
        messages="Extract data",
        response_format=CountOutput,
        structured_mode="json",
    )

    assert isinstance(result, CountOutput)
    assert result.count == 10
    assert result.label == "widgets"


@patch("dapr_agents.llm.anthropic.client.Anthropic")
def test_anthropic_multimodal_image_url_conversion(mock_anthropic_class):
    """OpenAI-style image_url content blocks are converted to Anthropic image blocks."""
    sdk = MagicMock()
    sdk.messages.create.return_value = _fake_anthropic_response("I see the image")
    mock_anthropic_class.return_value = sdk

    client = AnthropicChatClient(api_key="fake-key")
    client.generate(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this:"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
                        },
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": "https://example.com/sample.jpg"},
                    },
                ],
            }
        ]
    )

    sent_messages = sdk.messages.create.call_args.kwargs["messages"]
    assert len(sent_messages) == 1
    content_blocks = sent_messages[0]["content"]
    assert len(content_blocks) == 3

    assert content_blocks[0] == {"type": "text", "text": "Describe this:"}
    assert content_blocks[1]["type"] == "image"
    assert content_blocks[1]["source"]["type"] == "base64"
    assert content_blocks[1]["source"]["media_type"] == "image/png"
    assert content_blocks[1]["source"]["data"].startswith("iVBORw0KGgo")

    assert content_blocks[2]["type"] == "image"
    assert content_blocks[2]["source"]["type"] == "url"
    assert content_blocks[2]["source"]["url"] == "https://example.com/sample.jpg"


def test_anthropic_to_llm_chat_response_with_dict_coercion():
    """to_llm_chat_response handles plain dictionaries as well as SDK objects."""
    from dapr_agents.llm.anthropic.utils import to_llm_chat_response

    resp_dict = {
        "id": "msg_dict_123",
        "model": "claude-sonnet-4-6",
        "stop_reason": "tool_use",
        "stop_sequence": None,
        "usage": {"input_tokens": 12, "output_tokens": 8},
        "content": [
            {"type": "text", "text": "Let me query that for you."},
            {
                "type": "tool_use",
                "id": "tool_call_1",
                "name": "lookup_weather",
                "input": {"city": "Seattle"},
            },
            {"type": "thinking", "thinking": "Let's check the forecast."},
        ],
    }

    resp = to_llm_chat_response(resp_dict)
    assert isinstance(resp, LLMChatResponse)
    assert resp.metadata["id"] == "msg_dict_123"
    assert resp.metadata["model"] == "claude-sonnet-4-6"
    assert resp.metadata["stop_reason"] == "tool_use"
    assert resp.metadata["usage"] == {"input_tokens": 12, "output_tokens": 8}
    assert len(resp.metadata["raw_content"]) == 3

    msg = resp.get_message()
    assert isinstance(msg, AssistantMessage)
    assert msg.content == "Let me query that for you."
    assert msg.tool_calls is not None
    assert len(msg.tool_calls) == 1
    assert msg.tool_calls[0].id == "tool_call_1"
    assert msg.tool_calls[0].function.name == "lookup_weather"
    assert json.loads(msg.tool_calls[0].function.arguments) == {"city": "Seattle"}


def test_anthropic_process_stream_with_dict_events():
    """process_anthropic_stream handles plain dict event streams."""
    from dapr_agents.llm.anthropic.utils import process_anthropic_stream

    dict_events = [
        {
            "type": "message_start",
            "message": {
                "id": "msg_stream_dict",
                "model": "claude-3-7-sonnet",
                "usage": {"input_tokens": 5},
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": "Reasoning..."},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": " more thought"},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "signature_delta", "signature": "sig_xyz"},
        },
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {
                "type": "tool_use",
                "id": "toolu_abc",
                "name": "calc",
            },
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": '{"x":'},
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": " 10}"},
        },
        {
            "type": "content_block_delta",
            "index": 2,
            "delta": {"type": "text_delta", "text": "Done!"},
        },
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {"output_tokens": 20},
        },
    ]

    chunks = list(process_anthropic_stream(dict_events))

    StreamingComplianceHarness.assert_valid_stream_contract(
        chunks, expected_provider="anthropic", expected_min_chunks=5
    )
    StreamingComplianceHarness.assert_reconstructs_text(
        chunks, expected_text="Done!", expected_finish_reason="end_turn"
    )
    StreamingComplianceHarness.assert_reconstructs_tool_calls(
        chunks,
        expected_tools=[{"name": "calc", "arguments": {"x": 10}}],
        expected_finish_reason="end_turn",
    )
    StreamingComplianceHarness.assert_snapshot_isolation(chunks)

    first_chunk = chunks[0]
    assert first_chunk.metadata["id"] == "msg_stream_dict"
    assert first_chunk.metadata["model"] == "claude-3-7-sonnet"
    assert first_chunk.result.tool_calls[0].id == "toolu_abc"

    final_chunk = chunks[4]
    assert final_chunk.metadata["usage"] == {"output_tokens": 20}
    assert final_chunk.metadata["thinking_blocks"] == ["Reasoning..."]
    assert final_chunk.metadata["thinking_deltas"] == [" more thought"]
    assert final_chunk.metadata["thinking_signature"] == "sig_xyz"


def test_anthropic_normalize_content_blocks_match_cases_and_error_handling(caplog):
    """_normalize_content_blocks correctly parses strings, dicts, malformed data URIs, and unknowns."""
    import logging
    from dapr_agents.llm.anthropic.utils import _normalize_content_blocks

    malformed_block = {
        "type": "image_url",
        "image_url": {"url": "data:not_a_valid_data_uri"},
    }
    blocks_input = [
        "plain text string",
        {"type": "text", "text": "dict text"},
        malformed_block,
        {"type": "custom_extension_block", "custom_key": 42},
        12345,  # non-dict, non-string item
    ]

    with caplog.at_level(logging.WARNING):
        normalized = _normalize_content_blocks(blocks_input)

    assert len(normalized) == 5
    assert normalized[0] == {"type": "text", "text": "plain text string"}
    assert normalized[1] == {"type": "text", "text": "dict text"}
    # Malformed data URI is passed through unchanged and logged with warning
    assert normalized[2] == malformed_block
    assert any(
        "Failed to parse base64 data URI" in record.message for record in caplog.records
    )
    # Unknown dict and non-dict items are preserved
    assert normalized[3] == {"type": "custom_extension_block", "custom_key": 42}
    assert normalized[4] == 12345


def test_anthropic_structured_parsers_with_dict_responses():
    """parse_json_response and parse_function_call_response accept dictionary envelopes."""
    from pydantic import BaseModel
    from dapr_agents.llm.anthropic.utils import (
        parse_function_call_response,
        parse_json_response,
    )

    class SampleModel(BaseModel):
        val: int

    dict_json_resp = {
        "content": [{"type": "text", "text": '{"val": 99}'}],
    }
    json_result = parse_json_response(dict_json_resp, SampleModel)
    assert isinstance(json_result, SampleModel)
    assert json_result.val == 99

    dict_fn_resp = {
        "content": [
            {
                "type": "tool_use",
                "name": "SampleModel",
                "input": {"val": 42},
            }
        ],
    }
    fn_result = parse_function_call_response(dict_fn_resp, SampleModel)
    assert isinstance(fn_result, SampleModel)
    assert fn_result.val == 42
