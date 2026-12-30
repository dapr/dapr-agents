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

"""With ``use_responses_api``, OpenAIChatClient talks to OpenAI's Responses API."""

from typing import Any, Iterator
from unittest.mock import MagicMock, create_autospec

import pytest
from openai import OpenAIError
from openai.resources.responses import Responses
from openai.types.chat import ChatCompletion
from openai.types.responses import Response, ResponseStreamEvent
from pydantic import BaseModel, TypeAdapter

from dapr_agents import tool
from dapr_agents.llm.openai import OpenAIChatClient
from dapr_agents.types.message import LLMChatResponse
from dapr_agents.types.streaming import AssistantMessageAccumulator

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
        max_tokens: 128
---
user:
{{question}}
"""

USAGE = {
    "input_tokens": 10,
    "input_tokens_details": {"cached_tokens": 4, "cache_write_tokens": 0},
    "output_tokens": 7,
    "output_tokens_details": {"reasoning_tokens": 5},
    "total_tokens": 17,
}
REASONING = {"type": "reasoning", "id": "rs_1", "summary": []}
WEATHER_CALL = {
    "type": "function_call",
    "id": "fc_1",
    "call_id": "call_1",
    "name": "get_weather",
    "arguments": '{"city": "Paris"}',
}


@tool
def get_weather(city: str, unit: str = "C") -> str:
    """Get the weather in a city."""
    return "sunny"


class Trip(BaseModel):
    city: str


@pytest.fixture(autouse=True)
def no_model_in_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_MODEL", raising=False)


def output_message(*content: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "status": "completed",
        "content": list(content),
    }


def output_text(text: str) -> dict[str, Any]:
    return {"type": "output_text", "text": text, "annotations": []}


def response_dict(*output: dict[str, Any], **fields: Any) -> dict[str, Any]:
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 1.0,
        "model": "gpt-6-luna",
        "status": "completed",
        "output": list(output),
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": USAGE,
        **fields,
    }


def response(*output: dict[str, Any], **fields: Any) -> Response:
    return Response.model_validate(response_dict(*output, **fields))


def stream_events(*events: dict[str, Any]) -> list[ResponseStreamEvent]:
    adapter: TypeAdapter[ResponseStreamEvent] = TypeAdapter(ResponseStreamEvent)
    return [
        adapter.validate_python({"sequence_number": number, **event})
        for number, event in enumerate(events)
    ]


CREATED = {
    "type": "response.created",
    "response": response_dict(status="in_progress", usage=None),
}
COMPLETED = {"type": "response.completed", "response": response_dict()}


def fake_sdk_client(result: Any) -> MagicMock:
    """Return an SDK client that, like the real one, rejects options the API lacks."""
    sdk_client = MagicMock()
    sdk_client.responses = create_autospec(Responses, instance=True)
    sdk_client.responses.create.return_value = result
    return sdk_client


def client_answering(result: Any, **settings: Any) -> OpenAIChatClient:
    """Return a client whose Responses API calls all return ``result``."""
    client = OpenAIChatClient(
        api_key="test-key", model="gpt-6-luna", use_responses_api=True, **settings
    )
    client._client = fake_sdk_client(result)
    return client


def request_for(messages: Any = "Hi", **options: Any) -> dict[str, Any]:
    """Return the Responses API request that ``generate`` sends."""
    client = client_answering(response(output_message(output_text('{"city": "Rome"}'))))
    client.generate(messages, **options)
    return client.client.responses.create.call_args.kwargs


def reply_to(result: Response) -> LLMChatResponse:
    return client_answering(result).generate("Hi")


def streamed(*events: dict[str, Any]) -> AssistantMessageAccumulator:
    client = client_answering(stream_events(CREATED, *events))
    accumulator = AssistantMessageAccumulator()
    for chunk in client.generate("Hi", stream=True):
        accumulator.ingest(chunk)
    return accumulator


def test_chat_completions_stays_the_default() -> None:
    client = OpenAIChatClient(api_key="test-key", model="gpt-6-luna")
    client._client = MagicMock()
    client._client.chat.completions.create.return_value = ChatCompletion(
        id="chat_1", object="chat.completion", created=1, model="gpt-6-luna", choices=[]
    )
    assert client.generate("Hi").metadata["id"] == "chat_1"
    client.client.responses.create.assert_not_called()


def test_only_the_responses_api_is_called() -> None:
    client = client_answering(response(output_message(output_text("Hello"))))
    client.generate("Hi")
    client.client.responses.create.assert_called_once()
    client.client.chat.completions.create.assert_not_called()


def test_azure_is_not_supported() -> None:
    client = OpenAIChatClient(
        api_key="test-key",
        azure_endpoint="https://example.openai.azure.com",
        azure_deployment="my-deployment",
        api_version="2025-04-01-preview",
        use_responses_api=True,
    )
    with pytest.raises(ValueError, match="not supported with Azure"):
        client.generate("Hi")


# Requests


def test_request_has_the_model_and_the_prompt() -> None:
    request = request_for("Hi")
    assert request["model"] == "gpt-6-luna"
    assert request["input"] == [{"role": "user", "content": "Hi"}]


def test_tool_turn_becomes_a_call_and_its_output() -> None:
    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Weather?", "name": "alice"},
        {
            "role": "assistant",
            "name": "Weather",
            "content": "Let me look.",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "name": "get_weather",
            "tool_call_id": "call_1",
            "content": "sunny",
        },
    ]
    assert request_for(messages)["input"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Weather?"},
        {"role": "assistant", "content": "Let me look.", "phase": "commentary"},
        {
            "type": "function_call",
            "call_id": "call_1",
            "name": "get_weather",
            "arguments": "{}",
        },
        {"type": "function_call_output", "call_id": "call_1", "output": "sunny"},
    ]


def test_assistant_message_without_text_has_only_its_calls() -> None:
    function = {"name": "get_weather", "arguments": "{}"}
    call = {"id": "call_1", "type": "function", "function": function}
    message = {"role": "assistant", "content": None, "tool_calls": [call]}
    items = request_for([message])["input"]
    assert [item["type"] for item in items] == ["function_call"]


def test_refusal_is_sent_as_what_the_assistant_said() -> None:
    message = {"role": "assistant", "content": None, "refusal": "I can't."}
    assert request_for([message])["input"] == [
        {"role": "assistant", "content": "I can't.", "phase": "final_answer"}
    ]


@pytest.mark.parametrize(
    ("chat_part", "responses_part"),
    [
        ({"type": "text", "text": "Hi"}, {"type": "input_text", "text": "Hi"}),
        (
            {"type": "image_url", "image_url": {"url": "https://x.io/a"}},
            {
                "type": "input_image",
                "image_url": "https://x.io/a",
                "detail": "auto",
            },
        ),
        (
            {"type": "file", "file": {"file_id": "file_1"}},
            {"type": "input_file", "file_id": "file_1"},
        ),
    ],
)
def test_content_part_gets_its_responses_type(
    chat_part: dict[str, Any], responses_part: dict[str, Any]
) -> None:
    (message,) = request_for([{"role": "user", "content": [chat_part]}])["input"]
    assert message["content"] == [responses_part]


def test_text_part_of_an_assistant_message_is_output() -> None:
    part = {"type": "text", "text": "Hi"}
    (message,) = request_for([{"role": "assistant", "content": [part]}])["input"]
    assert message["content"] == [{"type": "output_text", "text": "Hi"}]


def test_tool_is_flat_and_not_strict() -> None:
    (sent_tool,) = request_for(tools=[get_weather])["tools"]
    assert sent_tool["name"] == "get_weather"
    assert sent_tool["strict"] is False
    assert sent_tool["parameters"]["required"] == ["city"]


def test_forced_tool_is_named_beside_its_type() -> None:
    forced = {"type": "function", "function": {"name": "get_weather"}}
    request = request_for(tools=[get_weather], tool_choice=forced)
    assert request["tool_choice"] == {"type": "function", "name": "get_weather"}


def test_tool_choice_mode_is_unchanged() -> None:
    request = request_for(tools=[get_weather], tool_choice="required")
    assert request["tool_choice"] == "required"


def test_response_format_moves_into_the_text_settings() -> None:
    text_format = request_for(response_format=Trip)["text"]["format"]
    assert text_format["type"] == "json_schema"
    assert text_format["name"] == "Trip"
    assert text_format["schema"]["required"] == ["city"]


def test_reasoning_effort_moves_into_the_reasoning_settings() -> None:
    request = request_for(reasoning_effort="low", reasoning={"summary": "auto"})
    assert request["reasoning"] == {"effort": "low", "summary": "auto"}
    assert "reasoning_effort" not in request


def test_verbosity_moves_into_the_text_settings() -> None:
    assert request_for(verbosity="low")["text"] == {"verbosity": "low"}


@pytest.mark.parametrize("name", ["max_tokens", "max_completion_tokens"])
def test_token_limit_gets_its_responses_name(name: str) -> None:
    request = request_for(**{name: 50})
    assert request["max_output_tokens"] == 50
    assert name not in request


def test_responses_name_of_the_token_limit_wins() -> None:
    request = request_for(max_tokens=50, max_output_tokens=80)
    assert request["max_output_tokens"] == 80


@pytest.mark.parametrize("option", [{"stop": "END"}, {"n": 2}])
def test_option_the_api_lacks_raises(option: dict[str, Any]) -> None:
    (name,) = option
    with pytest.raises(ValueError, match=f"unexpected keyword argument '{name}'"):
        request_for(**option)


def test_streamed_request_has_no_usage_option() -> None:
    client = client_answering(stream_events(CREATED, COMPLETED))
    list(client.generate("Hi", stream=True))
    assert "stream_options" not in client.client.responses.create.call_args.kwargs


def test_openai_is_told_not_to_store_the_response() -> None:
    assert request_for()["store"] is False


def test_caller_can_have_the_response_stored() -> None:
    assert request_for(store=True)["store"] is True


def test_prompty_client_sends_no_parameters_without_effect() -> None:
    client = OpenAIChatClient.from_prompty(PROMPTY)
    client.use_responses_api = True
    client._client = fake_sdk_client(response())
    client.generate(input_data={"question": "Hi"})
    assert client.client.responses.create.call_args.kwargs == {
        "model": "gpt-6-luna",
        "input": [{"role": "user", "content": "Hi"}],
        "max_output_tokens": 128,
        "temperature": 0,
        "store": False,
        "stream": False,
        "timeout": 1500,
    }


# Replies


def test_text_reply() -> None:
    result = reply_to(response(REASONING, output_message(output_text("Hello"))))
    assert result.get_message().content == "Hello"
    assert result.results[0].finish_reason == "stop"


def test_tool_call_reply() -> None:
    result = reply_to(response(REASONING, WEATHER_CALL))
    (tool_call,) = result.get_message().tool_calls
    assert tool_call.id == "call_1"
    assert tool_call.function.name == "get_weather"
    assert tool_call.function.arguments_dict == {"city": "Paris"}
    assert result.results[0].finish_reason == "tool_calls"


def test_refusal_reply() -> None:
    refusal = {"type": "refusal", "refusal": "I can't."}
    result = reply_to(response(output_message(refusal)))
    assert result.get_message().refusal == "I can't."


def test_reply_metadata() -> None:
    metadata = reply_to(response(output_message(output_text("Hello")))).metadata
    assert metadata["id"] == "resp_1"
    assert metadata["model"] == "gpt-6-luna"
    assert metadata["usage"]["prompt_tokens"] == 10
    assert metadata["usage"]["completion_tokens"] == 7
    assert metadata["usage"]["prompt_tokens_details"]["cached_tokens"] == 4
    assert metadata["usage"]["completion_tokens_details"]["reasoning_tokens"] == 5


@pytest.mark.parametrize(
    ("reason", "finish_reason"),
    [("max_output_tokens", "length"), ("content_filter", "content_filter")],
)
def test_incomplete_reply(reason: str, finish_reason: str) -> None:
    incomplete = response(status="incomplete", incomplete_details={"reason": reason})
    assert reply_to(incomplete).results[0].finish_reason == finish_reason


def test_failed_reply_raises() -> None:
    error = {"code": "server_error", "message": "Try again"}
    with pytest.raises(ValueError, match="server_error.*Try again"):
        reply_to(response(status="failed", error=error))


def test_structured_reply() -> None:
    client = client_answering(response(output_message(output_text('{"city": "Rome"}'))))
    assert client.generate("Hi", response_format=Trip) == Trip(city="Rome")


# Streams


def test_streamed_text() -> None:
    delta = {
        "type": "response.output_text.delta",
        "item_id": "msg_1",
        "output_index": 1,
        "content_index": 0,
        "logprobs": [],
    }
    result = streamed(
        {**delta, "delta": "Hel"},
        {**delta, "delta": "lo"},
        COMPLETED,
    )
    assert result.assistant_message() == {"role": "assistant", "content": "Hello"}
    assert result.finish_reason == "stop"


def test_streamed_tool_calls() -> None:
    def call_events(index: int, call_id: str, city: str) -> Iterator[dict[str, Any]]:
        item = {**WEATHER_CALL, "call_id": call_id, "arguments": ""}
        yield {
            "type": "response.output_item.added",
            "output_index": index,
            "item": item,
        }
        for part in ('{"city": ', f'"{city}"}}'):
            yield {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_1",
                "output_index": index,
                "delta": part,
            }

    result = streamed(
        {"type": "response.output_item.added", "output_index": 0, "item": REASONING},
        *call_events(1, "call_1", "Paris"),
        *call_events(2, "call_2", "Rome"),
        {"type": "response.completed", "response": response_dict(WEATHER_CALL)},
    )
    calls = result.assistant_message()["tool_calls"]
    assert [call["id"] for call in calls] == ["call_1", "call_2"]
    assert [call["function"]["arguments"] for call in calls] == [
        '{"city": "Paris"}',
        '{"city": "Rome"}',
    ]
    assert result.finish_reason == "tool_calls"


def test_streamed_refusal() -> None:
    result = streamed(
        {
            "type": "response.refusal.delta",
            "item_id": "msg_1",
            "output_index": 0,
            "content_index": 0,
            "delta": "I can't.",
        },
        COMPLETED,
    )
    assert result.assistant_message()["refusal"] == "I can't."


def test_streamed_metadata() -> None:
    result = streamed(COMPLETED)
    assert result.last_metadata["id"] == "resp_1"
    assert result.last_metadata["usage"]["completion_tokens"] == 7


def test_incomplete_stream() -> None:
    incomplete = response_dict(
        status="incomplete", incomplete_details={"reason": "max_output_tokens"}
    )
    result = streamed({"type": "response.incomplete", "response": incomplete})
    assert result.finish_reason == "length"


@pytest.mark.parametrize(
    "event",
    [
        {
            "type": "response.failed",
            "response": response_dict(
                status="failed", error={"code": "server_error", "message": "Try again"}
            ),
        },
        {"type": "error", "code": "server_error", "message": "Try again"},
    ],
)
def test_failed_stream_raises(event: dict[str, Any]) -> None:
    with pytest.raises(OpenAIError, match="server_error.*Try again"):
        streamed(event)


def test_interrupted_stream_raises() -> None:
    with pytest.raises(OpenAIError, match="ended before"):
        streamed()


def test_leaving_a_stream_early_closes_it() -> None:
    sdk_stream = MagicMock(spec=["__iter__", "close"])
    sdk_stream.__iter__.return_value = iter(stream_events(CREATED, COMPLETED))
    chunks = client_answering(sdk_stream).generate("Hi", stream=True)
    next(chunks)
    chunks.close()
    sdk_stream.close.assert_called_once()
