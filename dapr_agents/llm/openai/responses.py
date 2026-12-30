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

"""Lets OpenAIChatClient call OpenAI's Responses API.

The client works with Chat Completions requests, replies and stream chunks. The
functions here translate those to and from the Responses API, so that no other
code has to know which of the two APIs answered.
"""

from typing import Any, Dict, Iterable, Iterator, List, Literal, Optional

from openai import OpenAIError
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from openai.types.responses import Response, ResponseStreamEvent, ResponseUsage

from dapr_agents.llm.utils.stream import managed_stream

# Parameters that the Responses API lacks, or that it can reject for reasoning models,
# each with the value that has no effect. A client made from a Prompty file sends all
# of them.
_NO_EFFECT_VALUES = {
    "top_p": 1,
    "n": 1,
    "logprobs": False,
    "frequency_penalty": 0,
    "presence_penalty": 0,
}


def to_responses_request(chat_request: Dict[str, Any]) -> Dict[str, Any]:
    """Translate a Chat Completions request into a Responses API request.

    Parameters that are not translated stay in the request. If the Responses API
    doesn't have one of them, such as ``stop``, the SDK raises an error for it.
    """
    request = {
        name: value
        for name, value in chat_request.items()
        if value is not None and _NO_EFFECT_VALUES.get(name) != value
    }
    # The Responses API always reports usage
    request.pop("stream_options", None)
    # Unless told not to, the Responses API stores what it receives and answers
    request.setdefault("store", False)

    request["input"] = [
        item for message in request.pop("messages") for item in _to_input_items(message)
    ]
    if "tools" in request:
        request["tools"] = [_to_function_tool(tool) for tool in request["tools"]]
    if isinstance(request.get("tool_choice"), dict):
        request["tool_choice"] = _flatten(request["tool_choice"])
    if "response_format" in request:
        request["response_format"] = _flatten(request["response_format"])

    for name in ("max_completion_tokens", "max_tokens"):
        if name in request:
            request.setdefault("max_output_tokens", request.pop(name))
    _move_into_group(request, "reasoning_effort", group="reasoning", key="effort")
    _move_into_group(request, "response_format", group="text", key="format")
    _move_into_group(request, "verbosity", group="text", key="verbosity")
    return request


def to_chat_completion(response: Response) -> ChatCompletion:
    """Translate a Responses API reply into a Chat Completions reply.

    Raises:
        OpenAIError: If OpenAI accepted the request but failed to answer it.
    """
    if response.status not in ("completed", "incomplete"):
        raise OpenAIError(f"Response {response.status}: {response.error}")

    choice = {
        "index": 0,
        "message": _to_assistant_message(response),
        "finish_reason": _finish_reason(response),
    }
    return ChatCompletion.model_validate(
        {
            **_identity(response),
            "object": "chat.completion",
            "choices": [choice],
            "usage": _to_completion_usage(response.usage),
        }
    )


def to_chat_completion_chunks(
    events: Iterable[ResponseStreamEvent],
) -> Iterator[ChatCompletionChunk]:
    """Translate the events of a streamed Responses API reply into Chat Completions chunks.

    Raises:
        OpenAIError: If OpenAI accepted the request but failed to answer it, or if the
            stream ends before the reply does.
    """
    identity: Dict[str, Any] = {}
    with managed_stream(events) as stream:
        for event in stream:
            match event.type:
                case "response.created":
                    identity = _identity(event.response)
                    yield _to_chunk(identity, {"role": "assistant"})
                case "response.completed" | "response.incomplete":
                    yield _to_chunk(
                        identity,
                        {},
                        finish_reason=_finish_reason(event.response),
                        usage=_to_completion_usage(event.response.usage),
                    )
                    return
                case "response.failed":
                    raise OpenAIError(f"Response failed: {event.response.error}")
                case "error":
                    raise OpenAIError(f"Response failed: {event}")
                case _:
                    if delta := _to_delta(event):
                        yield _to_chunk(identity, delta)
    raise OpenAIError("The stream ended before the response was complete")


def _to_input_items(message: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Split a chat message into the items that the Responses API has for its parts.

    The message's ``name`` is left out, because the Responses API rejects it.
    """
    role = message["role"]
    content = message.get("content")
    if content is None:
        content = message.get("refusal")
    if isinstance(content, list):
        content = [_to_content_part(part, role) for part in content]

    if role == "tool":
        return [
            {
                "type": "function_call_output",
                "call_id": message["tool_call_id"],
                "output": content,
            }
        ]

    tool_calls = message.get("tool_calls") or []
    items: List[Dict[str, Any]] = []
    if content is not None:
        item = {"role": role, "content": content}
        if role == "assistant":
            # Keeps models from taking the text before a tool call for the final answer
            item["phase"] = "commentary" if tool_calls else "final_answer"
        items.append(item)
    for tool_call in tool_calls:
        items.append(
            {
                "type": "function_call",
                "call_id": tool_call["id"],
                "name": tool_call["function"]["name"],
                "arguments": tool_call["function"]["arguments"],
            }
        )
    return items


def _to_content_part(part: Dict[str, Any], role: str) -> Dict[str, Any]:
    match part["type"]:
        case "text":
            # The Responses API rejects input_text in assistant messages
            text_type = "output_text" if role == "assistant" else "input_text"
            return {**part, "type": text_type}
        case "image_url":
            image = part["image_url"]
            return {
                **part,
                "type": "input_image",
                "image_url": image["url"],
                "detail": image.get("detail", "auto"),
            }
        case "file":
            return {**_flatten(part), "type": "input_file"}
        case _:
            return part


def _to_function_tool(tool: Dict[str, Any]) -> Dict[str, Any]:
    # Without `strict`, the Responses API makes optional tool arguments required
    return {"strict": False, **_flatten(tool)}


def _flatten(typed: Dict[str, Any]) -> Dict[str, Any]:
    """Turn ``{"type": "x", "x": {...}}`` into ``{"type": "x", ...}``.

    Chat Completions uses the first form for tools, tool choices, response formats
    and files, and the Responses API uses the second.
    """
    fields = dict(typed)
    nested_fields = fields.pop(fields["type"], {})
    return {**fields, **nested_fields}


def _move_into_group(
    request: Dict[str, Any], name: str, *, group: str, key: str
) -> None:
    """Move a parameter into a group, unless the group already sets it."""
    if name in request:
        request[group] = {key: request.pop(name), **request.get(group, {})}


def _to_assistant_message(response: Response) -> Dict[str, Any]:
    refusals = [
        part.refusal
        for item in response.output
        if item.type == "message"
        for part in item.content
        if part.type == "refusal"
    ]
    tool_calls = [
        {
            "id": item.call_id,
            "type": "function",
            "function": {"name": item.name, "arguments": item.arguments},
        }
        for item in response.output
        if item.type == "function_call"
    ]
    return {
        "role": "assistant",
        "content": response.output_text or None,
        "refusal": "".join(refusals) or None,
        "tool_calls": tool_calls or None,
    }


def _to_delta(event: ResponseStreamEvent) -> Optional[Dict[str, Any]]:
    """Return what the event adds to the message, or None if it adds nothing."""
    match event.type:
        case "response.output_text.delta":
            return {"content": event.delta}
        case "response.refusal.delta":
            return {"refusal": event.delta}
        case "response.output_item.added" if event.item.type == "function_call":
            tool_call = {
                "index": event.output_index,
                "id": event.item.call_id,
                "type": "function",
                "function": {"name": event.item.name, "arguments": ""},
            }
            return {"tool_calls": [tool_call]}
        case "response.function_call_arguments.delta":
            tool_call = {
                "index": event.output_index,
                "function": {"arguments": event.delta},
            }
            return {"tool_calls": [tool_call]}
        case _:
            return None


def _to_chunk(
    identity: Dict[str, Any],
    delta: Dict[str, Any],
    finish_reason: Optional[str] = None,
    usage: Optional[Dict[str, Any]] = None,
) -> ChatCompletionChunk:
    return ChatCompletionChunk.model_validate(
        {
            **identity,
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
            "usage": usage,
        }
    )


def _identity(response: Response) -> Dict[str, Any]:
    return {
        "id": response.id,
        "model": response.model,
        "created": int(response.created_at),
    }


def _finish_reason(
    response: Response,
) -> Literal["stop", "length", "tool_calls", "content_filter"]:
    if response.incomplete_details:
        reason = response.incomplete_details.reason
        return "content_filter" if reason == "content_filter" else "length"
    if any(item.type == "function_call" for item in response.output):
        return "tool_calls"
    return "stop"


def _to_completion_usage(usage: Optional[ResponseUsage]) -> Optional[Dict[str, Any]]:
    if usage is None:
        return None
    return {
        "prompt_tokens": usage.input_tokens,
        "prompt_tokens_details": usage.input_tokens_details.model_dump(),
        "completion_tokens": usage.output_tokens,
        "completion_tokens_details": usage.output_tokens_details.model_dump(),
        "total_tokens": usage.total_tokens,
    }
