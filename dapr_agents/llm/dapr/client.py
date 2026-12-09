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

from dapr_agents.types.llm import DaprInferenceClientConfig
from dapr_agents.llm.base import LLMClientBase
from dapr_agents.utils import DaprClientFactory, default_dapr_client_factory
from dapr.clients.grpc import conversation as dapr_conversation
from typing import Any, Dict, List, Mapping, Optional, Self, Tuple
from pydantic import Field, model_validator
from google.protobuf import json_format
from google.protobuf.struct_pb2 import Struct as GrpcStruct

import json
import logging
import threading
import time

logger = logging.getLogger(__name__)

#: TTL on cached sidecar metadata. Component lists are near-immutable
#: within a deployment; a minute-scale TTL keeps hot-reload observable
#: while avoiding a 10-30 ms gRPC round-trip per ``generate()`` call.
DEFAULT_METADATA_CACHE_TTL_SECONDS = 60.0


class DaprInferenceClient:
    def __init__(
        self,
        client_factory: Optional[DaprClientFactory] = None,
        metadata_cache_ttl: float = DEFAULT_METADATA_CACHE_TTL_SECONDS,
    ) -> None:
        # No persistent client — build per-call via the factory (lets callers
        # inject a per-agent gRPC client, e.g. custom inbound-message limits;
        # falls back to the process-default factory).
        self._client_factory = client_factory
        self._client_factory_version = 0
        # Cached sidecar metadata (timestamp, value). Guarded by a lock so
        # concurrent ``generate()`` calls race safely; the TTL
        # (``metadata_cache_ttl``) bounds staleness.
        self._metadata_cache_ttl = metadata_cache_ttl
        self._metadata_cache: Optional[Tuple[float, Any]] = None
        self._metadata_cache_lock = threading.Lock()

    @property
    def client_factory(self) -> Optional[DaprClientFactory]:
        return self._client_factory

    @client_factory.setter
    def client_factory(self, value: Optional[DaprClientFactory]) -> None:
        with self._metadata_cache_lock:
            if self._client_factory is not value:
                self._client_factory = value
                self._client_factory_version += 1
                self._metadata_cache = None

    def __copy__(self) -> "DaprInferenceClient":
        return DaprInferenceClient(
            client_factory=self._client_factory,
            metadata_cache_ttl=self._metadata_cache_ttl,
        )

    def __deepcopy__(
        self, memo: Optional[Dict[int, Any]] = None
    ) -> "DaprInferenceClient":
        return DaprInferenceClient(
            client_factory=self._client_factory,
            metadata_cache_ttl=self._metadata_cache_ttl,
        )

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state.pop("_metadata_cache_lock", None)
        state["_metadata_cache"] = None
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._metadata_cache_lock = threading.Lock()

    def _build_client(self):
        factory = self._client_factory or default_dapr_client_factory
        return factory()

    def get_metadata(self):
        """Fetch Dapr sidecar metadata, reusing a TTL-scoped cache.

        Uses the per-call client from ``_build_client()`` (honoring any injected
        ``client_factory``). Previously every call opened a fresh client + gRPC
        channel, costing 10-30 ms per ``generate()``; with the cache, the
        second-and-later calls within the TTL window return immediately.

        Note: this caches the sidecar's *metadata introspection* (which
        conversation/state components are registered), not LLM I/O — it is
        unrelated to Dapr's conversation prompt/response caching, which caches
        the request/response of the inference call itself.
        """
        now = time.monotonic()
        with self._metadata_cache_lock:
            version = self._client_factory_version
            cached = self._metadata_cache
        if cached is not None and (now - cached[0]) < self._metadata_cache_ttl:
            return cached[1]
        with self._build_client() as client:
            value = client.get_metadata()
        if self._metadata_cache_ttl > 0:
            with self._metadata_cache_lock:
                if self._client_factory_version == version:
                    self._metadata_cache = (time.monotonic(), value)
        return value

    # ──────────────────────────────────────────────────────────────────────────
    # Alpha2 (Tool Calling) support
    # ──────────────────────────────────────────────────────────────────────────
    def _convert_openai_tools_to_conversation_tools(
        self, tools: Optional[List[Dict[str, Any]]]
    ) -> Optional[List[dapr_conversation.ConversationTools]]:
        """
        Convert OpenAI-style tools (type=function, function={name, description, parameters})
        into Dapr ConversationTools objects for Alpha2.
        """
        if not tools:
            return None
        converted: List[dapr_conversation.ConversationTools] = []
        for tool in tools:
            fn = tool.get("function", {}) if isinstance(tool, dict) else {}
            name = fn.get("name")
            description = fn.get("description")
            parameters = fn.get("parameters")
            function_spec = dapr_conversation.ConversationToolsFunction(
                name=name or "",
                description=description or "",
                parameters=parameters or {},
            )
            conv_tool = dapr_conversation.ConversationTools(function=function_spec)
            converted.append(conv_tool)
        return converted

    def chat_completion_alpha2(
        self,
        *,
        llm: str,
        inputs: List[dapr_conversation.ConversationInputAlpha2],
        scrub_pii: Optional[bool] = None,
        temperature: Optional[float] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,
        context_id: Optional[str] = None,
        parameters: Optional[Dict[str, Any]] = None,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Invoke Dapr Conversation API Alpha2 with optional tool-calling support and
        convert the response into a simplified OpenAI-like JSON envelope.
        """
        conv_tools = self._convert_openai_tools_to_conversation_tools(tools)

        # TODO: Remove when langchaningo is updated in contrib to latest version with a fix for openai-like temperature
        if temperature is None:
            temperature = 1

        with self._build_client() as client:
            kwargs: Dict[str, Any] = dict(
                name=llm,
                inputs=inputs,
                context_id=context_id,
                parameters=parameters,
                scrub_pii=scrub_pii,
                temperature=temperature,
                tools=conv_tools,
                tool_choice=tool_choice,
            )
            if response_format is not None:
                kwargs["response_format"] = json_format.ParseDict(
                    response_format, GrpcStruct()
                )

            response_alpha2 = client.converse_alpha2(**kwargs)

            outputs: List[Dict[str, Any]] = []
            for output in getattr(response_alpha2, "outputs", []) or []:
                choices_list: List[Dict[str, Any]] = []
                for choice in getattr(output, "choices", []) or []:
                    msg = getattr(choice, "message", None)
                    content = getattr(msg, "content", None) if msg else None

                    # Convert tool calls if present
                    tool_calls_json: Optional[List[Dict[str, Any]]] = None
                    if msg and getattr(msg, "tool_calls", None):
                        tool_calls_json = []
                        for tc in msg.tool_calls:
                            fn = getattr(tc, "function", None)
                            arguments = getattr(fn, "arguments", None) if fn else None
                            if isinstance(arguments, (dict, list)):
                                try:
                                    arguments = json.dumps(arguments)
                                except Exception:
                                    arguments = str(arguments)
                            elif arguments is None:
                                arguments = ""

                            tool_calls_json.append(
                                {
                                    "id": getattr(tc, "id", ""),
                                    "type": "function",
                                    "function": {
                                        "name": getattr(fn, "name", "") if fn else "",
                                        "arguments": arguments,
                                    },
                                }
                            )

                    choices_list.append(
                        {
                            "message": {
                                "role": "assistant",
                                "content": content,
                                **(
                                    {"tool_calls": tool_calls_json}
                                    if tool_calls_json
                                    else {}
                                ),
                            },
                            "finish_reason": getattr(choice, "finish_reason", "stop"),
                        }
                    )
                output_dict: Dict[str, Any] = {"choices": choices_list}
                model_name = getattr(output, "model", None)
                if model_name:
                    output_dict["model"] = model_name
                usage = _usage_to_dict(getattr(output, "usage", None))
                if usage is not None:
                    output_dict["usage"] = usage
                outputs.append(output_dict)

            return {
                "context_id": getattr(response_alpha2, "context_id", None),
                "outputs": outputs,
            }


class DaprInferenceClientBase(LLMClientBase):
    """
    Base class for managing Dapr Inference API clients.
    Handles client initialization, configuration, and shared logic.
    """

    client_factory: Optional[DaprClientFactory] = Field(
        default=None,
        description=(
            "Factory returning a sync DaprClient. The wrapped inference client "
            "always reads the current factory, so mutating this attribute takes "
            "effect on the next call without recreating the inner client."
        ),
    )

    @model_validator(mode="before")
    def validate_and_initialize(cls, values: Dict[str, Any]) -> Dict[str, Any]:
        return values

    def model_post_init(self, __context: Any) -> None:
        """
        Initializes private attributes after validation.
        """
        self._provider = "dapr"

        # Set up the private config and client attributes. Caching the inner
        # wrapper preserves its TTL metadata cache across ``generate()`` calls
        # while keeping ``client_factory`` synchronized on mutation.
        self._config = self.get_config()
        self._client = self.get_client()
        return super().model_post_init(__context)

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)
        if name == "client_factory":
            client = getattr(self, "_client", None)
            if isinstance(client, DaprInferenceClient):
                client.client_factory = self.client_factory

    def __copy__(self) -> Self:
        copied = super().__copy__()
        copied._client = copied.get_client()
        return copied

    def __deepcopy__(self, memo: Optional[Dict[int, Any]] = None) -> Self:
        copied = super().__deepcopy__(memo=memo)
        copied._client = copied.get_client()
        return copied

    def model_copy(
        self,
        *,
        update: Optional[Mapping[str, Any]] = None,
        deep: bool = False,
    ) -> Self:
        copied = super().model_copy(update=update, deep=deep)
        # ``super().model_copy()`` already invokes ``__copy__``/``__deepcopy__``
        # (which rebuild ``_client``), then applies ``update`` directly to
        # ``__dict__`` bypassing ``__setattr__``. Rebuild ``_client`` again when
        # ``update`` supplies ``client_factory`` so the new factory takes effect.
        if update and "client_factory" in update:
            copied._client = copied.get_client()
        return copied

    def get_config(self) -> DaprInferenceClientConfig:
        """
        Returns the appropriate configuration for the Dapr Conversation API.
        """
        return DaprInferenceClientConfig()

    def get_client(self) -> DaprInferenceClient:
        """
        Initializes and returns the Dapr Inference client.
        """
        return DaprInferenceClient(client_factory=self.client_factory)

    @classmethod
    def from_config(
        cls, client_options: DaprInferenceClientConfig, timeout: float = 1500
    ):
        """
        Initializes the DaprInferenceClientBase using DaprInferenceClientConfig.

        Args:
            client_options: The configuration options for the client.
            timeout: Timeout for requests (default is 1500 seconds).

        Returns:
            DaprInferenceClientBase: The initialized client instance.
        """
        return cls()

    @property
    def config(self) -> Dict[str, Any]:
        return self._config

    @property
    def client(self) -> DaprInferenceClient:
        return self._client


#: OpenAI-style usage fields mirrored from the Alpha2 SDK dataclasses
#: (dapr.clients.grpc.conversation.ConversationResultAlpha2CompletionUsage).
_USAGE_TOKEN_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")
_COMPLETION_TOKENS_DETAILS_FIELDS = (
    "accepted_prediction_tokens",
    "audio_tokens",
    "reasoning_tokens",
    "rejected_prediction_tokens",
)
_PROMPT_TOKENS_DETAILS_FIELDS = ("audio_tokens", "cached_tokens")


def _int_fields(obj: Any, fields: Tuple[str, ...]) -> Dict[str, int]:
    """Read the given attributes off ``obj`` as ints (missing/None → 0)."""
    return {field: int(getattr(obj, field, 0) or 0) for field in fields}


def _usage_to_dict(usage: Any) -> Optional[Dict[str, Any]]:
    """
    Convert an Alpha2 completion-usage object to an OpenAI-style dict.

    Returns None when the runtime reported no usage (older runtimes degrade to
    None). Token counts are coerced to int so the envelope never carries string
    sentinels; ``*_tokens_details`` are included only when present.
    """
    if usage is None:
        return None
    result: Dict[str, Any] = _int_fields(usage, _USAGE_TOKEN_FIELDS)
    completion_details = getattr(usage, "completion_tokens_details", None)
    if completion_details is not None:
        result["completion_tokens_details"] = _int_fields(
            completion_details, _COMPLETION_TOKENS_DETAILS_FIELDS
        )
    prompt_details = getattr(usage, "prompt_tokens_details", None)
    if prompt_details is not None:
        result["prompt_tokens_details"] = _int_fields(
            prompt_details, _PROMPT_TOKENS_DETAILS_FIELDS
        )
    return result
