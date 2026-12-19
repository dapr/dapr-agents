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

from types import SimpleNamespace

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from dapr_agents.llm.anthropic.chat import AnthropicChatClient
from dapr_agents.llm.dapr.chat import DaprChatClient
from dapr_agents.llm.litellm.chat import LiteLLMChatClient
from dapr_agents.llm.mistral.chat import MistralChatClient
from dapr_agents.llm.nvidia.chat import NVIDIAChatClient
from dapr_agents.llm.openai.chat import OpenAIChatClient
from dapr_agents.observability.constants import GEN_AI_PROVIDER_NAME
from dapr_agents.observability.utils import resolve_provider_name
from dapr_agents.observability.wrappers.llm import LLMWrapper


@pytest.mark.parametrize(
    ("make_client", "expected"),
    [
        (lambda: AnthropicChatClient(api_key="x"), "anthropic"),
        (lambda: MistralChatClient(api_key="x"), "mistral_ai"),
        (lambda: LiteLLMChatClient(model="anthropic/claude-sonnet-4-5"), "litellm"),
        (lambda: DaprChatClient(component_name="llm"), "dapr"),
        (lambda: OpenAIChatClient(api_key="x"), "openai"),
        (
            lambda: OpenAIChatClient(
                api_key="x",
                azure_endpoint="https://example.openai.azure.com",
                azure_deployment="gpt-4o",
                api_version="2024-06-01",
            ),
            "azure.ai.openai",
        ),
        (lambda: NVIDIAChatClient(api_key="x"), "nvidia"),
    ],
)
def test_resolve_provider_name(make_client, expected):
    assert resolve_provider_name(make_client()) == expected


def test_resolve_provider_name_without_provider_id():
    assert resolve_provider_name(SimpleNamespace()) == "unknown"


def test_llm_span_reports_provider_name():
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    wrapper = LLMWrapper(tracer=tracer_provider.get_tracer(__name__))
    client = AnthropicChatClient(api_key="x", model="claude-sonnet-4-5")

    def generate(messages=None, **kwargs):
        return "ok"

    wrapper(generate, client, ([{"role": "user", "content": "hi"}],), {})

    attrs = exporter.get_finished_spans()[0].attributes
    assert attrs[GEN_AI_PROVIDER_NAME] == "anthropic"
