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

from dapr_agents.observability import constants
from dapr_agents.observability.constants import (
    GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS,
    GEN_AI_USAGE_CACHE_WRITE_INPUT_TOKENS,
)
from dapr_agents.observability.wrappers.llm import LLMWrapper


def _make_span_and_exporter():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer(__name__)
    return tracer, exporter


def test_cache_write_constant_and_legacy_alias():
    assert (
        GEN_AI_USAGE_CACHE_WRITE_INPUT_TOKENS == "gen_ai.usage.cache_write.input_tokens"
    )
    with pytest.warns(
        DeprecationWarning, match="GEN_AI_USAGE_CACHE_WRITE_INPUT_TOKENS"
    ):
        legacy = constants.GEN_AI_USAGE_CACHE_CREATION_INPUT_TOKENS
    assert legacy == "gen_ai.usage.cache_creation.input_tokens"
    assert "GEN_AI_USAGE_CACHE_WRITE_INPUT_TOKENS" in constants.__all__
    assert "GEN_AI_USAGE_CACHE_CREATION_INPUT_TOKENS" not in constants.__all__


def test_set_token_attributes_emits_cache_write_for_anthropic():
    tracer, exporter = _make_span_and_exporter()
    wrapper = LLMWrapper(tracer=tracer)
    response = SimpleNamespace(
        usage={
            "input_tokens": 42,
            "output_tokens": 12,
            "cache_creation_input_tokens": 10,
            "cache_read_input_tokens": 20,
        }
    )

    with tracer.start_as_current_span("llm") as span:
        wrapper._set_token_attributes(span, response)

    attrs = exporter.get_finished_spans()[0].attributes
    assert attrs[GEN_AI_USAGE_CACHE_WRITE_INPUT_TOKENS] == 10
    assert attrs["gen_ai.usage.cache_creation.input_tokens"] == 10
    assert attrs[GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS] == 20


def test_set_token_attributes_emits_cache_write_for_openai_dict_and_object():
    tracer, exporter = _make_span_and_exporter()
    wrapper = LLMWrapper(tracer=tracer)

    dict_response = SimpleNamespace(
        usage={
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "prompt_tokens_details": {
                "cached_tokens": 30,
                "cache_write_tokens": 15,
            },
        }
    )
    obj_response = SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=100,
            completion_tokens=20,
            prompt_tokens_details=SimpleNamespace(
                cached_tokens=30,
                cache_write_tokens=15,
            ),
        )
    )

    with tracer.start_as_current_span("llm-dict") as span:
        wrapper._set_token_attributes(span, dict_response)
    with tracer.start_as_current_span("llm-obj") as span:
        wrapper._set_token_attributes(span, obj_response)

    spans = exporter.get_finished_spans()
    for s in spans:
        assert s.attributes[GEN_AI_USAGE_CACHE_WRITE_INPUT_TOKENS] == 15
        assert s.attributes[GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS] == 30
        assert s.attributes["gen_ai.usage.cache_creation.input_tokens"] == 15


def test_set_token_attributes_cache_write_zero_and_none():
    tracer, exporter = _make_span_and_exporter()
    wrapper = LLMWrapper(tracer=tracer)

    zero_response = SimpleNamespace(usage={"cache_creation_input_tokens": 0})
    none_response = SimpleNamespace(
        usage={
            "cache_creation_input_tokens": None,
            "prompt_tokens_details": {"cache_write_tokens": None},
        }
    )

    with tracer.start_as_current_span("llm-zero") as span:
        wrapper._set_token_attributes(span, zero_response)
    with tracer.start_as_current_span("llm-none") as span:
        wrapper._set_token_attributes(span, none_response)

    spans = exporter.get_finished_spans()
    assert spans[0].attributes[GEN_AI_USAGE_CACHE_WRITE_INPUT_TOKENS] == 0
    assert spans[0].attributes["gen_ai.usage.cache_creation.input_tokens"] == 0
    assert GEN_AI_USAGE_CACHE_WRITE_INPUT_TOKENS not in spans[1].attributes
    assert "gen_ai.usage.cache_creation.input_tokens" not in spans[1].attributes


def test_set_token_attributes_top_level_cache_creation_precedence():
    tracer, exporter = _make_span_and_exporter()
    wrapper = LLMWrapper(tracer=tracer)
    response = SimpleNamespace(
        usage={
            "cache_creation_input_tokens": 12,
            "prompt_tokens_details": {"cache_write_tokens": 5},
        }
    )

    with tracer.start_as_current_span("llm-both") as span:
        wrapper._set_token_attributes(span, response)

    attrs = exporter.get_finished_spans()[0].attributes
    assert attrs[GEN_AI_USAGE_CACHE_WRITE_INPUT_TOKENS] == 12
    assert attrs["gen_ai.usage.cache_creation.input_tokens"] == 12
