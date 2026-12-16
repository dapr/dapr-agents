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

"""Span parentage, tool/usage events and the wrapper of the executor observer."""

from typing import Any, Dict, List

import pytest
from opentelemetry import context as context_api
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.trace import StatusCode

from dapr_agents.agents.executors import AgentEvent
from dapr_agents.agents.executors import event as ev
from dapr_agents.agents.executors.observer import ExecutorRunInfo
from dapr_agents.observability.utils import is_root_agent_invocation
from dapr_agents.observability.wrappers.executor import (
    ExecutorObserverWrapper,
    TracingExecutorObserver,
)


@pytest.fixture(autouse=True)
def clean_context():
    token = context_api.attach(context_api.Context())
    try:
        yield
    finally:
        context_api.detach(token)


@pytest.fixture
def exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


@pytest.fixture
def tracer(exporter: InMemorySpanExporter):
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider.get_tracer("test")


def _info() -> ExecutorRunInfo:
    return ExecutorRunInfo(
        agent_name="Agent",
        executor_type="X",
        instance_id="inst",
        round=0,
        session_id=None,
    )


def _by_name(exporter: InMemorySpanExporter) -> Dict[str, ReadableSpan]:
    return {s.name: s for s in exporter.get_finished_spans()}


class TestParentage:
    def test_spans_started_during_the_run_are_children(self, tracer, exporter):
        observer = TracingExecutorObserver(tracer, _info())
        with tracer.start_as_current_span("nested") as nested:
            nested_parent = nested.parent
        observer.finish()

        parent = _by_name(exporter)["invoke_agent Agent"]
        assert nested_parent is not None
        assert nested_parent.span_id == parent.context.span_id

    def test_span_context_is_detached_on_finish(self, tracer):
        before = context_api.get_current()
        observer = TracingExecutorObserver(tracer, _info())
        assert context_api.get_current() is not before
        observer.finish()
        assert context_api.get_current() is before
        assert is_root_agent_invocation() is True


class TestEvents:
    def test_tool_call_and_result(self, tracer, exporter):
        observer = TracingExecutorObserver(tracer, _info())
        observer.on_event(
            AgentEvent(
                type=ev.EVENT_TOOL_CALL,
                content={"id": "c1", "name": "search", "arguments": {"q": "x"}},
            )
        )
        observer.on_event(
            AgentEvent(
                type=ev.EVENT_TOOL_RESULT,
                content={"tool_call_id": "c1", "result": "ok"},
            )
        )
        observer.finish()

        spans = _by_name(exporter)
        tool = spans["execute_tool search"]
        assert tool.attributes["gen_ai.tool.name"] == "search"
        assert tool.attributes["gen_ai.tool.call.id"] == "c1"
        assert tool.status.status_code == StatusCode.OK
        assert tool.parent.span_id == spans["invoke_agent Agent"].context.span_id

    def test_tool_error_result(self, tracer, exporter):
        observer = TracingExecutorObserver(tracer, _info())
        observer.on_event(
            AgentEvent(type=ev.EVENT_TOOL_CALL, content={"id": "c1", "name": "t"})
        )
        observer.on_event(
            AgentEvent(
                type=ev.EVENT_TOOL_RESULT,
                content={"tool_call_id": "c1", "result": "bad", "is_error": True},
            )
        )
        observer.finish()

        tool = _by_name(exporter)["execute_tool t"]
        assert tool.status.status_code == StatusCode.ERROR
        assert tool.attributes["error.type"] == "tool_error"

    def test_unfinished_tool_is_ended_by_finish(self, tracer, exporter):
        observer = TracingExecutorObserver(tracer, _info())
        observer.on_event(
            AgentEvent(type=ev.EVENT_TOOL_CALL, content={"id": "c1", "name": "t"})
        )
        observer.finish()

        assert (
            _by_name(exporter)["execute_tool t"].attributes["tool.completed"] is False
        )

    def test_resumed_tool_result_without_call(self, tracer, exporter):
        observer = TracingExecutorObserver(tracer, _info())
        observer.on_event(
            AgentEvent(
                type=ev.EVENT_TOOL_RESULT,
                content={"tool_call_id": "c9", "name": "t", "result": "ok"},
            )
        )
        observer.finish()

        assert _by_name(exporter)["execute_tool t"].attributes["tool.resumed"] is True

    def test_usage_metadata_on_complete(self, tracer, exporter):
        observer = TracingExecutorObserver(tracer, _info())
        observer.on_event(
            AgentEvent(
                type=ev.EVENT_COMPLETE,
                content={"content": "done"},
                metadata={
                    "usage": {"input_tokens": 3, "output_tokens": 5},
                    "model_usage": {"model-x": {}},
                    "cost_usd": 0.5,
                },
            )
        )
        observer.finish()

        attrs = _by_name(exporter)["invoke_agent Agent"].attributes
        assert attrs["gen_ai.usage.input_tokens"] == 3
        assert attrs["gen_ai.usage.output_tokens"] == 5
        assert attrs["gen_ai.response.model"] == "model-x"
        assert attrs["executor.cost_usd"] == 0.5

    def test_error_event_marks_span_failed(self, tracer, exporter):
        observer = TracingExecutorObserver(tracer, _info())
        observer.on_event(AgentEvent(type=ev.EVENT_ERROR, content="boom"))
        observer.finish()

        span = _by_name(exporter)["invoke_agent Agent"]
        assert span.status.status_code == StatusCode.ERROR
        assert span.attributes["error.type"] == "executor_error"


class TestWrapper:
    def _call(self, wrapper: ExecutorObserverWrapper, *args: Any, **kwargs: Any):
        sentinel = object()
        calls: List[Any] = []

        def wrapped(*a: Any, **k: Any) -> Any:
            calls.append((a, k))
            return sentinel

        result = wrapper(wrapped, None, args, kwargs)
        return result, sentinel, calls

    def test_returns_tracing_observer(self, tracer):
        result, _, calls = self._call(ExecutorObserverWrapper(tracer), _info())
        assert isinstance(result, TracingExecutorObserver)
        assert calls == []
        result.finish()

    def test_info_as_keyword(self, tracer):
        result, _, _ = self._call(ExecutorObserverWrapper(tracer), info=_info())
        assert isinstance(result, TracingExecutorObserver)
        result.finish()

    def test_no_tracer_falls_back(self):
        result, sentinel, calls = self._call(ExecutorObserverWrapper(None), _info())
        assert result is sentinel
        assert len(calls) == 1

    def test_non_info_falls_back(self, tracer):
        result, sentinel, _ = self._call(ExecutorObserverWrapper(tracer), "nope")
        assert result is sentinel

    def test_suppressed_instrumentation_falls_back(self, tracer):
        token = context_api.attach(
            context_api.set_value(context_api._SUPPRESS_INSTRUMENTATION_KEY, True)
        )
        try:
            result, sentinel, _ = self._call(ExecutorObserverWrapper(tracer), _info())
        finally:
            context_api.detach(token)
        assert result is sentinel
