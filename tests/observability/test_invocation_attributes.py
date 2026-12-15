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

"""GenAI semconv attributes on ``invoke_agent`` spans.

Covers ``gen_ai.conversation.id``, ``gen_ai.agent.description`` and
``gen_ai.agent.invocation.root``.
"""

from types import SimpleNamespace
from typing import Any, Dict, List

import pytest
from openinference.instrumentation import using_session
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from dapr_agents.agents.executors import AgentEvent
from dapr_agents.agents.executors.observer import ExecutorRunInfo
from dapr_agents.observability.utils import (
    agent_invocation_scope,
    is_root_agent_invocation,
    resolve_agent_description,
)
from dapr_agents.observability.wrappers.executor import TracingExecutorObserver
from dapr_agents.observability.wrappers.workflow import (
    WorkflowMonitorWrapper,
    WorkflowRunWrapper,
)

ROOT = "gen_ai.agent.invocation.root"
CONVERSATION = "gen_ai.conversation.id"
DESCRIPTION = "gen_ai.agent.description"


@pytest.fixture
def exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


@pytest.fixture
def tracer(exporter: InMemorySpanExporter) -> Any:
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider.get_tracer("test")


def _info(**overrides: Any) -> ExecutorRunInfo:
    values: Dict[str, Any] = dict(
        agent_name="assistant",
        executor_type="ClaudeAgentExecutor",
        instance_id="wf-1",
        round=1,
        session_id="s0",
        model="claude-x",
        description="Answers billing questions",
    )
    values.update(overrides)
    return ExecutorRunInfo(**values)


class _Agent:
    name = "assistant"
    profile = SimpleNamespace(role="Support", goal="Answers billing questions")

    def workflow(self) -> None:  # pragma: no cover - only referenced
        pass


class _Runner:
    name = "assistant"

    def __init__(self, inner: Any = None) -> None:
        self._inner = inner

    def run_workflow(self, workflow: Any, payload: Any = None) -> str:
        if self._inner is not None:
            self._inner()
        return "instance-1"

    def run_and_monitor_workflow_sync(self, workflow: Any, payload: Any = None) -> str:
        return "done"


def _agent_spans(exporter: InMemorySpanExporter) -> List[ReadableSpan]:
    return [
        s
        for s in exporter.get_finished_spans()
        if s.attributes and s.attributes.get("gen_ai.operation.name") == "invoke_agent"
    ]


def _run(wrapper: WorkflowRunWrapper, runner: _Runner) -> None:
    wrapper(_Runner.run_workflow, runner, (_Agent().workflow, {"task": "hi"}), {})


@pytest.fixture(autouse=True)
def _no_context_storage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        WorkflowRunWrapper, "_store_context", staticmethod(lambda i: None)
    )


class TestExecutorSpan:
    def test_sets_conversation_description_and_root(
        self, tracer: Any, exporter: InMemorySpanExporter
    ) -> None:
        TracingExecutorObserver(tracer, _info()).finish(None)

        (span,) = _agent_spans(exporter)
        assert span.attributes is not None
        assert span.attributes[CONVERSATION] == "s0"
        assert span.attributes[DESCRIPTION] == "Answers billing questions"
        assert span.attributes[ROOT] is True

    def test_conversation_id_follows_session_from_events(
        self, tracer: Any, exporter: InMemorySpanExporter
    ) -> None:
        observer = TracingExecutorObserver(tracer, _info(session_id=None))
        observer.on_event(
            AgentEvent(type="text_delta", content="hi", session_id="s-new")
        )
        observer.finish(None)

        (span,) = _agent_spans(exporter)
        assert span.attributes is not None
        assert span.attributes[CONVERSATION] == "s-new"

    def test_omits_unavailable_attributes(
        self, tracer: Any, exporter: InMemorySpanExporter
    ) -> None:
        info = _info(session_id=None, description=None)
        TracingExecutorObserver(tracer, info).finish(None)

        (span,) = _agent_spans(exporter)
        assert span.attributes is not None
        assert CONVERSATION not in span.attributes
        assert DESCRIPTION not in span.attributes

    def test_nested_invocation_is_not_root(
        self, tracer: Any, exporter: InMemorySpanExporter
    ) -> None:
        with agent_invocation_scope():
            TracingExecutorObserver(tracer, _info()).finish(None)

        (span,) = _agent_spans(exporter)
        assert span.attributes is not None
        assert ROOT not in span.attributes


class TestWorkflowSpans:
    def test_run_span_sets_description_and_root(
        self, tracer: Any, exporter: InMemorySpanExporter
    ) -> None:
        _run(WorkflowRunWrapper(tracer), _Runner())

        (span,) = _agent_spans(exporter)
        assert span.attributes is not None
        assert span.attributes[DESCRIPTION] == "Answers billing questions"
        assert span.attributes[ROOT] is True
        assert CONVERSATION not in span.attributes

    def test_run_span_conversation_id_from_session_context(
        self, tracer: Any, exporter: InMemorySpanExporter
    ) -> None:
        with using_session("sess-42"):
            _run(WorkflowRunWrapper(tracer), _Runner())

        (span,) = _agent_spans(exporter)
        assert span.attributes is not None
        assert span.attributes[CONVERSATION] == "sess-42"

    def test_agent_invoked_inside_an_invocation_is_not_root(
        self, tracer: Any, exporter: InMemorySpanExporter
    ) -> None:
        wrapper = WorkflowRunWrapper(tracer)
        inner_runner = _Runner()
        outer_runner = _Runner(inner=lambda: _run(wrapper, inner_runner))

        _run(wrapper, outer_runner)

        inner, outer = _agent_spans(exporter)  # inner span ends first
        assert inner.attributes is not None and outer.attributes is not None
        assert outer.attributes[ROOT] is True
        assert ROOT not in inner.attributes

    def test_monitor_span_sets_description_and_root(
        self, tracer: Any, exporter: InMemorySpanExporter
    ) -> None:
        WorkflowMonitorWrapper(tracer)(
            _Runner.run_and_monitor_workflow_sync,
            _Runner(),
            (_Agent().workflow, {"task": "hi"}),
            {},
        )

        (span,) = _agent_spans(exporter)
        assert span.attributes is not None
        assert span.attributes[DESCRIPTION] == "Answers billing questions"
        assert span.attributes[ROOT] is True


class TestHelpers:
    def test_root_outside_any_invocation(self) -> None:
        assert is_root_agent_invocation() is True

    def test_scope_marks_nested_and_restores(self) -> None:
        with agent_invocation_scope():
            assert is_root_agent_invocation() is False
        assert is_root_agent_invocation() is True

    def test_current_invoke_agent_span_marks_nested(self, tracer: Any) -> None:
        with tracer.start_as_current_span(
            "invoke_agent a", attributes={"gen_ai.operation.name": "invoke_agent"}
        ):
            assert is_root_agent_invocation() is False
        with tracer.start_as_current_span(
            "execute_tool t", attributes={"gen_ai.operation.name": "execute_tool"}
        ):
            assert is_root_agent_invocation() is True

    def test_description_prefers_explicit_description_over_goal(self) -> None:
        agent = SimpleNamespace(
            description="explicit", profile=SimpleNamespace(goal="goal")
        )
        assert resolve_agent_description(agent) == "explicit"
        assert (
            resolve_agent_description(
                SimpleNamespace(profile=SimpleNamespace(goal="g"))
            )
            == "g"
        )
        assert resolve_agent_description(SimpleNamespace()) is None
