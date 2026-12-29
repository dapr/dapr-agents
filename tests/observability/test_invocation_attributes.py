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

import asyncio
import contextvars

import pytest
from opentelemetry import context as context_api
from openinference.instrumentation import using_session
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from dapr_agents.agents.executors import AgentEvent
from dapr_agents.agents.executors.observer import (
    ExecutorRunInfo,
    resolve_agent_description,
)
from dapr_agents.observability.utils import (
    agent_invocation_scope,
    is_root_agent_invocation,
)
from dapr_agents.observability.wrappers.executor import TracingExecutorObserver
from dapr_agents.observability.wrappers.workflow_task import (
    WorkflowActivityRegistrationWrapper,
)
from dapr_agents.observability.wrappers.workflow import (
    WORKFLOW_RUN_SUPPRESSION_KEY,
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


@pytest.fixture(autouse=True)
def _isolated_invocation_context() -> Any:
    """Run each test in a clean context.

    ``TracingExecutorObserver`` attaches the invocation marker until
    ``finish()``. If a test fails before finishing, the marker would otherwise
    leak into later tests on the same thread and hide the real failure.
    """
    token = context_api.attach(context_api.Context())
    try:
        assert is_root_agent_invocation() is True
        yield
    finally:
        context_api.detach(token)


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

    async def run_workflow_async(
        self, workflow: Any, payload: Any = None, detach: bool = False
    ) -> str:
        return "done"


def _agent_spans(exporter: InMemorySpanExporter) -> List[ReadableSpan]:
    return [
        s
        for s in exporter.get_finished_spans()
        if s.attributes and s.attributes.get("gen_ai.operation.name") == "invoke_agent"
    ]


def _run(wrapper: WorkflowRunWrapper, runner: _Runner) -> None:
    wrapper(_Runner.run_workflow, runner, (_Agent().workflow, {"task": "hi"}), {})


_REAL_STORE_CONTEXT = WorkflowRunWrapper._store_context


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


class TestAsyncConversationTiming:
    def _monitor(self, tracer: Any) -> Any:
        wrapper = WorkflowMonitorWrapper(tracer)
        runner = _Runner()
        return lambda: wrapper(
            _Runner.run_workflow_async,
            runner,
            (_Agent().workflow, {"task": "hi"}),
            {},
        )

    def test_session_is_read_when_the_coroutine_runs(
        self, tracer: Any, exporter: InMemorySpanExporter
    ) -> None:
        with using_session("session-a"):
            coroutine = self._monitor(tracer)()

        async def await_in_b() -> None:
            with using_session("session-b"):
                await coroutine

        asyncio.run(await_in_b())

        (span,) = _agent_spans(exporter)
        assert span.attributes is not None
        assert span.attributes[CONVERSATION] == "session-b"
        assert span.attributes["session.id"] == "session-b"

    def test_session_available_only_at_await_time_is_recorded(
        self, tracer: Any, exporter: InMemorySpanExporter
    ) -> None:
        coroutine = self._monitor(tracer)()

        async def await_in_session() -> None:
            with using_session("late"):
                await coroutine

        asyncio.run(await_in_session())

        (span,) = _agent_spans(exporter)
        assert span.attributes is not None
        assert span.attributes[CONVERSATION] == "late"

    def test_session_at_creation_is_not_kept_when_awaited_outside(
        self, tracer: Any, exporter: InMemorySpanExporter
    ) -> None:
        with using_session("early"):
            coroutine = self._monitor(tracer)()

        asyncio.run(coroutine)

        (span,) = _agent_spans(exporter)
        assert span.attributes is not None
        assert CONVERSATION not in span.attributes


class TestHelpers:
    def test_root_outside_any_invocation(self) -> None:
        assert is_root_agent_invocation() is True

    def test_scope_marks_nested_and_restores(self) -> None:
        with agent_invocation_scope():
            assert is_root_agent_invocation() is False
        assert is_root_agent_invocation() is True

    def test_current_span_is_not_inspected(self, tracer: Any) -> None:
        # The marker is authoritative; a bare invoke_agent span is not enough.
        with tracer.start_as_current_span(
            "invoke_agent a", attributes={"gen_ai.operation.name": "invoke_agent"}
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


class TestExecutorScope:
    def test_observer_marks_its_run_as_an_invocation(
        self, tracer: Any, exporter: InMemorySpanExporter
    ) -> None:
        observer = TracingExecutorObserver(tracer, _info())
        # An agent started from one of the executor's tools is nested.
        assert is_root_agent_invocation() is False
        observer.finish(None)
        assert is_root_agent_invocation() is True

    def test_scope_released_when_run_fails(
        self, tracer: Any, exporter: InMemorySpanExporter
    ) -> None:
        observer = TracingExecutorObserver(tracer, _info())
        observer.finish(RuntimeError("boom"))
        assert is_root_agent_invocation() is True

    def test_agent_started_inside_executor_run_is_not_root(
        self, tracer: Any, exporter: InMemorySpanExporter
    ) -> None:
        observer = TracingExecutorObserver(tracer, _info())
        _run(WorkflowRunWrapper(tracer), _Runner())
        observer.finish(None)

        inner, outer = _agent_spans(exporter)
        assert inner.attributes is not None and outer.attributes is not None
        assert ROOT not in inner.attributes
        assert outer.attributes[ROOT] is True


class TestActivityScope:
    def test_executor_inside_task_activity_is_not_root(
        self, tracer: Any, exporter: InMemorySpanExporter
    ) -> None:
        def run_executor(ctx: Any, payload: Any) -> str:
            TracingExecutorObserver(tracer, _info()).finish(None)
            return "ok"

        wrapped = WorkflowActivityRegistrationWrapper(tracer)._wrap_activity(
            run_executor
        )
        wrapped(SimpleNamespace(instance_id="wf-1"), {})

        executor_span = next(
            s for s in _agent_spans(exporter) if s.name == "invoke_agent assistant"
        )
        assert executor_span.attributes is not None
        assert ROOT not in executor_span.attributes
        assert is_root_agent_invocation() is True  # scope released afterwards

    def test_llm_activity_does_not_mark_an_invocation(
        self, tracer: Any, exporter: InMemorySpanExporter
    ) -> None:
        seen: List[bool] = []

        def call_llm(ctx: Any, payload: Any) -> str:
            seen.append(is_root_agent_invocation())
            return "ok"

        wrapped = WorkflowActivityRegistrationWrapper(tracer)._wrap_activity(call_llm)
        wrapped(SimpleNamespace(instance_id="wf-1"), {})
        assert seen == [True]


class TestAsyncRootTiming:
    def _monitor(self, tracer: Any) -> Any:
        wrapper = WorkflowMonitorWrapper(tracer)
        runner = _Runner()
        return lambda: wrapper(
            _Runner.run_workflow_async,
            runner,
            (_Agent().workflow, {"task": "hi"}),
            {},
        )

    def test_coroutine_created_outside_but_awaited_inside_is_not_root(
        self, tracer: Any, exporter: InMemorySpanExporter
    ) -> None:
        coroutine = self._monitor(tracer)()

        async def await_inside() -> None:
            with agent_invocation_scope():
                await coroutine

        asyncio.run(await_inside())

        (span,) = _agent_spans(exporter)
        assert span.attributes is not None
        assert ROOT not in span.attributes

    def test_coroutine_created_inside_but_awaited_outside_is_root(
        self, tracer: Any, exporter: InMemorySpanExporter
    ) -> None:
        with agent_invocation_scope():
            coroutine = self._monitor(tracer)()

        asyncio.run(coroutine)

        (span,) = _agent_spans(exporter)
        assert span.attributes is not None
        assert span.attributes[ROOT] is True


class TestAsyncSuppression:
    def test_async_monitor_suppresses_nested_run_wrapper_and_detaches(
        self, tracer: Any, exporter: InMemorySpanExporter
    ) -> None:
        seen_suppression: List[Any] = []
        run_wrapper = WorkflowRunWrapper(tracer)
        monitor_wrapper = WorkflowMonitorWrapper(tracer)

        class _NestedRunner:
            name = "agent"

            def run_workflow(
                self, workflow: Any, input: Any = None, **kwargs: Any
            ) -> str:
                seen_suppression.append(
                    context_api.get_value(WORKFLOW_RUN_SUPPRESSION_KEY)
                )
                return "ok"

            async def run_workflow_async(
                self,
                workflow: Any,
                input: Any = None,
                detach: bool = False,
                **kwargs: Any,
            ) -> str:
                return run_wrapper(
                    _NestedRunner.run_workflow, self, (workflow, input), kwargs
                )

        runner = _NestedRunner()
        coroutine = monitor_wrapper(
            _NestedRunner.run_workflow_async,
            runner,
            (_Agent().workflow, {"task": "hi"}),
            {},
        )
        # Returning the unawaited coroutine must not leave suppression leaked.
        assert context_api.get_value(WORKFLOW_RUN_SUPPRESSION_KEY) is None

        result = asyncio.run(coroutine)
        assert result == "ok"
        assert seen_suppression == [True]
        assert context_api.get_value(WORKFLOW_RUN_SUPPRESSION_KEY) is None

        spans = _agent_spans(exporter)
        assert len(spans) == 1
        assert spans[0].attributes is not None
        assert spans[0].attributes["workflow.operation"] == "run_and_wait"

    def test_async_monitor_preserves_activity_span_parentage(
        self,
        tracer: Any,
        exporter: InMemorySpanExporter,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Undo the autouse stub: this test exercises the real context storage.
        monkeypatch.setattr(
            WorkflowRunWrapper, "_store_context", staticmethod(_REAL_STORE_CONTEXT)
        )
        run_wrapper = WorkflowRunWrapper(tracer)
        monitor_wrapper = WorkflowMonitorWrapper(tracer)

        def call_llm(ctx: Any, payload: Any) -> str:
            return "reply"

        wrapped_activity = WorkflowActivityRegistrationWrapper(tracer)._wrap_activity(
            call_llm
        )

        class _ParentingRunner:
            name = "agent"

            def run_workflow(
                self, workflow: Any, input: Any = None, **kwargs: Any
            ) -> str:
                return "wf-parent-test"

            async def run_workflow_async(
                self,
                workflow: Any,
                input: Any = None,
                detach: bool = False,
                **kwargs: Any,
            ) -> str:
                instance_id = run_wrapper(
                    _ParentingRunner.run_workflow, self, (workflow, input), kwargs
                )
                # Run the activity in a separate thread with no ambient OTel
                # context so it must resolve the stored workflow context.
                await asyncio.to_thread(
                    contextvars.Context().run,
                    wrapped_activity,
                    SimpleNamespace(instance_id=instance_id),
                    {},
                )
                return instance_id

        runner = _ParentingRunner()
        asyncio.run(
            monitor_wrapper(
                _ParentingRunner.run_workflow_async,
                runner,
                (_Agent().workflow, {"task": "hi"}),
                {},
            )
        )

        monitor_spans = _agent_spans(exporter)
        assert len(monitor_spans) == 1
        monitor_span = monitor_spans[0]
        all_spans = exporter.get_finished_spans()
        activity_spans = [s for s in all_spans if s.name == "WorkflowActivity.call_llm"]
        assert len(activity_spans) == 1
        activity_span = activity_spans[0]
        assert monitor_span.context is not None
        assert activity_span.context is not None
        assert activity_span.context.trace_id == monitor_span.context.trace_id
        assert activity_span.parent is not None
        assert activity_span.parent.span_id == monitor_span.context.span_id

    def test_async_monitor_detaches_suppression_on_error(self, tracer: Any) -> None:
        monitor_wrapper = WorkflowMonitorWrapper(tracer)

        class _FailingRunner:
            name = "agent"

            async def run_workflow_async(
                self,
                workflow: Any,
                input: Any = None,
                detach: bool = False,
                **kwargs: Any,
            ) -> str:
                assert context_api.get_value(WORKFLOW_RUN_SUPPRESSION_KEY) is True
                raise RuntimeError("boom")

        runner = _FailingRunner()
        coroutine = monitor_wrapper(
            _FailingRunner.run_workflow_async,
            runner,
            (_Agent().workflow, {"task": "hi"}),
            {},
        )
        with pytest.raises(RuntimeError, match="boom"):
            asyncio.run(coroutine)
        assert context_api.get_value(WORKFLOW_RUN_SUPPRESSION_KEY) is None
