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

"""``invoke_agent`` spans are in-process, so they must be INTERNAL.

The OTel GenAI semantic conventions reserve CLIENT for
``gen_ai.client.invoke_agent`` (calls to a remote agent service). Dapr agents
run in the instrumented process, which the spec maps to the INTERNAL span.
"""

from typing import Any, List

import pytest
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.trace import SpanKind

from dapr_agents.agents.executors.observer import ExecutorRunInfo
from dapr_agents.observability.wrappers.executor import TracingExecutorObserver
from dapr_agents.observability.wrappers.workflow import (
    WorkflowMonitorWrapper,
    WorkflowRunWrapper,
)


@pytest.fixture
def exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


@pytest.fixture
def tracer(exporter: InMemorySpanExporter) -> Any:
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider.get_tracer("test")


class _Runner:
    name = "assistant"

    def run_workflow(self, workflow: Any, payload: Any = None) -> str:
        return "instance-1"

    def run_and_monitor_workflow_sync(self, workflow: Any, payload: Any = None) -> str:
        return "done"


def _invoke_agent_spans(exporter: InMemorySpanExporter) -> List[ReadableSpan]:
    spans = [
        s
        for s in exporter.get_finished_spans()
        if s.attributes and s.attributes.get("gen_ai.operation.name") == "invoke_agent"
    ]
    assert spans, "no invoke_agent span was emitted"
    return spans


def test_executor_invoke_agent_span_is_internal(
    tracer: Any, exporter: InMemorySpanExporter
) -> None:
    info = ExecutorRunInfo(
        agent_name="assistant",
        executor_type="ClaudeAgentExecutor",
        instance_id="wf-1",
        round=1,
        session_id="s0",
        model="claude-x",
    )
    TracingExecutorObserver(tracer, info).finish(None)

    for span in _invoke_agent_spans(exporter):
        assert span.kind is SpanKind.INTERNAL


def test_workflow_run_invoke_agent_span_is_internal(
    tracer: Any, exporter: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    wrapper = WorkflowRunWrapper(tracer)
    monkeypatch.setattr(wrapper, "_store_context", lambda instance_id: None)
    runner = _Runner()

    wrapper(_Runner.run_workflow, runner, ("wf", {"task": "hi"}), {})

    for span in _invoke_agent_spans(exporter):
        assert span.kind is SpanKind.INTERNAL


def test_workflow_monitor_invoke_agent_span_is_internal(
    tracer: Any, exporter: InMemorySpanExporter
) -> None:
    wrapper = WorkflowMonitorWrapper(tracer)
    runner = _Runner()

    wrapper(_Runner.run_and_monitor_workflow_sync, runner, ("wf", {"task": "hi"}), {})

    for span in _invoke_agent_spans(exporter):
        assert span.kind is SpanKind.INTERNAL
