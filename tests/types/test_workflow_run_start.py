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

"""Tests for WorkflowRunStart.from_activity.

The Dapr SDK is mocked for the test session (see tests/conftest.py), so the
propagated history is faked with the few members from_activity reads.
"""

from types import SimpleNamespace
from typing import Dict, List, Optional

from dapr_agents.types import WorkflowRunStart


def start_event(tags: Dict[str, str], execution_id: str = "exec-1") -> SimpleNamespace:
    started = SimpleNamespace(
        tags=tags,
        workflowInstance=SimpleNamespace(
            executionId=SimpleNamespace(value=execution_id)
        ),
    )
    return SimpleNamespace(
        HasField=lambda name: name == "executionStarted", executionStarted=started
    )


def other_event() -> SimpleNamespace:
    return SimpleNamespace(HasField=lambda name: False)


class FakeHistory:
    def __init__(self, events_by_instance: Dict[str, List[SimpleNamespace]]):
        self._events = events_by_instance

    def get_events_by_instance_id(self, instance_id: str) -> List[SimpleNamespace]:
        return self._events.get(instance_id, [])


def activity_ctx(
    history: Optional[FakeHistory], workflow_id: str = "run-1"
) -> SimpleNamespace:
    return SimpleNamespace(
        workflow_id=workflow_id, get_propagated_history=lambda: history
    )


def test_reads_the_runs_start_event():
    history = FakeHistory(
        {"run-1": [start_event({"team": "blue"}, "exec-9"), other_event()]}
    )

    start = WorkflowRunStart.from_activity(activity_ctx(history))

    assert start == WorkflowRunStart(
        instance_id="run-1", execution_id="exec-9", tags={"team": "blue"}
    )


def test_skips_events_before_the_start_event():
    history = FakeHistory({"run-1": [other_event(), start_event({"a": "1"})]})

    start = WorkflowRunStart.from_activity(activity_ctx(history))

    assert start is not None
    assert start.tags == {"a": "1"}


def test_none_without_propagated_history():
    assert WorkflowRunStart.from_activity(activity_ctx(None)) is None


def test_none_when_the_history_has_no_start_event():
    history = FakeHistory({"run-1": [other_event()]})

    assert WorkflowRunStart.from_activity(activity_ctx(history)) is None


def test_ignores_other_instances_start_events():
    history = FakeHistory({"parent": [start_event({"a": "1"})]})

    assert WorkflowRunStart.from_activity(activity_ctx(history)) is None
