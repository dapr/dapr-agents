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

from __future__ import annotations

import json
from typing import Any, Optional, Tuple

from a2a.types.a2a_pb2 import TaskState

_TERMINAL_WORKFLOW_STATES = {
    "COMPLETED": TaskState.TASK_STATE_COMPLETED,
    "FAILED": TaskState.TASK_STATE_FAILED,
    "TERMINATED": TaskState.TASK_STATE_CANCELED,
}


def workflow_outcome(state: Any) -> Optional[Tuple[int, str]]:
    """
    Map a finished workflow to an A2A task state and a text.

    Args:
        state: A ``WorkflowState`` from the workflow client, or ``None``.

    Returns:
        ``(task_state, text)`` when the workflow is completed, failed or
        terminated; ``None`` while it still runs or when it is not found.
    """
    if state is None:
        return None
    status = getattr(state, "runtime_status", None)
    status_name = str(getattr(status, "name", status))
    task_state = _TERMINAL_WORKFLOW_STATES.get(status_name)
    if task_state is None:
        return None
    if task_state == TaskState.TASK_STATE_COMPLETED:
        return task_state, _output_text(getattr(state, "serialized_output", None))
    if task_state == TaskState.TASK_STATE_FAILED:
        details = getattr(state, "failure_details", None)
        message = getattr(details, "message", None)
        return task_state, str(message or "The agent workflow failed.")
    return task_state, "The agent workflow was terminated."


def _output_text(serialized_output: Any) -> str:
    """Return the assistant text of a serialized workflow output."""
    if serialized_output is None:
        return ""
    if not isinstance(serialized_output, str):
        return str(serialized_output)
    try:
        output = json.loads(serialized_output)
    except ValueError:
        return serialized_output
    if isinstance(output, dict):
        content = output.get("content")
        return content if isinstance(content, str) else json.dumps(output)
    return output if isinstance(output, str) else json.dumps(output)
