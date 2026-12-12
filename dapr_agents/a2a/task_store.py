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

import asyncio
import logging
from typing import Any, Callable, List, Optional

from a2a.helpers.proto_helpers import new_text_artifact, new_text_part
from a2a.server.context import ServerCallContext
from a2a.server.tasks import InMemoryTaskStore, TaskStore
from a2a.types.a2a_pb2 import (
    ListTasksRequest,
    ListTasksResponse,
    Task,
    TaskState,
)
from a2a.utils.constants import TERMINAL_TASK_STATES
from google.protobuf.json_format import MessageToDict, ParseDict

from dapr_agents.a2a.workflow_status import workflow_outcome

logger = logging.getLogger(__name__)

_INDEX_KEY = "index"


def _set_response(task: Task, text: str) -> None:
    """Make the workflow output the ``response`` artifact of the task."""
    for artifact in task.artifacts:
        if artifact.name == "response":
            # Text that was streamed before the process stopped, or before a
            # question, is not the answer.
            del artifact.parts[:]
            artifact.parts.append(new_text_part(text))
            return
    task.artifacts.append(new_text_artifact(name="response", text=text))


class DaprStateTaskStore(TaskStore):
    """
    Keeps A2A tasks in a Dapr state store.

    The A2A SDK answers ``GetTask`` from its task store only. A task whose
    process stopped would stay ``working`` there for ever, so ``get`` reads
    the workflow state for an unfinished task that no executor in this
    process follows, and writes the result back. This includes a task that
    waits for an answer (``input-required``): its workflow can end with no
    answer from the A2A client, for example when the question times out.
    """

    def __init__(
        self,
        *,
        store: Any,
        workflow_client: Any = None,
        is_active: Optional[Callable[[str], bool]] = None,
        key_prefix: str = "a2a:task:",
    ) -> None:
        """
        Args:
            store: A ``StateStoreService`` (``load``, ``save``, ``delete``).
            workflow_client: Workflow client used to read a workflow state.
                When omitted, tasks are returned as they were saved.
            is_active: Returns True when an executor in this process still
                follows the workflow of a task id.
            key_prefix: Prefix of the state keys.
        """
        self._store = store
        self._workflow_client = workflow_client
        self._is_active = is_active or (lambda _task_id: False)
        self._key_prefix = key_prefix

    def _key(self, task_id: str) -> str:
        return f"{self._key_prefix}{task_id}"

    def _load_index(self) -> List[str]:
        data = self._store.load(key=self._key(_INDEX_KEY), default={}) or {}
        return list(data.get("ids", []))

    def _save_sync(self, task: Task) -> None:
        self._store.save(key=self._key(task.id), value=MessageToDict(task))
        ids = self._load_index()
        if task.id not in ids:
            ids.append(task.id)
            self._store.save(key=self._key(_INDEX_KEY), value={"ids": ids})

    def _load_sync(self, task_id: str) -> Optional[Task]:
        data = self._store.load(key=self._key(task_id), default=None)
        if not data:
            return None
        return ParseDict(data, Task())

    def _delete_sync(self, task_id: str) -> None:
        self._store.delete(key=self._key(task_id))
        ids = self._load_index()
        if task_id in ids:
            ids.remove(task_id)
            self._store.save(key=self._key(_INDEX_KEY), value={"ids": ids})

    def _reconcile_sync(self, task: Task) -> Task:
        """Copy the result of a finished workflow to an unfinished task."""
        if (
            self._workflow_client is None
            or task.status.state in TERMINAL_TASK_STATES
            or self._is_active(task.id)
        ):
            return task
        try:
            state = self._workflow_client.get_workflow_state(
                task.id, fetch_payloads=True
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"Could not read workflow state for task {task.id}: {exc}")
            return task
        outcome = workflow_outcome(state)
        if outcome is None:
            return task
        task_state, text = outcome
        task.status.state = task_state  # type: ignore[assignment]
        task.status.timestamp.GetCurrentTime()
        # A question that the task waited on is closed now.
        task.status.ClearField("message")
        if task_state == TaskState.TASK_STATE_COMPLETED:
            _set_response(task, text)
        self._save_sync(task)
        return task

    async def save(self, task: Task, context: ServerCallContext) -> None:
        """Save or update a task."""
        await asyncio.to_thread(self._save_sync, task)

    async def get(self, task_id: str, context: ServerCallContext) -> Optional[Task]:
        """Return a task by id, with the workflow result if it finished."""
        task = await asyncio.to_thread(self._load_sync, task_id)
        if task is None:
            return None
        return await asyncio.to_thread(self._reconcile_sync, task)

    async def list(
        self, params: ListTasksRequest, context: ServerCallContext
    ) -> ListTasksResponse:
        """List tasks with the filters and pages of the in-memory store."""
        scratch = InMemoryTaskStore()
        for task_id in await asyncio.to_thread(self._load_index):
            task = await self.get(task_id, context)
            if task is not None:
                await scratch.save(task, context)
        return await scratch.list(params, context)

    async def delete(self, task_id: str, context: ServerCallContext) -> None:
        """Delete a task by id."""
        await asyncio.to_thread(self._delete_sync, task_id)
