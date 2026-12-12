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
from typing import Any, Set

from a2a.helpers.proto_helpers import new_task, new_text_part
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events.event_queue_v2 import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types.a2a_pb2 import TaskState
from a2a.utils.errors import InvalidParamsError, UnsupportedOperationError

from dapr_agents.a2a.workflow_status import workflow_outcome

logger = logging.getLogger(__name__)


class DurableAgentExecutor(AgentExecutor):
    """
    Runs a ``DurableAgent`` workflow for each A2A task.

    The workflow instance id is the A2A task id, so a task can be found in
    Dapr with the id that the A2A client holds.
    """

    def __init__(
        self,
        *,
        runner: Any,
        agent: Any,
        poll_interval_seconds: float = 1.0,
    ) -> None:
        """
        Args:
            runner: The ``AgentRunner`` that hosts the agent.
            agent: The durable agent to run.
            poll_interval_seconds: Delay between two reads of the workflow state.
        """
        self._runner = runner
        self._agent = agent
        self._poll_interval_seconds = poll_interval_seconds
        self._active_task_ids: Set[str] = set()

    def is_active(self, task_id: str) -> bool:
        """Return True while this process follows the workflow of ``task_id``."""
        return task_id in self._active_task_ids

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Start the agent workflow for a new task and report its result."""
        task_id = context.task_id
        context_id = context.context_id
        if not task_id or not context_id or context.message is None:
            raise InvalidParamsError(message="The request has no message.")
        if context.current_task is not None:
            raise UnsupportedOperationError(
                message="A second message for a task is not supported yet."
            )
        text = context.get_user_input()
        if not text:
            raise InvalidParamsError(message="The message has no text part.")

        updater = TaskUpdater(event_queue, task_id, context_id)
        await event_queue.enqueue_event(
            new_task(
                task_id,
                context_id,
                TaskState.TASK_STATE_SUBMITTED,
                history=[context.message],
            )
        )

        self._active_task_ids.add(task_id)
        try:
            await self._runner.run(
                self._agent,
                payload={"task": text},
                instance_id=task_id,
                wait=False,
                log=False,
            )
            await updater.start_work()
            task_state, result = await self._wait_for_workflow(task_id)
            if task_state == TaskState.TASK_STATE_COMPLETED:
                await updater.add_artifact([new_text_part(result)], name="response")
                await updater.complete()
            elif task_state == TaskState.TASK_STATE_CANCELED:
                await updater.cancel()
            else:
                await updater.failed(updater.new_agent_message([new_text_part(result)]))
        finally:
            self._active_task_ids.discard(task_id)

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Terminate the workflow of the task and report the task as canceled."""
        task_id = context.task_id
        context_id = context.context_id
        if not task_id or not context_id:
            raise InvalidParamsError(message="The request has no task id.")
        await asyncio.to_thread(
            self._runner.workflow_client().terminate_workflow,
            task_id,
            output="Canceled by the A2A client",
        )
        mark_terminated = getattr(self._agent, "mark_workflow_terminated", None)
        if callable(mark_terminated):
            await asyncio.to_thread(mark_terminated, task_id)
        await TaskUpdater(event_queue, task_id, context_id).cancel()

    async def _wait_for_workflow(self, instance_id: str) -> tuple[int, str]:
        """Read the workflow state until the workflow is finished."""
        while True:
            state = await asyncio.to_thread(
                self._runner.workflow_client().get_workflow_state,
                instance_id,
                fetch_payloads=True,
            )
            outcome = workflow_outcome(state)
            if outcome is not None:
                return outcome
            await asyncio.sleep(self._poll_interval_seconds)
