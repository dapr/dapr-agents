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
from typing import Any, Optional, Set

from a2a.helpers.proto_helpers import new_task, new_text_part
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events.event_queue_v2 import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types.a2a_pb2 import TaskState
from a2a.utils.errors import InvalidParamsError, UnsupportedOperationError

from dapr_agents.a2a.workflow_status import workflow_outcome
from dapr_agents.types.streaming import AgentStreamChunk, StreamChunkType

logger = logging.getLogger(__name__)

#: Id of the artifact that holds the agent's answer when the task is streamed.
RESPONSE_ARTIFACT_ID = "response"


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
        streaming: bool = False,
        stream_drain_seconds: float = 5.0,
    ) -> None:
        """
        Args:
            runner: The ``AgentRunner`` that hosts the agent.
            agent: The durable agent to run.
            poll_interval_seconds: Delay between two reads of the workflow state.
            streaming: Run the workflow with ``AgentRunner.run_stream`` and send
                the agent's text to the client while it is produced.
            stream_drain_seconds: How long to wait for the last chunks after the
                workflow is finished.
        """
        self._runner = runner
        self._agent = agent
        self._poll_interval_seconds = poll_interval_seconds
        self._streaming = streaming
        self._stream_drain_seconds = stream_drain_seconds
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
            streamed: Optional[str] = None
            if self._streaming:
                await updater.start_work()
                task_state, result, streamed = await self._run_streaming(
                    task_id, text, updater
                )
            else:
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
                # Chunks are best effort. The workflow output is the answer, so
                # it replaces the streamed artifact when the two are different.
                if streamed is None:
                    await updater.add_artifact([new_text_part(result)], name="response")
                elif streamed != result:
                    await updater.add_artifact(
                        [new_text_part(result)],
                        artifact_id=RESPONSE_ARTIFACT_ID,
                        name="response",
                        append=False,
                    )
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

    async def _run_streaming(
        self, task_id: str, text: str, updater: TaskUpdater
    ) -> tuple[int, str, Optional[str]]:
        """
        Run the workflow with ``run_stream`` and forward the agent's text.

        The stream and the workflow state are followed together, because a
        failed or terminated workflow does not always end the stream.

        Returns:
            ``(task_state, text, streamed)``. ``streamed`` is the text of the
            last turn that was sent as artifact chunks, or ``None``.
        """
        forwarder = _ChunkForwarder(task_id, updater)
        chunks = self._runner.run_stream(
            self._agent,
            payload={"task": text},
            instance_id=task_id,
        )
        stream = asyncio.create_task(self._forward(chunks, forwarder))
        poll = asyncio.create_task(self._wait_for_workflow(task_id))
        try:
            await asyncio.wait({stream, poll}, return_when=asyncio.FIRST_COMPLETED)
            if stream.done() and stream.exception() is not None:
                error = stream.exception()
                if error is not None and not await self._workflow_exists(task_id):
                    # The workflow was not scheduled. There is no result to
                    # wait for.
                    raise error
            task_state, result = await poll
            if not stream.done():
                await asyncio.wait({stream}, timeout=self._stream_drain_seconds)
            if stream.done() and stream.exception() is not None:
                # The workflow result is the answer; a broken stream only
                # loses the text that was not sent yet.
                logger.warning(
                    "A2A task %s: the stream ended with an error: %s",
                    task_id,
                    stream.exception(),
                )
            return task_state, result, forwarder.streamed
        finally:
            for pending in (stream, poll):
                if not pending.done():
                    pending.cancel()
            await asyncio.gather(stream, poll, return_exceptions=True)

    async def _workflow_exists(self, instance_id: str) -> bool:
        """Return True when Dapr has a workflow with this instance id."""
        state = await asyncio.to_thread(
            self._runner.workflow_client().get_workflow_state,
            instance_id,
            fetch_payloads=False,
        )
        return state is not None

    @staticmethod
    async def _forward(chunks: Any, forwarder: "_ChunkForwarder") -> None:
        """Send each chunk of the stream to the forwarder, then close the stream."""
        try:
            async for chunk in chunks:
                await forwarder.handle(chunk)
        finally:
            aclose = getattr(chunks, "aclose", None)
            if callable(aclose):
                await aclose()


class _ChunkForwarder:
    """
    Turns the stream chunks of one workflow into A2A task events.

    Only the chunks of the agent that owns the task are used. Text is sent as
    chunks of one artifact. A new turn starts the artifact again, so that at
    the end the artifact holds the text of the last turn, which is the answer.
    """

    def __init__(self, task_id: str, updater: TaskUpdater) -> None:
        self._task_id = task_id
        self._updater = updater
        self._turn: Optional[int] = None
        self.streamed: Optional[str] = None

    async def handle(self, chunk: AgentStreamChunk) -> None:
        if chunk.depth != 0 or chunk.workflow_instance_id != self._task_id:
            return
        if chunk.type is StreamChunkType.CONTENT_DELTA:
            content = chunk.delta.content if chunk.delta else None
            if not content:
                return
            same_turn = self.streamed is not None and chunk.turn == self._turn
            await self._updater.add_artifact(
                [new_text_part(content)],
                artifact_id=RESPONSE_ARTIFACT_ID,
                name="response",
                append=same_turn,
            )
            self.streamed = (self.streamed or "") + content if same_turn else content
            self._turn = chunk.turn
        elif chunk.type is StreamChunkType.USER_INPUT_REQUESTED:
            # The question is shown to the client. An answer over A2A is not
            # supported yet, so the task stays in the working state.
            question = str((chunk.event_data or {}).get("question") or "")
            if question:
                await self._updater.update_status(
                    TaskState.TASK_STATE_WORKING,
                    message=self._updater.new_agent_message([new_text_part(question)]),
                )
        elif chunk.type is StreamChunkType.ERROR:
            logger.warning(
                "A2A task %s: error chunk from the agent stream: %s",
                self._task_id,
                chunk.error,
            )
