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
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from a2a.helpers.proto_helpers import new_task, new_text_part
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events.event_queue_v2 import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types.a2a_pb2 import TaskState
from a2a.utils.errors import InvalidParamsError, UnsupportedOperationError

from dapr_agents.a2a.workflow_status import workflow_outcome
from dapr_agents.streaming.keys import USER_INPUT_EVENT_PREFIX
from dapr_agents.tool.workflow.ask_user_tool import ASK_USER_ANSWER_MAX_LEN
from dapr_agents.types.streaming import AgentStreamChunk, StreamChunkType

logger = logging.getLogger(__name__)

#: Id of the artifact that holds the agent's answer.
RESPONSE_ARTIFACT_ID = "response"

#: ``(task_state, text, streamed)`` of a finished workflow.
_Finished = Tuple[int, str, Optional[str]]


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
        self._sessions: Dict[str, _StreamSession] = {}

    def is_active(self, task_id: str) -> bool:
        """Return True while this process follows the workflow of ``task_id``."""
        return task_id in self._active_task_ids

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        """
        Run the agent workflow for a new task, or give it the client's answer.

        The first message of a task starts the workflow. A later message is
        the answer to a question that the agent asked with ``ask_user``.
        """
        task_id = context.task_id
        context_id = context.context_id
        if not task_id or not context_id or context.message is None:
            raise InvalidParamsError(message="The request has no message.")
        text = context.get_user_input()
        updater = TaskUpdater(event_queue, task_id, context_id)

        if context.current_task is not None:
            await self._answer(context, updater, text)
            return
        if not text:
            raise InvalidParamsError(message="The message has no text part.")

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
            if self._streaming:
                await updater.start_work()
                session = _StreamSession(
                    self._runner.run_stream(
                        self._agent,
                        payload={"task": text},
                        instance_id=task_id,
                    ),
                    _ChunkForwarder(task_id, updater),
                )
                outcome = await self._follow(task_id, session, first=True)
                await self._report(task_id, updater, session, outcome)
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
                await self._finish(updater, (task_state, result, None))
        finally:
            self._active_task_ids.discard(task_id)

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Terminate the workflow of the task and report the task as canceled."""
        task_id = context.task_id
        context_id = context.context_id
        if not task_id or not context_id:
            raise InvalidParamsError(message="The request has no task id.")
        await self._drop_session(task_id)
        await asyncio.to_thread(
            self._runner.workflow_client().terminate_workflow,
            task_id,
            output="Canceled by the A2A client",
        )
        mark_terminated = getattr(self._agent, "mark_workflow_terminated", None)
        if callable(mark_terminated):
            await asyncio.to_thread(mark_terminated, task_id)
        await TaskUpdater(event_queue, task_id, context_id).cancel()

    async def _answer(
        self, context: RequestContext, updater: TaskUpdater, text: str
    ) -> None:
        """
        Give the text of a later message to the question that the task waits on.

        The client sends only the text. The request id and the workflow
        instance of the question come from the agent's own record.
        """
        task_id = str(context.task_id)
        current = context.current_task
        if (
            current is None
            or current.status.state != TaskState.TASK_STATE_INPUT_REQUIRED
        ):
            raise UnsupportedOperationError(
                message="The task does not wait for an answer."
            )
        session = self._sessions.get(task_id)
        question = await self._open_question(task_id, session)
        if question is not None and not text:
            await updater.requires_input(
                updater.new_agent_message(
                    [new_text_part("The answer must have a text part.")]
                )
            )
            return
        if question is not None and len(text) > ASK_USER_ANSWER_MAX_LEN:
            await updater.requires_input(
                updater.new_agent_message(
                    [
                        new_text_part(
                            "The answer is longer than "
                            f"{ASK_USER_ANSWER_MAX_LEN} characters."
                        )
                    ]
                )
            )
            return

        if session is not None:
            await session.stop_watch()
            session.forwarder.updater = updater
        self._active_task_ids.add(task_id)
        try:
            if question is None:
                # The question is closed (it timed out, or it was answered on
                # another route). The workflow continues without this message.
                await updater.start_work(
                    updater.new_agent_message(
                        [
                            new_text_part(
                                "The question is closed. The message was not used."
                            )
                        ]
                    )
                )
            else:
                await asyncio.to_thread(
                    self._runner.workflow_client().raise_workflow_event,
                    instance_id=str(question.get("target_instance_id") or task_id),
                    event_name=f"{USER_INPUT_EVENT_PREFIX}:{question['request_id']}",
                    data=text,
                )
                if session is not None:
                    session.question = None
                await updater.start_work()
            outcome = await self._follow(task_id, session, first=False)
            await self._report(task_id, updater, session, outcome)
        finally:
            self._active_task_ids.discard(task_id)

    async def _open_question(
        self, task_id: str, session: Optional["_StreamSession"]
    ) -> Optional[Dict[str, Any]]:
        """
        Return the ``ask_user`` question that the task waits on, if it is open.

        The agent keeps its open questions in its workflow state, so this
        works after a restart. When that record cannot be read, the question
        that this process saw on the stream is used.
        """
        seen = session.question if session is not None else None
        recorded = await asyncio.to_thread(self._recorded_questions, task_id)
        if recorded is None:
            return seen
        if seen is not None:
            for question in recorded:
                if question.get("request_id") == seen.get("request_id"):
                    return question
            return None
        return recorded[-1] if recorded else None

    def _recorded_questions(self, task_id: str) -> Optional[List[Dict[str, Any]]]:
        """Read the open questions of the workflow, or None if there is no record."""
        infra = getattr(self._agent, "_infra", None)
        get_state = getattr(infra, "get_state", None)
        if not callable(get_state):
            return None
        try:
            entry = get_state(task_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "A2A task %s: could not read the open questions: %s", task_id, exc
            )
            return None
        pending = getattr(entry, "pending_inputs", None) or {}
        return [
            dict(question)
            for question in pending.values()
            if isinstance(question, dict) and question.get("request_id")
        ]

    async def _report(
        self,
        task_id: str,
        updater: TaskUpdater,
        session: Optional["_StreamSession"],
        outcome: Union[Dict[str, Any], _Finished],
    ) -> None:
        """Report a question as ``input-required``, or the end of the task."""
        if isinstance(outcome, dict) and session is not None:
            # The stream stays open. The next message of the client continues
            # it. If the workflow ends before that, the watch closes it.
            session.question = outcome
            self._sessions[task_id] = session
            session.watch = asyncio.create_task(self._watch_parked(task_id, session))
            await updater.requires_input(
                updater.new_agent_message(
                    [new_text_part(str(outcome.get("question") or ""))]
                )
            )
            return
        await self._drop_session(task_id, session)
        if not isinstance(outcome, dict):
            await self._finish(updater, outcome)

    async def _finish(self, updater: TaskUpdater, outcome: _Finished) -> None:
        """Report the result of a finished workflow on the task."""
        task_state, result, _ = outcome
        if task_state == TaskState.TASK_STATE_COMPLETED:
            # Chunks are best effort. The workflow output is the answer, so
            # it always replaces the streamed artifact: the stored task then
            # holds the answer as one part, not one part for each chunk.
            # The artifact id is fixed: text that was streamed before a
            # restart is replaced too.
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

    async def _watch_parked(self, task_id: str, session: "_StreamSession") -> None:
        """
        Close the stream of a task that waits for an answer when its workflow ends.

        The workflow can end with no answer from the A2A client: the question
        can time out, or the workflow can be terminated. The task store then
        copies the result to the task on the next read.
        """
        await self._wait_for_workflow(task_id)
        session.watch = None
        await self._drop_session(task_id, session)

    async def _drop_session(
        self, task_id: str, session: Optional["_StreamSession"] = None
    ) -> None:
        """Forget the stream of a task and close it."""
        stored = self._sessions.get(task_id)
        if stored is not None and (session is None or stored is session):
            del self._sessions[task_id]
        for item in (stored, session):
            if item is not None:
                await item.aclose()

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

    async def _follow(
        self,
        task_id: str,
        session: Optional["_StreamSession"],
        *,
        first: bool,
    ) -> Union[Dict[str, Any], _Finished]:
        """
        Follow the workflow until it is finished or the agent asks a question.

        The stream and the workflow state are followed together, because a
        failed or terminated workflow does not always end the stream. With no
        stream (after a restart), only the workflow state is read.

        Args:
            task_id: The task id, which is the workflow instance id.
            session: The stream of the task, if this process has it.
            first: True for the message that starts the workflow.

        Returns:
            The ``event_data`` of the question, or ``(task_state, text,
            streamed)``. ``streamed`` is the text of the last turn that was
            sent as artifact chunks, or ``None``.
        """
        stream: Optional[asyncio.Task[Optional[Dict[str, Any]]]] = None
        if session is not None and session.chunks is not None:
            stream = asyncio.create_task(session.forward())
        poll = asyncio.create_task(self._wait_for_workflow(task_id))
        tasks = [task for task in (stream, poll) if task is not None]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            if stream is not None and stream.done():
                error = stream.exception()
                if error is not None:
                    if first and not await self._workflow_exists(task_id):
                        # The workflow was not scheduled. There is no result
                        # to wait for.
                        raise error
                elif stream.result() is not None and not poll.done():
                    return stream.result() or {}
            task_state, result = await poll
            if stream is not None and not stream.done():
                await asyncio.wait({stream}, timeout=self._stream_drain_seconds)
            if stream is not None and stream.done() and stream.exception() is not None:
                # The workflow result is the answer; a broken stream only
                # loses the text that was not sent yet.
                logger.warning(
                    "A2A task %s: the stream ended with an error: %s",
                    task_id,
                    stream.exception(),
                )
            streamed = session.forwarder.streamed if session is not None else None
            return task_state, result, streamed
        finally:
            for pending in tasks:
                if not pending.done():
                    pending.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _workflow_exists(self, instance_id: str) -> bool:
        """Return True when Dapr has a workflow with this instance id."""
        state = await asyncio.to_thread(
            self._runner.workflow_client().get_workflow_state,
            instance_id,
            fetch_payloads=False,
        )
        return state is not None


class _StreamSession:
    """
    The stream of one task.

    It is kept between two messages of the A2A client while the task waits
    for an answer, so that the text after the answer is streamed too.
    """

    def __init__(self, chunks: Any, forwarder: "_ChunkForwarder") -> None:
        self.chunks: Any = chunks
        self.forwarder = forwarder
        self.question: Optional[Dict[str, Any]] = None
        self.watch: Optional[asyncio.Task[None]] = None

    async def forward(self) -> Optional[Dict[str, Any]]:
        """
        Send the chunks of the stream to the forwarder.

        Returns:
            The ``event_data`` of a question for the user, with the stream
            left open, or ``None`` when the stream is at its end.
        """
        chunks = self.chunks
        if chunks is None:
            return None
        try:
            async for chunk in chunks:
                question = await self.forwarder.handle(chunk)
                if question is not None:
                    return question
        except BaseException:
            # A stream that failed or was cancelled cannot be read again.
            await self.aclose()
            raise
        await self.aclose()
        return None

    async def stop_watch(self) -> None:
        """Stop the task that waits for the end of the workflow, if any."""
        watch, self.watch = self.watch, None
        if watch is not None and watch is not asyncio.current_task():
            watch.cancel()
            await asyncio.gather(watch, return_exceptions=True)

    async def aclose(self) -> None:
        """Close the stream."""
        await self.stop_watch()
        chunks, self.chunks = self.chunks, None
        aclose = getattr(chunks, "aclose", None)
        if callable(aclose):
            try:
                await aclose()
            except Exception as exc:  # noqa: BLE001
                logger.debug("Could not close the agent stream: %s", exc)


class _ChunkForwarder:
    """
    Turns the stream chunks of one workflow into A2A task events.

    Only the chunks of the agent that owns the task are used. Text is sent as
    chunks of one artifact. A new turn starts the artifact again, so that at
    the end the artifact holds the text of the last turn, which is the answer.
    """

    def __init__(self, task_id: str, updater: TaskUpdater) -> None:
        self._task_id = task_id
        self.updater = updater
        self._turn: Optional[int] = None
        self.streamed: Optional[str] = None

    async def handle(self, chunk: AgentStreamChunk) -> Optional[Dict[str, Any]]:
        """
        Forward one chunk.

        Returns:
            The ``event_data`` of the chunk when the agent asks the user a
            question, else ``None``.
        """
        if chunk.depth != 0 or chunk.workflow_instance_id != self._task_id:
            return None
        if chunk.type is StreamChunkType.CONTENT_DELTA:
            content = chunk.delta.content if chunk.delta else None
            if not content:
                return None
            same_turn = self.streamed is not None and chunk.turn == self._turn
            await self.updater.add_artifact(
                [new_text_part(content)],
                artifact_id=RESPONSE_ARTIFACT_ID,
                name="response",
                append=same_turn,
            )
            self.streamed = (self.streamed or "") + content if same_turn else content
            self._turn = chunk.turn
        elif chunk.type is StreamChunkType.USER_INPUT_REQUESTED:
            question = dict(chunk.event_data or {})
            if question.get("request_id") and question.get("question"):
                return question
        elif chunk.type is StreamChunkType.ERROR:
            logger.warning(
                "A2A task %s: error chunk from the agent stream: %s",
                self._task_id,
                chunk.error,
            )
        return None
