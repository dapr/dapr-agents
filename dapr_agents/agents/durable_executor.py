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

"""
``DurableAgent`` support for ``AgentExecutorBase`` runtimes.

``DurableExecutorMixin`` holds the executor branch of ``agent_workflow``
and the ``run_executor`` activity:

* Before every run the executor is bound (``AgentExecutorBase.bind``) to the
  agent's system prompt, ``max_iterations``, tools (including registry
  agents-as-tools and Dapr ``MCPServer`` tools, bridged so they can run in
  the activity), ``before_tool_call`` hooks and a ``DaprSessionStore`` on
  the agent's state store.
* A run that pauses on a tool call awaiting approval returns a
  ``PausedExecutorRun``. The workflow body then runs the normal approval
  flow (``_await_approval``: publish, wait for the external event or the
  timeout) and calls ``run_executor`` again with the decision under
  ``context[CONTEXT_TOOL_DECISIONS]``, repeating until the run completes.
  A rejection passes the approver's reason on to the executor.
* After ``execution.max_approval_rounds`` (default ``max_iterations``)
  approval rounds, a further paused call is rejected without asking a human
  and the run gets one last chance to finish. A call left paused after that,
  or by a workflow terminated while waiting, is rejected by the executor on
  the next run of the same session, before the new task is sent.

Delivery semantics: ``run_executor`` is an activity, so it runs at least
once. A retried attempt resumes the executor session saved by the previous
attempt (the task prompt is sent again), and tools that ran inside the
failed attempt may run again. Failures an executor marks as not retryable
(``METADATA_RETRYABLE``) fail the workflow instead of being retried. Workflow-backed tools reuse the child
workflow of the earlier attempt (their instance ids are deterministic).
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Any, Dict, Optional

import dapr.ext.workflow as wf

from dapr_agents.agents.executor_run import (
    ExecutorRunRecorder,
    LegacyExecutorRunRecorder,
    PausedExecutorRun,
    executor_failure,
)
from dapr_agents.agents.executors import (
    CONTEXT_TOOL_DECISIONS,
    AgentExecutorBase,
    arguments_digest,
    DaprSessionStore,
    DaprSessionStoreConfig,
    ToolCallDecision,
)
from dapr_agents.agents.executors.binding import ExecutorBinding
from dapr_agents.agents.executors.observer import (
    ExecutorRunInfo,
    ExecutorRunObserver,
    resolve_agent_description,
)
from dapr_agents.tool.workflow.activity_bridge import (
    ActivityToolContext,
    bridge_workflow_tools,
)
from dapr_agents.types import AgentError, WorkflowStateConflictError

logger = logging.getLogger(__name__)

_DENIED_REASON = "approval was not granted or timed out"
_LIMIT_REASON = (
    "the approval limit for this task was reached; do not request more tool "
    "calls that need approval"
)
_APPROVAL_LIMIT_MESSAGE = (
    "I reached the maximum number of tool approvals for this task before I "
    "could finish. Please try again with a narrower request."
)


def _resume_input(
    first_input: Dict[str, Any],
    paused: PausedExecutorRun,
    approved: bool,
    round_: int,
    reason: Optional[str] = None,
    *,
    supports_caller_session_alias: bool = False,
) -> Dict[str, Any]:
    """Build the ``run_executor`` input that resumes ``paused`` with a decision."""
    decision = ToolCallDecision(
        tool_call_id=paused.tool_call_id,
        approved=approved,
        reason=None if approved else (reason or _DENIED_REASON),
        arguments_digest=arguments_digest(paused.arguments),
    )
    context = dict(first_input.get("context") or {})
    context[CONTEXT_TOOL_DECISIONS] = {paused.tool_call_id: decision.to_dict()}
    resumed: Dict[str, Any] = {
        "task": None,
        "instance_id": first_input["instance_id"],
        "source": first_input.get("source"),
        "context": context,
        "round": round_,
    }
    # Resume the session the paused run reported, unless the executor maps the
    # caller's id to that same session (Claude derives a UUID from a non-UUID
    # id); then keep the caller's id, as the first run had it.
    caller_session = first_input.get("session_id")
    if supports_caller_session_alias:
        session_id = caller_session or paused.session_id
    else:
        session_id = paused.session_id or caller_session
    if session_id:
        resumed["session_id"] = session_id
    if "stream_context" in first_input:
        resumed["stream_context"] = first_input["stream_context"]
    return resumed


def _execution_session_id(agent_name: str, ctx: wf.DaprWorkflowContext) -> str:
    """
    Executor session id for the current workflow execution.

    Derived from the instance id and the workflow clock, so it is the same on
    every replay and retry of this execution and new for a later execution
    that reuses the instance id.
    """
    seed = f"dapr-agents:{agent_name}:{ctx.instance_id}:{ctx.current_utc_datetime.isoformat()}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, seed))


class DurableExecutorMixin:
    """Executor branch of ``DurableAgent`` (see module docs)."""

    # ------------------------------------------------------------------
    # Workflow body
    # ------------------------------------------------------------------
    def _executor_workflow(
        self,
        ctx: wf.DaprWorkflowContext,
        *,
        task: Optional[str],
        source: str,
        message: Dict[str, Any],
        stream_context: Optional[Dict[str, Any]] = None,
    ):
        """
        Drive ``run_executor`` until the run completes; ``yield from`` it.

        Every round is a recorded activity and approvals use deterministic
        ids, so the loop is replay-safe. Approval rounds are capped at
        ``execution.max_approval_rounds``; past the cap, one more paused call
        is rejected automatically.

        Returns:
            The final assistant message dict.
        """
        if not ctx.is_replaying:
            logger.debug(
                "Agent %s delegating to executor %s (instance=%s)",
                self.name,
                type(self.executor).__name__,
                ctx.instance_id,
            )
        first_input: Dict[str, Any] = {
            "task": task,
            "instance_id": ctx.instance_id,
            "source": source,
            # Caller-supplied session_id resumes a prior executor session.
            "session_id": message.get("session_id")
            or _execution_session_id(self.name, ctx),
        }
        if isinstance(message.get("context"), dict):
            first_input["context"] = message["context"]
        first_input["stream_context"] = stream_context

        max_approvals = (
            self.execution.max_approval_rounds
            if self.execution.max_approval_rounds is not None
            else self.execution.max_iterations
        )
        supports_caller_session_alias = self.executor.supports_caller_session_alias
        payload = first_input
        round_ = 0
        while True:
            result = yield ctx.call_activity(
                self._activity_name(self.run_executor),
                input=payload,
                retry_policy=self._retry_policy,
            )
            error = executor_failure(result)
            if error is not None:
                raise AgentError(error)
            paused = PausedExecutorRun.from_activity_result(result)
            if paused is None:
                return result
            if round_ > max_approvals:
                break
            round_ += 1
            if round_ > max_approvals:
                self._log_approval_limit(ctx, max_approvals)
                payload = _resume_input(
                    first_input,
                    paused,
                    False,
                    round_,
                    _LIMIT_REASON,
                    supports_caller_session_alias=supports_caller_session_alias,
                )
                continue
            # Each round pauses on exactly one call, so its position is 0.
            approved, reason = yield from self._await_approval(
                ctx,
                ctx.instance_id,
                paused.tool_call(),
                paused.require_approval(),
                turn=round_,
                call_index=0,
                source=paused.source,
            )
            payload = _resume_input(
                first_input,
                paused,
                approved,
                round_,
                reason,
                supports_caller_session_alias=supports_caller_session_alias,
            )

        return {"role": "assistant", "content": _APPROVAL_LIMIT_MESSAGE}

    def _executor_workflow_legacy(
        self,
        ctx: wf.DaprWorkflowContext,
        *,
        task: Optional[str],
        source: str,
        message: Dict[str, Any],
    ):
        """
        Drive ``run_executor`` until the run completes; ``yield from`` it.

        Every round is a recorded activity and approvals use deterministic
        ids, so the loop is replay-safe. Approval rounds are capped at
        ``execution.max_approval_rounds``; past the cap, one more paused call
        is rejected automatically.

        Returns:
            The final assistant message dict.
        """
        if not ctx.is_replaying:
            logger.debug(
                "Agent %s delegating to executor %s (instance=%s)",
                self.name,
                type(self.executor).__name__,
                ctx.instance_id,
            )
        first_input: Dict[str, Any] = {
            "task": task,
            "instance_id": ctx.instance_id,
            "source": source,
        }
        # Caller-supplied session_id resumes a prior executor session;
        # omitting it lets the executor auto-assign per its contract.
        if message.get("session_id"):
            first_input["session_id"] = message["session_id"]
        if isinstance(message.get("context"), dict):
            first_input["context"] = message["context"]

        max_approvals = (
            self.execution.max_approval_rounds
            if self.execution.max_approval_rounds is not None
            else self.execution.max_iterations
        )
        supports_caller_session_alias = self.executor.supports_caller_session_alias
        payload = first_input
        round_ = 0
        while True:
            result = yield ctx.call_activity(
                self._activity_name(self.run_executor),
                input=payload,
                retry_policy=self._retry_policy,
            )
            error = executor_failure(result)
            if error is not None:
                raise AgentError(error)
            paused = PausedExecutorRun.from_activity_result(result)
            if paused is None:
                return result
            if round_ > max_approvals:
                break
            round_ += 1
            if round_ > max_approvals:
                self._log_approval_limit(ctx, max_approvals)
                payload = _resume_input(
                    first_input,
                    paused,
                    False,
                    round_,
                    _LIMIT_REASON,
                    supports_caller_session_alias=supports_caller_session_alias,
                )
                continue
            # Each round pauses on exactly one call, so its position is 0.
            approved, reason = yield from self._await_approval(
                ctx,
                ctx.instance_id,
                paused.tool_call(),
                paused.require_approval(),
                turn=round_,
                call_index=0,
                source=paused.source,
            )
            payload = _resume_input(
                first_input,
                paused,
                approved,
                round_,
                reason,
                supports_caller_session_alias=supports_caller_session_alias,
            )

        return {"role": "assistant", "content": _APPROVAL_LIMIT_MESSAGE}

    def _log_approval_limit(self, ctx: wf.DaprWorkflowContext, limit: int) -> None:
        if not ctx.is_replaying:
            logger.warning(
                "Agent %s hit max approval rounds (%d); rejecting further "
                "calls (instance=%s)",
                self.name,
                limit,
                ctx.instance_id,
            )

    # ------------------------------------------------------------------
    # Activity
    # ------------------------------------------------------------------
    def run_executor(
        self,
        ctx: wf.WorkflowActivityContext,
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Drive an ``AgentExecutorBase`` run to its end and return its result.

        The executor owns the full tool/reasoning loop and its own session
        store; this activity binds it to the agent, consumes its event
        stream and streams text deltas.

        Args:
            payload: Required keys ``task``, ``instance_id``, ``source``;
                optional ``session_id`` (resume a prior executor session),
                ``context`` (provider-specific extras, including tool-call
                decisions when resuming a paused run), ``round`` (0 for
                the first run of a workflow, then one per approval resume)
                and ``stream_context``.

        Returns:
            The final assistant message dict, or a paused-run dict (see
            ``PausedExecutorRun``) when the run awaits a tool approval.

        Raises:
            AgentError: If the executor is not configured, yields an
                ``error`` event, or ends without a terminal event.
            WorkflowStateConflictError: For a run on the old path (the new
                one keeps no state record), if a checkpoint or the final state
                save finds the stored entry changed since it was read. The
                activity is retried under the agent's ``retry_policy``
                (3 attempts by default); with ``max_attempts=1``, or once the
                attempts are used up, the conflict fails the workflow.
        """
        if self.executor is None:  # Defensive; agent_workflow guards this.
            raise AgentError(
                "run_executor called on an agent without an AgentExecutorBase."
            )

        if "stream_context" not in payload:  # scheduled by a run on the old path
            return self._run_asyncio_task(self._consume_executor_legacy(payload))
        return self._run_asyncio_task(self._consume_executor(payload))

    async def _consume_executor(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Consume one executor run; see ``ExecutorRunRecorder`` for the events."""
        instance_id: str = payload["instance_id"]
        task: Optional[str] = payload.get("task")
        round_ = int(payload.get("round", 0) or 0)
        stream_ctx = payload.get("stream_context")
        self._print_executor_task(task, payload.get("source"))

        executor = self._bind_executor(instance_id, round_, stream_ctx)
        session_id = payload.get("session_id")
        emitter = self._executor_stream_emitter(instance_id, round_, stream_ctx)
        observer = self._executor_observer(
            ExecutorRunInfo(
                agent_name=self.name,
                executor_type=type(executor).__name__,
                instance_id=instance_id,
                round=round_,
                session_id=session_id,
                model=_executor_model(executor),
                description=resolve_agent_description(self),
            )
        )
        try:
            recorder = ExecutorRunRecorder(self, emitter=emitter, observer=observer)
            recorder.set_session_id(session_id)

            stream = executor.run(
                task or "", session_id=session_id, context=payload.get("context")
            )
        except BaseException as exc:
            # The observer owns a span and the invocation marker from its
            # creation; release both if setup fails before the run's finally.
            observer.finish(exc)
            raise
        failure: Optional[BaseException] = None
        cancelled: Optional[BaseException] = None
        try:
            async for event in stream:
                if recorder.handle(event):
                    break
            if recorder.terminal_error is not None:
                failure = AgentError(recorder.terminal_error)
            return recorder.result()
        except asyncio.CancelledError as exc:
            # Not an ``Exception``: record it so the span is not marked OK.
            cancelled = exc
            raise
        except AgentError as exc:
            failure = exc
            raise
        except Exception as exc:  # noqa: BLE001
            failure = AgentError(
                f"AgentExecutor {type(executor).__name__} raised "
                f"{type(exc).__name__}: {exc}"
            )
            raise failure from exc
        finally:
            try:
                if failure is not None:
                    recorder.fail(failure)
            finally:
                # Close the stream first: its cleanup may reset contexts it
                # set, and the observer's span context and invocation marker
                # must be released after that, in reverse order of attach.
                try:
                    await stream.aclose()
                finally:
                    observer.finish(failure if failure is not None else cancelled)
                    if emitter is not None:
                        emitter.close()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    async def _consume_executor_legacy(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        Consume one executor run; see ``ExecutorRunRecorder`` for the events.

        State is persisted in a ``finally`` block so every exit path
        (success, pause, ``error`` event, executor exception, missing
        terminal event) flushes the accumulated entry exactly once.
        """
        instance_id: str = payload["instance_id"]
        task: Optional[str] = payload.get("task")
        round_ = int(payload.get("round", 0) or 0)
        entry = self._infra.get_state(instance_id)
        self._record_executor_task(instance_id, task, payload.get("source"), entry)

        executor = self._bind_executor(
            instance_id, round_, getattr(entry, "stream_context", None)
        )
        # Session id priority: caller-supplied, then the id a previous
        # attempt persisted (retry-safe), else the executor assigns one.
        session_id = payload.get("session_id") or getattr(entry, "session_id", None)
        emitter = self._executor_stream_emitter(
            instance_id, round_, getattr(entry, "stream_context", None)
        )
        observer = self._executor_observer(
            ExecutorRunInfo(
                agent_name=self.name,
                executor_type=type(executor).__name__,
                instance_id=instance_id,
                round=round_,
                session_id=session_id,
                model=_executor_model(executor),
                description=resolve_agent_description(self),
            )
        )
        try:
            recorder = LegacyExecutorRunRecorder(
                self,
                instance_id=instance_id,
                entry=entry,
                round=round_,
                emitter=emitter,
                observer=observer,
            )
            recorder.set_session_id(session_id)

            stream = executor.run(
                task or "", session_id=session_id, context=payload.get("context")
            )
        except BaseException as exc:
            # The observer owns a span and the invocation marker from its
            # creation; release both if setup fails before the run's finally.
            observer.finish(exc)
            raise
        failure: Optional[BaseException] = None
        cancelled: Optional[BaseException] = None
        state_conflict = False
        try:
            async for event in stream:
                if recorder.handle(event):
                    break
            if recorder.terminal_error is not None:
                failure = AgentError(recorder.terminal_error)
            return recorder.result()
        except WorkflowStateConflictError as exc:
            # A checkpoint lost an optimistic-concurrency race, so the entry is
            # stale. Skip the final flush, which would overwrite the newer
            # state, and let the activity retry (``_executor_workflow`` passes
            # ``self._retry_policy``) re-run against fresh state. Without a
            # retry left, the conflict fails the workflow.
            failure = exc
            state_conflict = True
            raise
        except asyncio.CancelledError as exc:
            # Not an ``Exception``: record it so the span is not marked OK.
            cancelled = exc
            raise
        except AgentError as exc:
            failure = exc
            raise
        except Exception as exc:  # noqa: BLE001
            failure = AgentError(
                f"AgentExecutor {type(executor).__name__} raised "
                f"{type(exc).__name__}: {exc}"
            )
            raise failure from exc
        finally:
            try:
                if failure is not None:
                    recorder.fail(failure)
                if not state_conflict:
                    recorder.flush()
            finally:
                # Close the stream first: its cleanup may reset contexts it
                # set, and the observer's span context and invocation marker
                # must be released after that, in reverse order of attach.
                try:
                    await stream.aclose()
                finally:
                    observer.finish(failure if failure is not None else cancelled)
                    if emitter is not None:
                        emitter.close()

    def _record_executor_task(
        self, instance_id: str, task: Optional[str], source: Optional[str], entry: Any
    ) -> None:
        if not task:
            return
        user_message = {"role": "user", "content": task}
        self._process_user_message(
            instance_id, task, user_message, entry=entry, skip_save=True
        )
        if not self.orchestrator:
            self.text_formatter.print_message(
                self._label_message_with_source(user_message, source)
            )

    def _print_executor_task(self, task: Optional[str], source: Optional[str]) -> None:
        if not task or self.orchestrator:
            return
        self.text_formatter.print_message(
            self._label_message_with_source({"role": "user", "content": task}, source)
        )

    def _bind_executor(
        self, instance_id: str, round_: int, stream_ctx: Optional[Dict[str, Any]]
    ) -> AgentExecutorBase:
        """Return ``self.executor`` bound to this agent for one run."""
        tools = bridge_workflow_tools(
            self.tool_executor.list_tools(),
            ActivityToolContext(
                client_factory=self._get_wf_client,
                instance_id=instance_id,
                round=round_,
                source_agent=self.name,
                stream_context=stream_ctx,
            ),
        )
        hooks = self._hooks.before_tool_call if self._hooks else ()
        binding = ExecutorBinding(
            agent_name=self.name,
            system_prompt=self._executor_system_prompt(),
            max_iterations=self.execution.max_iterations,
            tools=tuple(tools),
            before_tool_call=tuple(hooks),
            session_store=self._executor_session_store(),
        )
        return self.executor.bind(binding)

    def _executor_system_prompt(self) -> Optional[str]:
        """Render the agent's system prompt (profile or explicit prompt)."""
        try:
            messages = self.prompting_helper.build_initial_messages(chat_history=[])
        except Exception:  # noqa: BLE001 - a prompt is optional for executors
            logger.exception("Could not render system prompt for %s", self.name)
            return None
        parts = [
            str(m.get("content"))
            for m in messages
            if isinstance(m, dict) and m.get("role") == "system" and m.get("content")
        ]
        return "\n\n".join(parts) or None

    def _executor_session_store(self) -> Optional[DaprSessionStore]:
        """The agent's durable executor session store (on its state store)."""
        if not self.state_store:
            return None
        store = getattr(self, "_executor_store", None)
        if store is None:
            store = DaprSessionStore(
                self.state_store, config=DaprSessionStoreConfig(project_key=self.name)
            )
            self._executor_store = store
        return store

    def _executor_stream_emitter(
        self, instance_id: str, round_: int, stream_ctx: Optional[Dict[str, Any]]
    ):
        if not stream_ctx:
            return None
        return self._build_stream_emitter(
            stream_ctx=stream_ctx,
            instance_id=instance_id,
            turn=round_ + 1,
            phase=None,
        )

    def _executor_observer(self, info: ExecutorRunInfo) -> ExecutorRunObserver:
        """Observer for one run; replaced by the OpenTelemetry instrumentor."""
        return ExecutorRunObserver()


def _executor_model(executor: AgentExecutorBase) -> Optional[str]:
    config = getattr(executor, "config", None)
    model = getattr(config, "model", None)
    return model if isinstance(model, str) else None


__all__ = ["DurableExecutorMixin"]
