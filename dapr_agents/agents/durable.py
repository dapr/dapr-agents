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

from collections import Counter
from datetime import datetime, timedelta, timezone
import functools
import inspect
import json
import threading
import uuid
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    TypeAlias,
    Union,
)

import grpc
from cachetools import LRUCache
from os import getenv
from dapr_agents.tool.utils.function_calling import sanitize_openai_tool_name
import dapr.ext.workflow as wf
from pydantic import ValidationError

from dapr_agents.agents.orchestration import (
    OrchestrationStrategy,
    AgentOrchestrationStrategy,
    RoundRobinOrchestrationStrategy,
    RandomOrchestrationStrategy,
)
from dapr_agents.agents.orchestrators.llm.prompts import (
    NEXT_STEP_PROMPT,
    PROGRESS_CHECK_PROMPT,
    SUMMARY_GENERATION_PROMPT,
    TASK_PLANNING_PROMPT,
)
from dapr_agents.agents.orchestrators.llm.schemas import (
    IterablePlanStep,
    NextStep,
    ProgressCheckOutput,
    schemas,
)
from dapr_agents.agents.orchestrators.llm.state import PlanStep
from dapr_agents.agents.orchestrators.llm.utils import (
    find_step_in_plan,
    restructure_plan,
    update_step_statuses,
)

from dapr_agents.agents.base import AgentBase
from dapr_agents.agents.constants import AGENT_DEFAULT_TOOL_CHOICE
from dapr_agents.agents.configs import (
    AgentMCPConfig,
    BuiltinTool,
    OrchestrationMode,
    ToolExecutionMode,
    AgentExecutionConfig,
    AgentMemoryConfig,
    AgentPubSubConfig,
    AgentRegistryConfig,
    AgentStateConfig,
    RuntimeSubscriptionConfig,
    WorkflowGrpcOptions,
    WorkflowRetryPolicy,
    AgentObservabilityConfig,
)
from dapr_agents.agents.conversation import Transcript, fold_conversation
from dapr_agents.agents.prompting import AgentProfileConfig
from dapr_agents.agents.schemas import (
    AgentWorkflowMessage,
    ApprovalRequiredEvent,
    ApprovalResponseEvent,
    BroadcastMessage,
    TriggerAction,
)
from dapr_agents.agents.durable_executor import DurableExecutorMixin
from dapr_agents.agents.executors import AgentExecutorBase
from dapr_agents.llm.chat import ChatClientBase
from dapr_agents.prompt.base import PromptTemplateBase
from dapr_agents.streaming.emitter import StreamEmitter
from dapr_agents.streaming.keys import (
    INCLUDE_COMPLETE_MESSAGE,
    MESSAGE_METADATA,
    STREAM_CONTEXT,
    STREAM_LISTENER_CONFIG,
    STREAM_PHASE,
    StreamContextDict,
)
from dapr_agents.streaming.listeners import (
    _REGISTRY_LOCK as _LISTENER_REGISTRY_LOCK,
    _USER_LISTENERS,
    StreamListener,
    build_listener,
)
from dapr_agents.types import (
    ActivationCallback,
    AgentError,
    DaprWorkflowStatus,
    LLMChatResponse,
    MessageContent,
    UserMessage,
    ToolMessage,
    AssistantMessage,
    WorkflowRunStart,
    WorkflowStateConflictError,
)
from dapr_agents.types.streaming import (
    STREAM_SCHEMA_VERSION,
    AssistantMessageAccumulator,
    StreamChunkType,
)
from dapr_agents.types.tools import ToolExecutionRecord, ToolExecutionStatus
from dapr_agents.tool.headers import with_tool_call_headers
from dapr_agents.tool.utils.serialization import serialize_tool_result
from dapr_agents.workflow.decorators import message_router, workflow_entry
from dapr_agents.workflow.utils.grpc import apply_grpc_options
from dapr_agents.workflow.utils.pubsub import broadcast_message, publish_message
from dapr_agents.tool.workflow.agent_tool import (
    DAPR_AGENTS_NAMESPACE,
    AgentWorkflowTool,
    agent_to_tool,
    agent_workflow_id,
)
from dapr_agents.tool.workflow.ask_user_tool import (
    ASK_USER_TOOL_NAME,
    build_ask_user_tool,
)
from dapr_agents.tool.workflow.tool_context import WorkflowContextInjectedTool
from dapr_agents.workflow.utils.names import sanitize_agent_name
from dapr_agents.utils.logger import get_context_aware_logger
from dapr_agents.hooks import (
    Deny,
    HookDecision,
    Hooks,
    LLMHookContext,
    Mutate,
    Proceed,
    RequireApproval,
    Skip,
    ToolHookContext,
)
from dapr_agents.tool.mcp.dapr_workflow_client import mcp_tool_def_to_workflow_tool
from dapr_agents.types.exceptions import DaprRuntimeVersionNotSupportedError
from dapr_agents.utils import is_version_supported

logger = get_context_aware_logger(__name__)

# Longest prefix of a caller-supplied approval id that a log line repeats.
_LOGGED_APPROVAL_ID_MAX_LEN = 64

# Ignored (malformed or mismatched) replies a single approval request tolerates
# before it is denied. Each one adds history events and re-arms the wait, so
# without a cap a request with no timeout could grow its history without bound.
MAX_IGNORED_APPROVAL_RESPONSES = 20


def _approval_request_id(
    instance_id: str,
    dispatch_time: str,
    turn: int,
    call_index: int,
    tool_call_id: str,
) -> str:
    """Return the replay-stable id of one approval request.

    A ``uuid5`` of the instance id, the orchestration time at the request, the
    turn and the call's position in that turn. The LLM-assigned ``tool_call_id``
    is included but never relied on for uniqueness: models reuse ids such as
    ``call_0`` across turns and may leave them empty or repeat them in a turn.

    Args:
        instance_id: Workflow instance id.
        dispatch_time: ``ctx.current_utc_datetime`` at the request, ISO-formatted.
        turn: Agent loop turn that produced the tool call.
        call_index: Position of the call in that turn's ``tool_calls``.
        tool_call_id: LLM-assigned tool call id (may be empty).

    Returns:
        The approval request id as a UUID string.
    """
    seed = ":".join(
        str(p)
        for p in (
            instance_id,
            dispatch_time,
            "approval",
            turn,
            call_index,
            tool_call_id,
        )
    )
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, seed))


def _legacy_approval_request_id(instance_id: str, tool_call_id: str) -> str:
    """Return the id format used before approval ids were scoped per turn.

    Only used for requests whose publish was recorded by that older code, so
    runs already waiting at upgrade time keep waiting on the id their approver
    received. New requests never use it.
    """
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{instance_id}:{tool_call_id}"))


# Fresh runs record this patch and take the history-derived conversation;
# runs that started before it keep the state-store record. Never rename it.
_HISTORY_CONVERSATION_PATCH = "history-conversation"

# ponytail: bounded by instance count, not bytes. A miss only costs one
# history fetch, so lower it (or add a byte budget) if conversations are large.
_CONVERSATION_CACHE_SIZE = 256


def _get_framework_from_registry(
    agent_name: str, infra: Optional[Any] = None
) -> Optional[str]:
    """Fetch framework from agent metadata in registry if available."""
    if infra is None or not getattr(infra, "registry_state", None):
        return None
    if not getattr(infra, "registry_state", None):
        return None
    try:
        # Try to get agent metadata from registry
        agents_metadata = infra.get_agents_metadata(exclude_self=False)
        agent_meta = agents_metadata.get(agent_name)
        if agent_meta and isinstance(agent_meta, dict):
            agent_info = agent_meta.get("agent")
            if agent_info and isinstance(agent_info, dict):
                framework = agent_info.get("framework")
                if framework and isinstance(framework, str):
                    return framework
    except Exception:  # noqa: BLE001
        logger.exception(
            f"Failed to fetch framework from registry for agent '{agent_name}'",
        )
    return None


def broadcast_workflow_id(
    agent_name: str,
    framework: Optional[str] = None,
    infra: Optional[Any] = None,
) -> str:
    """Return the Dapr-registered broadcast workflow name for an agent.

    Args:
        agent_name: Name of the agent.
        framework: Optional framework name. If not provided, attempts to fetch from registry.
        infra: Optional infrastructure instance to fetch framework from registry.

    Returns:
        Workflow name in format: dapr.{framework}.{agent_name}.broadcast
        Defaults to "agents" if framework cannot be determined.
    """
    # Sanitize agent name to comply with OpenAI requirements
    sanitized_agent_name = sanitize_openai_tool_name(agent_name)

    # Determine framework: use provided, fetch from registry, or default to "agents"
    if framework is None:
        framework = _get_framework_from_registry(agent_name, infra)
    if framework is None or framework == "Dapr Agents":
        framework = "agents"

    # Sanitize framework name for use in workflow IDs
    sanitized_framework = sanitize_agent_name(framework.lower())

    return f"dapr.{sanitized_framework}.{sanitized_agent_name}.broadcast"


def orchestration_workflow_id(
    agent_name: str,
    framework: Optional[str] = None,
    infra: Optional[Any] = None,
) -> str:
    """Return the Dapr-registered orchestration workflow name for an agent.

    Args:
        agent_name: Name of the agent.
        framework: Optional framework name. If not provided, attempts to fetch from registry.
        infra: Optional infrastructure instance to fetch framework from registry.

    Returns:
        Workflow name in format: dapr.{framework}.{agent_name}.orchestration
        Defaults to "agents" if framework cannot be determined.
    """
    # Sanitize agent name to comply with OpenAI requirements
    sanitized_agent_name = sanitize_openai_tool_name(agent_name)

    # Determine framework: use provided, fetch from registry, or default to "agents"
    if framework is None:
        framework = _get_framework_from_registry(agent_name, infra)
    if framework is None or framework == "Dapr Agents":
        framework = "agents"

    # Sanitize framework name for use in workflow IDs
    sanitized_framework = sanitize_agent_name(framework.lower())

    return f"dapr.{sanitized_framework}.{sanitized_agent_name}.orchestration"


def _message_field(msg: Any, name: str) -> Any:
    """Read a field from a stored message, which may be a dict or a model."""
    if isinstance(msg, dict):
        return msg.get(name)
    return getattr(msg, name, None)


# Registry of built-in tool factories, keyed by the name users list in
# ``AgentExecutionConfig.builtin_tools``. Each factory receives the agent and
# returns a ready tool. The indirection is required because built-ins late-bind
# to agent-scoped activity names (e.g. ``ask_user`` -> the agent's
# ``publish_stream_event`` activity), which don't exist until the agent is
# constructed — so there's nothing to import-and-pass as a config-time instance.
# Extend by adding an entry here (mirrors ``register_stream_listener``).
BUILTIN_TOOL_FACTORIES: Dict[str, Callable[[Any], Any]] = {
    BuiltinTool.ASK_USER: lambda agent: build_ask_user_tool(
        agent._activity_name(agent.publish_stream_event)
    ),
}

_DispatchKind: TypeAlias = Literal["activity", "workflow", "agent_workflow"]

_STREAMING_ALPHA_WARNED = False


def _warn_streaming_alpha() -> None:
    """Emit a one-time process warning that streaming is an alpha feature."""
    global _STREAMING_ALPHA_WARNED
    if _STREAMING_ALPHA_WARNED:
        return
    _STREAMING_ALPHA_WARNED = True
    logger.warning(
        "DurableAgent streaming is ALPHA (chunk schema %s): the AgentStreamChunk "
        "shape and streaming semantics may change in future 1.x releases. Branch "
        "on AgentStreamChunk.schema_version for stability.",
        STREAM_SCHEMA_VERSION,
    )


class DurableAgent(DurableExecutorMixin, AgentBase):
    """
    Workflow-native durable agent runtime on top of AgentBase.

    Overview:
        Wires your AgentBase behavior into Dapr Workflows for durable, pub/sub-driven runs.
        Persists state using the built-in AgentWorkflowState schema while still honoring
        safe hook overrides (entry_factory, message_coercer, etc.).

    """

    def __init__(
        self,
        *,
        # Profile / prompt
        profile: Optional[AgentProfileConfig] = None,
        name: Optional[str] = None,
        role: Optional[str] = None,
        goal: Optional[str] = None,
        instructions: Optional[Iterable[str]] = None,
        style_guidelines: Optional[Iterable[str]] = None,
        system_prompt: Optional[str] = None,
        prompt_template: Optional[PromptTemplateBase] = None,
        # Infrastructure
        pubsub: Optional[AgentPubSubConfig] = None,
        state: Optional[AgentStateConfig] = None,
        registry: Optional[AgentRegistryConfig] = None,
        # Memory
        memory: Optional[AgentMemoryConfig] = None,
        llm: Optional[ChatClientBase] = None,
        executor: Optional[AgentExecutorBase] = None,
        tools: Optional[Iterable[Any]] = None,
        # Behavior / execution
        execution: Optional[AgentExecutionConfig] = None,
        # Misc
        agent_metadata: Optional[Dict[str, Any]] = None,
        workflow_grpc: Optional[WorkflowGrpcOptions] = None,
        runtime: Optional[wf.WorkflowRuntime] = None,
        workflow_client: Optional[wf.DaprWorkflowClient] = None,
        retry_policy: WorkflowRetryPolicy = WorkflowRetryPolicy(),
        agent_observability: Optional[AgentObservabilityConfig] = None,
        configuration: Optional[RuntimeSubscriptionConfig] = None,
        hooks: Optional[Hooks] = None,
        mcp: Optional[AgentMCPConfig] = None,
        tool_call_headers: Optional[
            Callable[[WorkflowRunStart], Mapping[str, str]]
        ] = None,
    ) -> None:
        """
        Initialize behavior, infrastructure, and workflow runtime.

        Args:
            profile: High-level profile (can be overridden by explicit fields).
            name: Agent name (required if not in `profile`).
            role: Agent role/persona label.
            goal: High-level objective for prompting context.
            instructions: Extra instruction lines for the system prompt.
            style_guidelines: Style directives for the system prompt.
            system_prompt: System prompt override.
            prompt_template: Optional explicit prompt template instance.

            pubsub: Optional Dapr Pub/Sub configuration for triggers/broadcasts.
                If omitted, the agent won't subscribe to any topics and can only be
                triggered directly via AgentRunner.
            state: Durable state configuration (store/key + optional hooks).
            registry: Team registry configuration.
            execution: Execution dials for the agent run.

            memory: Enable long-term conversation memory storage; defaults to false.
                Set ``AgentMemoryConfig(summarize_on_completion=False)`` to skip
                the end-of-run conversation summary (an extra LLM call) while
                keeping memory configured.
            llm: Chat client; defaults to `get_default_llm()`. Mutually
                exclusive with ``executor``.
            executor: Stateful agent runtime that is mutually exclusive with ``llm``.
                When provided the workflow dispatches a ``run_executor`` activity
                that drives the executor's async event stream,
                and persists state at session granularity instead of message granularity.
                Each run is bound (``AgentExecutorBase.bind``) to this agent's system
                prompt, ``max_iterations``, tools, ``hooks.before_tool_call`` and a
                durable session store on ``state``; runs that pause on a tool call
                go through the same approval flow as ``RequireApproval`` hooks.
            tools: Optional tool callables or ``AgentTool`` instances.
                All agents sharing the same registry are auto-discovered as
                tools at workflow start via ``load_tools``.

            agent_metadata: Extra metadata to publish to the registry.
            workflow_grpc: Optional gRPC overrides for the workflow runtime channel.
            runtime: Optional pre-existing workflow runtime to attach to.
            workflow_client: Optional workflow client the agent uses for every
                workflow call it makes itself: scheduling workflow-backed tool
                runs, querying run state, reading a run's history to rebuild
                its conversation and raising approval events. When
                omitted, the agent builds a default ``DaprWorkflowClient`` as
                needed. A supplied client is not closed by the agent. Runs
                started through ``AgentRunner`` use the runner's client
                (``AgentRunner(wf_client=...)``).
            retry_policy: Durable retry policy configuration.
            agent_observability: Observability configuration for tracing/logging.
            configuration: Optional configuration store settings for hot-reloading.
            mcp: Optional MCP auto-discovery configuration.  When ``None``
                (default), all MCPServer resources found in the sidecar metadata
                are connected with default timeouts.  Pass
                ``AgentMCPConfig(enabled=False)`` to disable auto-discovery.
            tool_call_headers: Optional callable deriving HTTP headers for a
                run's tool calls from its start event (``WorkflowRunStart``:
                instance and execution IDs, tags). When set, every
                ``run_tool`` activity is scheduled with the run's start event
                propagated to it (``PropagationScope.START_EVENT_ONLY``), the
                callable runs inside the activity, and the headers it returns
                are added to every HTTP request the tool call makes through
                ``MCPClient`` (SSE or streamable HTTP), ``DaprHTTPClient`` or
                ``dapr_agents.tool.get_tool_call_headers()``. Return an empty
                mapping to send none. Tools that run as workflows (MCPServer
                auto-discovery, agents as tools) and executor runs are not
                covered. Propagation sends the run's start event with each
                tool call, so leave this unset unless a tool needs it. Header
                values are never logged. Needs Dapr runtime 1.18 or later:
                1.18 sidecars that predate ``START_EVENT_ONLY`` send the run's
                own history instead, which also holds the start event, while
                older sidecars propagate nothing, so tool calls go out without
                headers and a warning is logged.
        """
        # Mark orchestrators to filtered out when other orchestrators query for available agents
        if execution and execution.orchestration_mode:
            agent_metadata = dict(agent_metadata or {})
            agent_metadata["orchestrator"] = True

        # DurableAgent instances in the tools list are converted to AgentWorkflowTool
        # after super().__init__() so they don't reach AgentToolExecutor as raw objects.
        self._agents_as_tools: List[DurableAgent] = [
            item for item in list(tools or []) if isinstance(item, DurableAgent)
        ]
        tools = [
            item for item in list(tools or []) if not isinstance(item, DurableAgent)
        ]

        super().__init__(
            pubsub=pubsub,
            profile=profile,
            name=name,
            role=role,
            goal=goal,
            instructions=instructions,
            style_guidelines=style_guidelines,
            system_prompt=system_prompt,
            state=state,
            memory=memory,
            registry=registry,
            execution=execution,
            agent_metadata=agent_metadata,
            workflow_grpc=workflow_grpc,
            llm=llm,
            executor=executor,
            tools=tools,
            prompt_template=prompt_template,
            agent_observability=agent_observability,
            configuration=configuration,
        )

        # Convert any DurableAgent objects to AgentWorkflowTool and register immediately.
        # Orchestrators dispatch to sub-agents via their orchestration strategy,
        # not via tool_executor, so agent-as-tool registration is skipped for them.
        if not self.execution.orchestration_mode:
            for item in self._agents_as_tools:
                self.tool_executor.register_tool(
                    agent_to_tool(item.name, description=item.profile.role or "")
                )
            # Re-enable tool_choice if AgentBase cleared it due to an empty tools list
            # but we've now registered agent-as-tool entries into the executor.
            if self._agents_as_tools and self.execution.tool_choice is None:
                self.execution.tool_choice = AGENT_DEFAULT_TOOL_CHOICE

        # Register built-in tools (e.g., ``ask_user``) unless the caller opted
        # out via ``execution.builtin_tools``. These are lazy: streaming must
        # be enabled and a session stream_context must be present for the tool
        # to do anything useful.
        self._register_builtin_tools()

        grpc_options = getattr(self, "workflow_grpc_options", None)
        apply_grpc_options(grpc_options)

        self._runtime: wf.WorkflowRuntime = runtime or wf.WorkflowRuntime()
        self._runtime_owned = runtime is None
        self._registered = False
        self._started = False
        self._hooks: Optional[Hooks] = hooks
        self._tool_call_headers: Optional[
            Callable[[WorkflowRunStart], Mapping[str, str]]
        ] = tool_call_headers
        # Activation callbacks registered by extensions via add_activation().
        # The AgentRunner fires each one exactly once when this agent is first
        # hosted (serve/subscribe/register_routes/workflow/run). The window is
        # closed by the runner on first attach so late registrations fail loudly.
        self._activations: List[ActivationCallback] = []
        self._activation_window_open: bool = True
        # Tracks active approval requests in memory, keyed by approval_request_id.
        # Persisted to Dapr State Store so requests survive pod restarts.
        # Only populated when HITL (before_tool_call) hooks are configured.
        self._pending_approvals: Dict[str, Dict[str, Any]] = {}
        # Shared workflow client for HITL operations (_restore_pending_approvals and
        # submit_approval_response). Created once here, and only when a run can
        # wait for a human approval: HITL hooks are configured or the executor
        # can pause on a tool call. Workflow-backed tools called from
        # run_executor, and call_llm when it reads a run's history, create it
        # on first use via _get_wf_client. A client supplied through
        # ``workflow_client`` is used as-is and never replaced.
        approvals_possible = bool(hooks and hooks.before_tool_call) or bool(
            executor is not None and executor.supports_tool_approval
        )
        self._approvals_possible = approvals_possible
        self._wf_client: Optional[wf.DaprWorkflowClient] = workflow_client
        if self._wf_client is None and approvals_possible:
            self._wf_client = wf.DaprWorkflowClient()
        self._wf_client_lock = threading.Lock()

        # Conversation per workflow instance, as the last call_llm on this
        # worker left it, tagged with the execution that left it. See
        # dapr_agents.agents.conversation.
        self._conversations: LRUCache[
            str, Tuple[Optional[str], List[Dict[str, Any]]]
        ] = LRUCache(maxsize=_CONVERSATION_CACHE_SIZE)
        self._conversations_lock = threading.Lock()

        # Per-session listener cache, keyed by (instance_id, cfg_hash).
        # Only cacheable listener types (pub/sub + webhook) land here —
        # in-process listeners are cheap to build and tied to a specific
        # asyncio loop, so we don't cache them. Reaped in
        # ``finalize_workflow`` so session-scoped threads don't leak.
        self._stream_listener_cache: Dict[tuple, StreamListener] = {}
        self._stream_listener_cache_lock = threading.Lock()
        # MCP auto-discovery state
        self._mcp_config: AgentMCPConfig = mcp or AgentMCPConfig()
        self._mcp_tools_connected: bool = False

        try:
            retries = int(getenv("DAPR_API_MAX_RETRIES", ""))
        except ValueError:
            retries = retry_policy.max_attempts

        if retries < 1:
            raise (
                ValueError("max_attempts or DAPR_API_MAX_RETRIES must be at least 1.")
            )

        self._retry_policy: wf.RetryPolicy = wf.RetryPolicy(
            max_number_of_attempts=retries,
            first_retry_interval=timedelta(
                seconds=retry_policy.initial_backoff_seconds
            ),
            max_retry_interval=timedelta(seconds=retry_policy.max_backoff_seconds),
            backoff_coefficient=retry_policy.backoff_multiplier,
            retry_timeout=(
                timedelta(seconds=retry_policy.retry_timeout)
                if retry_policy.retry_timeout
                else None
            ),
        )

        self._orchestration_strategy: Optional[OrchestrationStrategy] = None
        # Initialize orchestration strategy if this agent is an orchestrator
        if self.execution.orchestration_mode:
            match self.execution.orchestration_mode:
                case OrchestrationMode.AGENT:
                    self._orchestration_strategy = AgentOrchestrationStrategy()
                case OrchestrationMode.ROUNDROBIN:
                    self._orchestration_strategy = RoundRobinOrchestrationStrategy()
                case OrchestrationMode.RANDOM:
                    self._orchestration_strategy = RandomOrchestrationStrategy()
                case _:
                    raise ValueError(
                        f"Invalid orchestration_mode: {self.execution.orchestration_mode}. "
                        f"Must be one of: 'agent', 'roundrobin', 'random'"
                    )

            # Store orchestrator name for strategy finalization
            self._orchestration_strategy.orchestrator_name = self.name
            self.effective_team = registry.team_name if registry else "default"

            logger.debug(
                f"Initialized orchestrator '{self.name}' with mode '{self.execution.orchestration_mode}'"
            )

    # ------------------------------------------------------------------
    # Runtime accessors
    # ------------------------------------------------------------------
    @property
    def orchestrator(self) -> bool:
        """True if this agent is configured as an orchestrator (has orchestration strategy)."""
        return self._orchestration_strategy is not None

    @property
    def runtime(self) -> wf.WorkflowRuntime:
        """Return the underlying workflow runtime."""
        return self._runtime

    @property
    def is_started(self) -> bool:
        """Return True when the workflow runtime has been started."""
        return self._started

    @property
    def agent_workflow_name(self) -> str:
        """Dapr-registered name of this agent's primary workflow."""
        return agent_workflow_id(self.name)

    @property
    def broadcast_workflow_name(self) -> str:
        """Dapr-registered name of this agent's broadcast workflow."""
        return broadcast_workflow_id(self.name, infra=self._infra)

    # ------------------------------------------------------------------
    # Activation hooks (extension seam)
    # ------------------------------------------------------------------
    @property
    def activations(self) -> List[ActivationCallback]:
        """Activation callbacks registered on this agent (read-only copy)."""
        return list(self._activations)

    def add_activation(self, callback: ActivationCallback) -> None:
        """Register a callback fired once when this agent is first hosted.

        The callback runs exactly once the first time the agent is attached to
        an ``AgentRunner`` via any host entry point (``serve()``, ``subscribe()``,
        ``register_routes()``, ``workflow()``, ``run()`` or ``run_stream()``). It
        receives an :class:`~dapr_agents.types.activation.ActivationContext` and
        may return a zero-arg closer that the runner invokes on shutdown.
        Callbacks fire in registration order. This is the supported seam for
        trigger extensions and never modifies the agent's workflow.

        Args:
            callback: Callable taking an ``ActivationContext`` and returning an
                optional teardown closer.

        Raises:
            TypeError: If ``callback`` is not callable.
            RuntimeError: If called after the agent has already been hosted (the
                activation window is closed by the runner on first attach).
        """
        if not callable(callback):
            raise TypeError(
                f"Activation callback must be callable, got {type(callback).__name__!r}"
            )
        if not self._activation_window_open:
            raise RuntimeError(
                f"Cannot add an activation to agent {self.name!r} after it has been "
                "hosted; register activations before serve()/subscribe()/register_routes()/"
                "workflow()/run()/run_stream()."
            )
        self._activations.append(callback)

    # ------------------------------------------------------------------
    # Workflows / Activities
    # ------------------------------------------------------------------
    @workflow_entry
    @message_router(message_model=TriggerAction)
    def agent_workflow(self, ctx: wf.DaprWorkflowContext, message: dict):
        """
        Primary workflow loop reacting to `TriggerAction` pub/sub messages.

        Args:
            ctx: Dapr workflow context injected by the runtime.
            message: Trigger payload; may include task string and metadata.

        Returns:
            Final assistant message as a dict.

        Raises:
            AgentError: If the loop finishes without producing a final response.
        """
        # Runs that started before this patch replay on the old body. Keep this
        # check after the old body is deleted: removing it stalls every run that
        # recorded the patch. See docs/development/README.md, "Changing workflow code".
        if not ctx.is_patched(_HISTORY_CONVERSATION_PATCH):
            return (yield from self._agent_workflow_legacy(ctx, message))
        task = message.get("task")
        metadata = message.get(MESSAGE_METADATA, {}) or {}

        # Propagate OTel/parent workflow relations if present.
        otel_span_context = message.get("_otel_span_context")
        if "workflow_instance_id" in message:
            metadata["triggering_workflow_instance_id"] = message[
                "workflow_instance_id"
            ]

        trigger_instance_id = metadata.get("triggering_workflow_instance_id")
        source = metadata.get("source") or "direct"

        logger.info(f"Initial message from {source} -> {self.name}")

        # Resolve streaming context for this workflow instance. The root
        # synthesizes from an inbound ``_stream_listener_config``; children
        # inherit the parent's ``_stream_context`` and extend call_path.
        stream_ctx = self._resolve_stream_context(
            metadata=metadata,
            instance_id=ctx.instance_id,
            otel_span_context=otel_span_context,
        )

        # Discover is_tool=True agents from registry and resolve any string-named tools.
        if self.registry:
            yield ctx.call_activity(
                self._activity_name(self.load_tools),
                retry_policy=self._retry_policy,
            )

        final_message: Dict[str, Any] = {}
        turn = 0
        _workflow_exc: Optional[Exception] = None
        transcript = Transcript(execution=ctx.current_utc_datetime.isoformat())
        if task:
            transcript.add({"role": "user", "content": task})

        try:
            # Delegate to orchestration workflow if this agent is an orchestrator
            if self._orchestration_strategy:
                logger.info(
                    "Agent %s delegating to orchestration_workflow (instance=%s)",
                    self.name,
                    ctx.instance_id,
                )

                orch_input: Dict[str, Any] = {
                    "task": task,
                    "instance_id": ctx.instance_id,
                    "triggering_workflow_instance_id": trigger_instance_id,
                    "start_time": ctx.current_utc_datetime.isoformat(),
                }
                if stream_ctx:
                    orch_input[MESSAGE_METADATA] = {STREAM_CONTEXT: stream_ctx}
                final_message = yield ctx.call_child_workflow(
                    workflow=orchestration_workflow_id(self.name, infra=self._infra),
                    input=orch_input,
                    retry_policy=self._retry_policy,
                )

                logger.info(
                    "Orchestration workflow completed (instance=%s)",
                    ctx.instance_id,
                )

            # Delegate to an AgentExecutorBase (stateful agent runtime) if one is
            # attached. The executor owns the tool/reasoning loop; we drive its
            # event stream in run_executor and run tool approvals here.
            elif self.executor is not None:
                final_message = yield from self._executor_workflow(
                    ctx,
                    task=task,
                    source=source,
                    message=message,
                    stream_context=stream_ctx,
                )

            # Standard agent execution loop
            else:
                for turn in range(1, self.execution.max_iterations + 1):
                    logger.debug(
                        "Agent %s turn %d/%d (instance=%s)",
                        self.name,
                        turn,
                        self.execution.max_iterations,
                        ctx.instance_id,
                    )

                    assistant_response: Dict[str, Any] = yield from self._call_llm_step(
                        ctx,
                        transcript,
                        {
                            "instance_id": ctx.instance_id,
                            "time": ctx.current_utc_datetime.isoformat(),
                            "source": source,
                            "turn": turn,
                            "stream_context": stream_ctx,
                        },
                    )
                    tool_calls = assistant_response.get("tool_calls") or []
                    if tool_calls:
                        logger.debug(
                            "Agent %s executing %d tool call(s) on turn %d",
                            self.name,
                            len(tool_calls),
                            turn,
                        )

                        # hook pass: run before_tool_call for every tool in this turn and collect decisions before dispatching anything.
                        # Keyed by position: tool_call_id can be "" or repeated.
                        # Upgrade note: before this keying, calls sharing a tool_call_id
                        # with mixed decisions were dispatched differently. A run paused
                        # inside such a turn across the upgrade replays different
                        # activities and can fail with a non-determinism error; drain or
                        # restart those runs before upgrading.
                        hook_decisions: Dict[int, HookDecision] = {}
                        if self._hooks and self._hooks.before_tool_call:
                            for idx, tc in enumerate(tool_calls):
                                fn_name_check = tc["function"]["name"]
                                tool_obj_check = self.tool_executor.get_tool(
                                    fn_name_check
                                )
                                raw_args_check = tc["function"].get("arguments", "")
                                try:
                                    hook_payload = (
                                        json.loads(raw_args_check)
                                        if raw_args_check
                                        else {}
                                    )
                                except json.JSONDecodeError:
                                    hook_payload = {}
                                hook_ctx = ToolHookContext(
                                    step_name=fn_name_check,
                                    source=getattr(tool_obj_check, "source", "local"),
                                    payload=hook_payload,
                                    tool_call_id=tc["id"],
                                )
                                decision = None
                                for hook in self._hooks.before_tool_call:
                                    result = hook(hook_ctx)
                                    if result is not None and not isinstance(
                                        result, Proceed
                                    ):
                                        decision = result
                                        break
                                if decision is None or isinstance(decision, Proceed):
                                    pass  # no-op, tool runs normally
                                elif isinstance(decision, RequireApproval):
                                    # suspend here and wait for human; convert outcome to Deny or Proceed
                                    approved = yield from self._request_approval(
                                        ctx,
                                        ctx.instance_id,
                                        tc,
                                        decision,
                                        turn=turn,
                                        call_index=idx,
                                    )
                                    hook_decisions[idx] = (
                                        Proceed()
                                        if approved
                                        else Deny(
                                            reason="approval was not granted or timed out"
                                        )
                                    )
                                    logger.debug(
                                        f"RequireApproval for tool '{fn_name_check}': {'approved' if approved else 'not approved'} (instance={ctx.instance_id})"
                                    )
                                else:
                                    hook_decisions[idx] = decision

                        ordered: List[Optional[Dict[str, Any]]] = [None] * len(
                            tool_calls
                        )

                        workflow_tasks: List[Any] = []
                        workflow_meta: List[Dict[str, Any]] = []
                        activity_tasks: List[Any] = []
                        activity_meta: List[Dict[str, Any]] = []
                        generator_tools: List[Any] = []
                        generator_meta: List[Dict[str, Any]] = []
                        sequential_dispatches: List[
                            Tuple[
                                _DispatchKind,
                                Callable[[], Any],
                                Dict[str, Any],
                                Optional[Dict[str, Any]],
                            ]
                        ] = []

                        for idx, tc in enumerate(tool_calls):
                            fn_name = tc["function"]["name"]

                            # check hook decisions for this tool call
                            hook_decision = hook_decisions.get(idx)

                            if isinstance(hook_decision, Deny):
                                # hook blocked the tool outright — synthesize a denial message
                                block_reason = (
                                    hook_decision.reason or "blocked by policy"
                                )
                                denial_msg = ToolMessage(
                                    content=f"Tool '{fn_name}' was not executed: {block_reason}.",
                                    role="tool",
                                    name=fn_name,
                                    tool_call_id=tc["id"],
                                )
                                ordered[idx] = denial_msg.model_dump()
                                logger.info(
                                    f"Skipping tool '{fn_name}': {block_reason} (instance={ctx.instance_id})"
                                )
                                continue

                            if isinstance(hook_decision, Skip):
                                # hook provided a result — use it directly without running the tool
                                skip_content = (
                                    str(hook_decision.result)
                                    if hook_decision.result is not None
                                    else f"Tool '{fn_name}' was skipped."
                                )
                                skip_msg = ToolMessage(
                                    content=skip_content,
                                    role="tool",
                                    name=fn_name,
                                    tool_call_id=tc["id"],
                                )
                                ordered[idx] = skip_msg.model_dump()
                                logger.info(
                                    f"Skipping tool '{fn_name}' with hook-provided result (instance={ctx.instance_id})"
                                )
                                continue

                            if (
                                isinstance(hook_decision, Mutate)
                                and hook_decision.payload is not None
                            ):
                                # hook mutated the arguments — rebuild tc with new payload
                                tc = {
                                    **tc,
                                    "function": {
                                        **tc.get("function", {}),
                                        "arguments": json.dumps(hook_decision.payload),
                                    },
                                }

                            tool_obj = self.tool_executor.get_tool(fn_name)

                            # ask_user only works when the session has a live stream
                            # channel: it emits USER_INPUT_REQUESTED on the stream and
                            # then suspends on an external event. With no stream_ctx
                            # (e.g. a non-streaming pub/sub session) the prompt reaches
                            # no UI and the workflow would hang until the timeout
                            # sentinel (~600s). Short-circuit at call time with a clear
                            # result instead of dispatching into that dead end.
                            if fn_name == ASK_USER_TOOL_NAME and not stream_ctx:
                                ordered[idx] = ToolMessage(
                                    content=(
                                        "ask_user is unavailable for this run: there is no "
                                        "interactive input channel (this session is not "
                                        "streaming). Continue without user input."
                                    ),
                                    role="tool",
                                    name=fn_name,
                                    tool_call_id=tc["id"],
                                ).model_dump()
                                logger.info(
                                    "Skipping ask_user for '%s': session has no stream "
                                    "channel (instance=%s)",
                                    fn_name,
                                    ctx.instance_id,
                                )
                                continue

                            # WorkflowContextInjectedTool instances get executed inline as workflow tasks so they can receive the workflow context.
                            # They must be executed in the workflow to have access to the ctx to call ctx.call_child_workflow,
                            # and cannot be ran within an activity bc activities do not have the workflow context.
                            if tool_obj and isinstance(
                                tool_obj, WorkflowContextInjectedTool
                            ):
                                raw_args = tc["function"].get("arguments", "")
                                try:
                                    args = json.loads(raw_args) if raw_args else {}
                                except json.JSONDecodeError as exc:
                                    raise AgentError(
                                        f"Failed to decode tool arguments for '{fn_name}': {exc}"
                                    ) from exc
                                # Only pass _child_instance_id for AgentWorkflowTool instances
                                # (agent-as-tool calls), not for other WorkflowContextInjectedTool types
                                call_kwargs = {
                                    "ctx": ctx,
                                    "_source_agent": self.name,
                                    **args,
                                }
                                # ask_user publishes its prompt on the session
                                # stream. Only it gets the context: MCP tools take
                                # **kwargs and would forward it as arguments.
                                if fn_name == ASK_USER_TOOL_NAME:
                                    call_kwargs["_stream_context"] = stream_ctx
                                if isinstance(tool_obj, AgentWorkflowTool):
                                    child_instance_id = str(uuid.uuid4())
                                    call_kwargs["_child_instance_id"] = (
                                        child_instance_id
                                    )
                                    if stream_ctx:
                                        child_stream_ctx = dict(stream_ctx)
                                        child_stream_ctx["parent_agent"] = self.name
                                        child_stream_ctx["parent_instance_id"] = (
                                            ctx.instance_id
                                        )
                                        child_stream_ctx["depth"] = (
                                            int(stream_ctx.get("depth", 0)) + 1
                                        )
                                        call_kwargs[
                                            "_stream_context"
                                        ] = (  # kwarg name, not metadata key
                                            child_stream_ctx
                                        )
                                    meta = {
                                        "order": idx,
                                        "tool_call": tc,
                                        "child_instance_id": child_instance_id,
                                    }
                                    workflow_meta.append(meta)
                                    if (
                                        self.execution.tool_execution_mode
                                        == ToolExecutionMode.SEQUENTIAL
                                    ):
                                        sequential_dispatches.append(
                                            (
                                                "agent_workflow",
                                                lambda tool_obj=tool_obj, call_kwargs=call_kwargs: (
                                                    tool_obj(**call_kwargs)
                                                ),
                                                meta,
                                                None,
                                            )
                                        )
                                    else:
                                        workflow_tasks.append(tool_obj(**call_kwargs))
                                else:
                                    # Non-agent context-injected tool. Calling it
                                    # returns either a Dapr workflow Task or a
                                    # generator (e.g. the built-in ask_user, whose
                                    # body yields workflow operations). A generator
                                    # must be driven inline with `yield from` and
                                    # cannot be scheduled into when_all, so route it
                                    # to a separate bucket.
                                    meta = {
                                        "order": idx,
                                        "tool_call": tc,
                                    }
                                    if (
                                        self.execution.tool_execution_mode
                                        == ToolExecutionMode.SEQUENTIAL
                                    ):
                                        sequential_dispatches.append(
                                            (
                                                "workflow",
                                                lambda tool_obj=tool_obj, call_kwargs=call_kwargs: (
                                                    tool_obj(**call_kwargs)
                                                ),
                                                meta,
                                                None,
                                            )
                                        )
                                    else:
                                        produced = tool_obj(**call_kwargs)
                                        if inspect.isgenerator(produced):
                                            generator_meta.append(meta)
                                            generator_tools.append(produced)
                                        else:
                                            workflow_meta.append(meta)
                                            workflow_tasks.append(produced)
                            # Invoke and execute regular tools.
                            else:
                                meta = {
                                    "order": idx,
                                    "tool_call": tc,
                                }
                                activity_meta.append(meta)
                                activity_input = {
                                    "tool_call": tc,
                                    "instance_id": ctx.instance_id,
                                    "order": idx,
                                }
                                if (
                                    self.execution.tool_execution_mode
                                    == ToolExecutionMode.SEQUENTIAL
                                ):
                                    sequential_dispatches.append(
                                        (
                                            "activity",
                                            lambda activity_input=activity_input: (
                                                self._schedule_run_tool(
                                                    ctx, activity_input
                                                )
                                            ),
                                            meta,
                                            activity_input,
                                        )
                                    )
                                else:
                                    activity_input["time"] = (
                                        ctx.current_utc_datetime.isoformat()
                                    )
                                    activity_tasks.append(
                                        self._schedule_run_tool(ctx, activity_input)
                                    )

                        all_tasks = workflow_tasks + activity_tasks

                        # Emit TURN_PAUSED before dispatching agent-as-tool
                        # calls so UIs know this agent is waiting on child
                        # workflows. The paired TURN_RESUMED is emitted
                        # after the fan-out yield below. Note: this is
                        # intentionally the child-agent split only — pure
                        # tool runs don't pause the agent visually.
                        child_agent_dispatches = [
                            m for m in workflow_meta if m.get("child_instance_id")
                        ]
                        if stream_ctx and child_agent_dispatches:
                            yield ctx.call_activity(
                                self._activity_name(self.publish_stream_event),
                                input={
                                    "stream_context": stream_ctx,
                                    "instance_id": ctx.instance_id,
                                    "event_type": "turn_paused",
                                    "turn": turn,
                                    "event_data": {
                                        "reason": "child_agent_dispatch",
                                        "children": [
                                            {
                                                "child_agent": m["tool_call"][
                                                    "function"
                                                ]["name"],
                                                "child_instance_id": m[
                                                    "child_instance_id"
                                                ],
                                            }
                                            for m in child_agent_dispatches
                                        ],
                                    },
                                },
                                retry_policy=self._retry_policy,
                            )

                        if (
                            self.execution.tool_execution_mode
                            == ToolExecutionMode.SEQUENTIAL
                        ):
                            # Schedule each tool only once the previous one has
                            # finished; the replies are already in call order.
                            results: List[Any] = []
                            for (
                                dispatch_kind,
                                dispatch,
                                meta,
                                activity_input,
                            ) in sequential_dispatches:
                                if activity_input is not None:
                                    activity_input["time"] = (
                                        ctx.current_utc_datetime.isoformat()
                                    )
                                tool_task = dispatch()
                                if inspect.isgenerator(tool_task):
                                    result = yield from tool_task
                                else:
                                    result = yield tool_task

                                if dispatch_kind == "activity":
                                    ordered[meta["order"]] = result
                                else:
                                    tc = meta["tool_call"]
                                    ordered[meta["order"]] = ToolMessage(
                                        content=serialize_tool_result(result),
                                        role="tool",
                                        name=tc["function"]["name"],
                                        tool_call_id=tc["id"],
                                    ).model_dump()
                        elif not all_tasks:
                            results = []
                        else:
                            results = yield wf.when_all(all_tasks)

                        if stream_ctx and child_agent_dispatches:
                            yield ctx.call_activity(
                                self._activity_name(self.publish_stream_event),
                                input={
                                    "stream_context": stream_ctx,
                                    "instance_id": ctx.instance_id,
                                    "event_type": "turn_resumed",
                                    "turn": turn,
                                    "event_data": {
                                        "children": [
                                            {
                                                "child_agent": m["tool_call"][
                                                    "function"
                                                ]["name"],
                                                "child_instance_id": m[
                                                    "child_instance_id"
                                                ],
                                            }
                                            for m in child_agent_dispatches
                                        ],
                                    },
                                },
                                retry_policy=self._retry_policy,
                            )

                        for meta, res in zip(
                            workflow_meta, results[: len(workflow_tasks)]
                        ):
                            tc = meta["tool_call"]
                            fn_name = tc["function"]["name"]
                            serialized = serialize_tool_result(res)
                            tool_msg = ToolMessage(
                                content=serialized,
                                role="tool",
                                name=fn_name,
                                tool_call_id=tc["id"],
                            )
                            ordered[meta["order"]] = tool_msg.model_dump()

                        for meta, res in zip(
                            activity_meta, results[len(workflow_tasks) :]
                        ):
                            ordered[meta["order"]] = res

                        # Drive generator-bodied workflow tools (e.g. ask_user)
                        # inline. They yield workflow operations and return a
                        # result; they must be advanced with `yield from`, not
                        # scheduled into when_all.
                        for gmeta, gen in zip(generator_meta, generator_tools):
                            gen_result = yield from gen
                            tc_g = gmeta["tool_call"]
                            ordered[gmeta["order"]] = ToolMessage(
                                content=serialize_tool_result(gen_result),
                                role="tool",
                                name=tc_g["function"]["name"],
                                tool_call_id=tc_g["id"],
                            ).model_dump()

                        # Every tool call of the turn gets exactly one reply, in call
                        # order; the next call_llm carries them as its new messages.
                        transcript.add(*(tr for tr in ordered if tr is not None))
                        continue

                    final_message = assistant_response
                    logger.debug(
                        f"Agent {self.name} produced final response on turn {turn} (instance={ctx.instance_id})",
                    )
                    break
                else:
                    # Loop exhausted without a terminating reply → surface a friendly notice.
                    base = final_message.get("content") or ""
                    if base:
                        base = base.rstrip() + "\n\n"
                    base += (
                        "I reached the maximum number of reasoning steps before I could finish. "
                        "Please rephrase or provide more detail so I can try again."
                    )
                    final_message = {"role": "assistant", "content": base}
                    logger.warning(
                        f"Agent {self.name} hit max iterations ({self.execution.max_iterations}) without a final response (instance={ctx.instance_id})",
                    )

        except Exception as exc:  # noqa: BLE001
            logger.exception(f"Agent {self.name} workflow failed: {exc}")
            _workflow_exc = exc
            final_message = {"role": "assistant", "content": f"Error: {str(exc)}"}

        # Orchestrators broadcast the final message to the team for context sharing.
        # Non-orchestrators with broadcast_topic_name are subscribers only.
        if self.broadcast_topic_name and self.orchestrator:
            yield ctx.call_activity(
                self._activity_name(self.broadcast_to_team),
                input={"message": final_message},
                retry_policy=self._retry_policy,
            )

        # Orchestrators summarize in orchestration_workflow, where the LLM calls ran.
        if (
            self.memory is not None
            and self._memory.summarize_on_completion
            and not self._orchestration_strategy
        ):
            yield ctx.call_activity(
                self._activity_name(self.summarize),
                input={"instance_id": ctx.instance_id, **transcript.payload()},
                retry_policy=self._retry_policy,
            )

        yield ctx.call_activity(
            self._activity_name(self.finalize_workflow),
            input={
                "instance_id": ctx.instance_id,
                "final_message": final_message,
                "stream_context": stream_ctx,
            },
            retry_policy=self._retry_policy,
        )

        if _workflow_exc is not None:
            verdict = DaprWorkflowStatus.FAILED
        elif turn == self.execution.max_iterations:
            ctx.set_custom_status("max_iterations_reached")
            logger.info(
                "Workflow reached max iterations without final response (instance=%s)",
                ctx.instance_id,
            )
            verdict = DaprWorkflowStatus.COMPLETED
        else:
            verdict = DaprWorkflowStatus.COMPLETED
        logger.info(
            "Workflow %s finalized for agent %s with verdict=%s",
            ctx.instance_id,
            self.name,
            verdict,
        )

        if _workflow_exc is not None:
            raise AgentError(
                f"Agent {self.name} workflow failed: {_workflow_exc}"
            ) from _workflow_exc

        return final_message

    def _agent_workflow_legacy(self, ctx: wf.DaprWorkflowContext, message: dict):
        """
        Primary workflow loop reacting to `TriggerAction` pub/sub messages.

        Args:
            ctx: Dapr workflow context injected by the runtime.
            message: Trigger payload; may include task string and metadata.

        Returns:
            Final assistant message as a dict.

        Raises:
            AgentError: If the loop finishes without producing a final response.
        """
        task = message.get("task")
        metadata = message.get(MESSAGE_METADATA, {}) or {}

        # Propagate OTel/parent workflow relations if present.
        otel_span_context = message.get("_otel_span_context")
        if "workflow_instance_id" in message:
            metadata["triggering_workflow_instance_id"] = message[
                "workflow_instance_id"
            ]

        trigger_instance_id = metadata.get("triggering_workflow_instance_id")
        source = metadata.get("source") or "direct"

        logger.info(f"Initial message from {source} -> {self.name}")

        # Resolve streaming context for this workflow instance. The root
        # synthesizes from an inbound ``_stream_listener_config``; children
        # inherit the parent's ``_stream_context`` and extend call_path.
        stream_ctx = self._resolve_stream_context(
            metadata=metadata,
            instance_id=ctx.instance_id,
            otel_span_context=otel_span_context,
        )

        # Record initial entry via activity to keep deterministic/replay-friendly I/O.
        yield ctx.call_activity(
            self._activity_name(self.record_initial_entry),
            input={
                "instance_id": ctx.instance_id,
                "source": source,
                "triggering_workflow_instance_id": trigger_instance_id,
                "trace_context": otel_span_context,
                "stream_context": stream_ctx,
            },
            retry_policy=self._retry_policy,
        )

        # Discover is_tool=True agents from registry and resolve any string-named tools.
        if self.registry:
            yield ctx.call_activity(
                self._activity_name(self.load_tools),
                retry_policy=self._retry_policy,
            )

        final_message: Dict[str, Any] = {}
        turn = 0
        _workflow_exc: Optional[Exception] = None

        try:
            # Delegate to orchestration workflow if this agent is an orchestrator
            if self._orchestration_strategy:
                logger.info(
                    "Agent %s delegating to orchestration_workflow (instance=%s)",
                    self.name,
                    ctx.instance_id,
                )

                orch_input: Dict[str, Any] = {
                    "task": task,
                    "instance_id": ctx.instance_id,
                    "triggering_workflow_instance_id": trigger_instance_id,
                    "start_time": ctx.current_utc_datetime.isoformat(),
                }
                if stream_ctx:
                    orch_input[MESSAGE_METADATA] = {STREAM_CONTEXT: stream_ctx}
                final_message = yield ctx.call_child_workflow(
                    workflow=orchestration_workflow_id(self.name, infra=self._infra),
                    input=orch_input,
                    retry_policy=self._retry_policy,
                )

                logger.info(
                    "Orchestration workflow completed (instance=%s)",
                    ctx.instance_id,
                )

            # Delegate to an AgentExecutorBase (stateful agent runtime) if one is
            # attached. The executor owns the tool/reasoning loop; we drive its
            # event stream in run_executor and run tool approvals here.
            elif self.executor is not None:
                final_message = yield from self._executor_workflow_legacy(
                    ctx, task=task, source=source, message=message
                )

            # Standard agent execution loop
            else:
                for turn in range(1, self.execution.max_iterations + 1):
                    logger.debug(
                        "Agent %s turn %d/%d (instance=%s)",
                        self.name,
                        turn,
                        self.execution.max_iterations,
                        ctx.instance_id,
                    )

                    assistant_response: Dict[str, Any] = yield ctx.call_activity(
                        self._activity_name(self.call_llm),
                        input={
                            "task": task,
                            "instance_id": ctx.instance_id,
                            "time": ctx.current_utc_datetime.isoformat(),
                            "source": source,
                            "turn": turn,
                        },
                        retry_policy=self._retry_policy,
                    )
                    tool_calls = assistant_response.get("tool_calls") or []
                    if tool_calls:
                        logger.debug(
                            "Agent %s executing %d tool call(s) on turn %d",
                            self.name,
                            len(tool_calls),
                            turn,
                        )

                        # hook pass: run before_tool_call for every tool in this turn and collect decisions before dispatching anything.
                        # Keyed by position: tool_call_id can be "" or repeated.
                        # Upgrade note: before this keying, calls sharing a tool_call_id
                        # with mixed decisions were dispatched differently. A run paused
                        # inside such a turn across the upgrade replays different
                        # activities and can fail with a non-determinism error; drain or
                        # restart those runs before upgrading.
                        hook_decisions: Dict[int, HookDecision] = {}
                        if self._hooks and self._hooks.before_tool_call:
                            for idx, tc in enumerate(tool_calls):
                                fn_name_check = tc["function"]["name"]
                                tool_obj_check = self.tool_executor.get_tool(
                                    fn_name_check
                                )
                                raw_args_check = tc["function"].get("arguments", "")
                                try:
                                    hook_payload = (
                                        json.loads(raw_args_check)
                                        if raw_args_check
                                        else {}
                                    )
                                except json.JSONDecodeError:
                                    hook_payload = {}
                                hook_ctx = ToolHookContext(
                                    step_name=fn_name_check,
                                    source=getattr(tool_obj_check, "source", "local"),
                                    payload=hook_payload,
                                    tool_call_id=tc["id"],
                                )
                                decision = None
                                for hook in self._hooks.before_tool_call:
                                    result = hook(hook_ctx)
                                    if result is not None and not isinstance(
                                        result, Proceed
                                    ):
                                        decision = result
                                        break
                                if decision is None or isinstance(decision, Proceed):
                                    pass  # no-op, tool runs normally
                                elif isinstance(decision, RequireApproval):
                                    # suspend here and wait for human; convert outcome to Deny or Proceed
                                    approved = yield from self._request_approval(
                                        ctx,
                                        ctx.instance_id,
                                        tc,
                                        decision,
                                        turn=turn,
                                        call_index=idx,
                                    )
                                    hook_decisions[idx] = (
                                        Proceed()
                                        if approved
                                        else Deny(
                                            reason="approval was not granted or timed out"
                                        )
                                    )
                                    logger.debug(
                                        f"RequireApproval for tool '{fn_name_check}': {'approved' if approved else 'not approved'} (instance={ctx.instance_id})"
                                    )
                                else:
                                    hook_decisions[idx] = decision

                        ordered: List[Optional[Dict[str, Any]]] = [None] * len(
                            tool_calls
                        )

                        workflow_tasks: List[Any] = []
                        workflow_meta: List[Dict[str, Any]] = []
                        activity_tasks: List[Any] = []
                        activity_meta: List[Dict[str, Any]] = []
                        generator_tools: List[Any] = []
                        generator_meta: List[Dict[str, Any]] = []
                        sequential_dispatches: List[
                            Tuple[
                                _DispatchKind,
                                Callable[[], Any],
                                Dict[str, Any],
                                Optional[Dict[str, Any]],
                            ]
                        ] = []

                        for idx, tc in enumerate(tool_calls):
                            fn_name = tc["function"]["name"]

                            # check hook decisions for this tool call
                            hook_decision = hook_decisions.get(idx)

                            if isinstance(hook_decision, Deny):
                                # hook blocked the tool outright — synthesize a denial message
                                block_reason = (
                                    hook_decision.reason or "blocked by policy"
                                )
                                denial_msg = ToolMessage(
                                    content=f"Tool '{fn_name}' was not executed: {block_reason}.",
                                    role="tool",
                                    name=fn_name,
                                    tool_call_id=tc["id"],
                                )
                                ordered[idx] = denial_msg.model_dump()
                                logger.info(
                                    f"Skipping tool '{fn_name}': {block_reason} (instance={ctx.instance_id})"
                                )
                                continue

                            if isinstance(hook_decision, Skip):
                                # hook provided a result — use it directly without running the tool
                                skip_content = (
                                    str(hook_decision.result)
                                    if hook_decision.result is not None
                                    else f"Tool '{fn_name}' was skipped."
                                )
                                skip_msg = ToolMessage(
                                    content=skip_content,
                                    role="tool",
                                    name=fn_name,
                                    tool_call_id=tc["id"],
                                )
                                ordered[idx] = skip_msg.model_dump()
                                logger.info(
                                    f"Skipping tool '{fn_name}' with hook-provided result (instance={ctx.instance_id})"
                                )
                                continue

                            if (
                                isinstance(hook_decision, Mutate)
                                and hook_decision.payload is not None
                            ):
                                # hook mutated the arguments — rebuild tc with new payload
                                tc = {
                                    **tc,
                                    "function": {
                                        **tc.get("function", {}),
                                        "arguments": json.dumps(hook_decision.payload),
                                    },
                                }

                            tool_obj = self.tool_executor.get_tool(fn_name)

                            # ask_user only works when the session has a live stream
                            # channel: it emits USER_INPUT_REQUESTED on the stream and
                            # then suspends on an external event. With no stream_ctx
                            # (e.g. a non-streaming pub/sub session) the prompt reaches
                            # no UI and the workflow would hang until the timeout
                            # sentinel (~600s). Short-circuit at call time with a clear
                            # result instead of dispatching into that dead end.
                            if fn_name == ASK_USER_TOOL_NAME and not stream_ctx:
                                ordered[idx] = ToolMessage(
                                    content=(
                                        "ask_user is unavailable for this run: there is no "
                                        "interactive input channel (this session is not "
                                        "streaming). Continue without user input."
                                    ),
                                    role="tool",
                                    name=fn_name,
                                    tool_call_id=tc["id"],
                                ).model_dump()
                                logger.info(
                                    "Skipping ask_user for '%s': session has no stream "
                                    "channel (instance=%s)",
                                    fn_name,
                                    ctx.instance_id,
                                )
                                continue

                            # WorkflowContextInjectedTool instances get executed inline as workflow tasks so they can receive the workflow context.
                            # They must be executed in the workflow to have access to the ctx to call ctx.call_child_workflow,
                            # and cannot be ran within an activity bc activities do not have the workflow context.
                            if tool_obj and isinstance(
                                tool_obj, WorkflowContextInjectedTool
                            ):
                                raw_args = tc["function"].get("arguments", "")
                                try:
                                    args = json.loads(raw_args) if raw_args else {}
                                except json.JSONDecodeError as exc:
                                    raise AgentError(
                                        f"Failed to decode tool arguments for '{fn_name}': {exc}"
                                    ) from exc
                                # Only pass _child_instance_id for AgentWorkflowTool instances
                                # (agent-as-tool calls), not for other WorkflowContextInjectedTool types
                                call_kwargs = {
                                    "ctx": ctx,
                                    "_source_agent": self.name,
                                    **args,
                                }
                                if isinstance(tool_obj, AgentWorkflowTool):
                                    child_instance_id = str(uuid.uuid4())
                                    call_kwargs["_child_instance_id"] = (
                                        child_instance_id
                                    )
                                    if stream_ctx:
                                        child_stream_ctx = dict(stream_ctx)
                                        child_stream_ctx["parent_agent"] = self.name
                                        child_stream_ctx["parent_instance_id"] = (
                                            ctx.instance_id
                                        )
                                        child_stream_ctx["depth"] = (
                                            int(stream_ctx.get("depth", 0)) + 1
                                        )
                                        call_kwargs[
                                            "_stream_context"
                                        ] = (  # kwarg name, not metadata key
                                            child_stream_ctx
                                        )
                                    meta = {
                                        "order": idx,
                                        "tool_call": tc,
                                        "child_instance_id": child_instance_id,
                                    }
                                    workflow_meta.append(meta)
                                    if (
                                        self.execution.tool_execution_mode
                                        == ToolExecutionMode.SEQUENTIAL
                                    ):
                                        sequential_dispatches.append(
                                            (
                                                "agent_workflow",
                                                lambda tool_obj=tool_obj, call_kwargs=call_kwargs: (
                                                    tool_obj(**call_kwargs)
                                                ),
                                                meta,
                                                None,
                                            )
                                        )
                                    else:
                                        meta["dispatch_time"] = (
                                            ctx.current_utc_datetime.isoformat()
                                        )
                                        workflow_tasks.append(tool_obj(**call_kwargs))
                                else:
                                    # Non-agent context-injected tool. Calling it
                                    # returns either a Dapr workflow Task or a
                                    # generator (e.g. the built-in ask_user, whose
                                    # body yields workflow operations). A generator
                                    # must be driven inline with `yield from` and
                                    # cannot be scheduled into when_all, so route it
                                    # to a separate bucket.
                                    meta = {
                                        "order": idx,
                                        "tool_call": tc,
                                    }
                                    if (
                                        self.execution.tool_execution_mode
                                        == ToolExecutionMode.SEQUENTIAL
                                    ):
                                        sequential_dispatches.append(
                                            (
                                                "workflow",
                                                lambda tool_obj=tool_obj, call_kwargs=call_kwargs: (
                                                    tool_obj(**call_kwargs)
                                                ),
                                                meta,
                                                None,
                                            )
                                        )
                                    else:
                                        meta["dispatch_time"] = (
                                            ctx.current_utc_datetime.isoformat()
                                        )
                                        produced = tool_obj(**call_kwargs)
                                        if inspect.isgenerator(produced):
                                            generator_meta.append(meta)
                                            generator_tools.append(produced)
                                        else:
                                            workflow_meta.append(meta)
                                            workflow_tasks.append(produced)
                            # Invoke and execute regular tools.
                            else:
                                meta = {
                                    "order": idx,
                                    "tool_call": tc,
                                }
                                activity_meta.append(meta)
                                activity_input = {
                                    "tool_call": tc,
                                    "instance_id": ctx.instance_id,
                                    "order": idx,
                                }
                                if (
                                    self.execution.tool_execution_mode
                                    == ToolExecutionMode.SEQUENTIAL
                                ):
                                    sequential_dispatches.append(
                                        (
                                            "activity",
                                            lambda activity_input=activity_input: (
                                                self._schedule_run_tool(
                                                    ctx, activity_input
                                                )
                                            ),
                                            meta,
                                            activity_input,
                                        )
                                    )
                                else:
                                    meta["dispatch_time"] = (
                                        ctx.current_utc_datetime.isoformat()
                                    )
                                    activity_input["time"] = meta["dispatch_time"]
                                    activity_tasks.append(
                                        self._schedule_run_tool(ctx, activity_input)
                                    )

                        all_tasks = workflow_tasks + activity_tasks

                        # Emit TURN_PAUSED before dispatching agent-as-tool
                        # calls so UIs know this agent is waiting on child
                        # workflows. The paired TURN_RESUMED is emitted
                        # after the fan-out yield below. Note: this is
                        # intentionally the child-agent split only — pure
                        # tool runs don't pause the agent visually.
                        child_agent_dispatches = [
                            m for m in workflow_meta if m.get("child_instance_id")
                        ]
                        if stream_ctx and child_agent_dispatches:
                            yield ctx.call_activity(
                                self._activity_name(self.publish_stream_event),
                                input={
                                    "instance_id": ctx.instance_id,
                                    "event_type": "turn_paused",
                                    "turn": turn,
                                    "event_data": {
                                        "reason": "child_agent_dispatch",
                                        "children": [
                                            {
                                                "child_agent": m["tool_call"][
                                                    "function"
                                                ]["name"],
                                                "child_instance_id": m[
                                                    "child_instance_id"
                                                ],
                                            }
                                            for m in child_agent_dispatches
                                        ],
                                    },
                                },
                                retry_policy=self._retry_policy,
                            )

                        if (
                            self.execution.tool_execution_mode
                            == ToolExecutionMode.SEQUENTIAL
                        ):
                            results: List[Any] = []
                            for (
                                dispatch_kind,
                                dispatch,
                                meta,
                                activity_input,
                            ) in sequential_dispatches:
                                dispatch_time = ctx.current_utc_datetime.isoformat()
                                meta["dispatch_time"] = dispatch_time
                                if activity_input is not None:
                                    activity_input["time"] = dispatch_time
                                task = dispatch()
                                if inspect.isgenerator(task):
                                    if dispatch_kind == "workflow":
                                        generator_meta.append(meta)
                                    result = yield from task
                                else:
                                    if dispatch_kind == "workflow":
                                        workflow_meta.append(meta)
                                    result = yield task

                                if dispatch_kind == "activity":
                                    ordered[meta["order"]] = result
                                else:
                                    tc = meta["tool_call"]
                                    ordered[meta["order"]] = ToolMessage(
                                        content=serialize_tool_result(result),
                                        role="tool",
                                        name=tc["function"]["name"],
                                        tool_call_id=tc["id"],
                                    ).model_dump()
                        elif not all_tasks:
                            results = []
                        else:
                            results = yield wf.when_all(all_tasks)

                        if stream_ctx and child_agent_dispatches:
                            yield ctx.call_activity(
                                self._activity_name(self.publish_stream_event),
                                input={
                                    "instance_id": ctx.instance_id,
                                    "event_type": "turn_resumed",
                                    "turn": turn,
                                    "event_data": {
                                        "children": [
                                            {
                                                "child_agent": m["tool_call"][
                                                    "function"
                                                ]["name"],
                                                "child_instance_id": m[
                                                    "child_instance_id"
                                                ],
                                            }
                                            for m in child_agent_dispatches
                                        ],
                                    },
                                },
                                retry_policy=self._retry_policy,
                            )

                        for meta, res in zip(
                            workflow_meta, results[: len(workflow_tasks)]
                        ):
                            tc = meta["tool_call"]
                            fn_name = tc["function"]["name"]
                            serialized = serialize_tool_result(res)
                            tool_msg = ToolMessage(
                                content=serialized,
                                role="tool",
                                name=fn_name,
                                tool_call_id=tc["id"],
                            )
                            ordered[meta["order"]] = tool_msg.model_dump()

                        for meta, res in zip(
                            activity_meta, results[len(workflow_tasks) :]
                        ):
                            ordered[meta["order"]] = res

                        # Drive generator-bodied workflow tools (e.g. ask_user)
                        # inline. They yield workflow operations and return a
                        # result; they must be advanced with `yield from`, not
                        # scheduled into when_all.
                        for gmeta, gen in zip(generator_meta, generator_tools):
                            gen_result = yield from gen
                            tc_g = gmeta["tool_call"]
                            ordered[gmeta["order"]] = ToolMessage(
                                content=serialize_tool_result(gen_result),
                                role="tool",
                                name=tc_g["function"]["name"],
                                tool_call_id=tc_g["id"],
                            ).model_dump()

                        tool_results = [tr for tr in ordered if tr is not None]
                        tool_calls_by_id = {
                            meta["tool_call"]["id"]: {
                                "tool_call": meta["tool_call"],
                                "is_agent_call": True,
                                "child_instance_id": meta.get("child_instance_id"),
                                "dispatch_time": meta.get("dispatch_time"),
                            }
                            for meta in workflow_meta
                        }
                        tool_calls_by_id.update(
                            {
                                meta["tool_call"]["id"]: {
                                    "tool_call": meta["tool_call"],
                                    "is_agent_call": False,
                                    "dispatch_time": meta.get("dispatch_time"),
                                }
                                for meta in activity_meta
                            }
                        )
                        tool_calls_by_id.update(
                            {
                                meta["tool_call"]["id"]: {
                                    "tool_call": meta["tool_call"],
                                    "is_agent_call": False,
                                    "dispatch_time": meta.get("dispatch_time"),
                                }
                                for meta in generator_meta
                            }
                        )
                        # tool_calls_by_id loses calls that share a tool_call_id
                        # ("" or repeated), so also send the metadata by position,
                        # aligned with tool_results.
                        meta_by_order: Dict[int, Dict[str, Any]] = {}
                        for meta in workflow_meta:
                            meta_by_order[meta["order"]] = {
                                "tool_call": meta["tool_call"],
                                "is_agent_call": True,
                                "child_instance_id": meta.get("child_instance_id"),
                                "dispatch_time": meta.get("dispatch_time"),
                            }
                        for meta in activity_meta + generator_meta:
                            meta_by_order[meta["order"]] = {
                                "tool_call": meta["tool_call"],
                                "is_agent_call": False,
                                "dispatch_time": meta.get("dispatch_time"),
                            }
                        # include hook-blocked/skipped tool calls so save_tool_results
                        # can record them in tool_history for observability. Both
                        # payloads get the same dict so they cannot disagree.
                        for idx, tc in enumerate(tool_calls):
                            decision_for_tracking = hook_decisions.get(idx)
                            if isinstance(decision_for_tracking, (Deny, Skip)):
                                hook_meta: Dict[str, Any] = {
                                    "tool_call": tc,
                                    "is_agent_call": False,
                                    "dispatch_time": ctx.current_utc_datetime.isoformat(),
                                    "hook_decision": (
                                        "denied"
                                        if isinstance(decision_for_tracking, Deny)
                                        else "skipped"
                                    ),
                                }
                                tool_calls_by_id[tc["id"]] = hook_meta
                                meta_by_order[idx] = hook_meta
                        tool_call_meta = [
                            meta_by_order.get(idx)
                            for idx, tr in enumerate(ordered)
                            if tr is not None
                        ]
                        yield ctx.call_activity(
                            self._activity_name(self.save_tool_results),
                            input={
                                "tool_results": tool_results,
                                "instance_id": ctx.instance_id,
                                "tool_calls_by_id": tool_calls_by_id,
                                "tool_call_meta": tool_call_meta,
                            },
                            retry_policy=self._retry_policy,
                        )
                        task = None  # prepare for next turn
                        continue

                    final_message = assistant_response
                    logger.debug(
                        f"Agent {self.name} produced final response on turn {turn} (instance={ctx.instance_id})",
                    )
                    break
                else:
                    # Loop exhausted without a terminating reply → surface a friendly notice.
                    base = final_message.get("content") or ""
                    if base:
                        base = base.rstrip() + "\n\n"
                    base += (
                        "I reached the maximum number of reasoning steps before I could finish. "
                        "Please rephrase or provide more detail so I can try again."
                    )
                    final_message = {"role": "assistant", "content": base}
                    logger.warning(
                        f"Agent {self.name} hit max iterations ({self.execution.max_iterations}) without a final response (instance={ctx.instance_id})",
                    )

        except Exception as exc:  # noqa: BLE001
            logger.exception(f"Agent {self.name} workflow failed: {exc}")
            _workflow_exc = exc
            final_message = {"role": "assistant", "content": f"Error: {str(exc)}"}

        # Orchestrators broadcast the final message to the team for context sharing.
        # Non-orchestrators with broadcast_topic_name are subscribers only.
        if self.broadcast_topic_name and self.orchestrator:
            yield ctx.call_activity(
                self._activity_name(self.broadcast_to_team),
                input={"message": final_message},
                retry_policy=self._retry_policy,
            )

        if self.memory is not None and self._memory.summarize_on_completion:
            yield ctx.call_activity(
                self._activity_name(self.summarize),
                input={},
                retry_policy=self._retry_policy,
            )

        # Finalize the workflow entry in durable state.
        yield ctx.call_activity(
            self._activity_name(self.finalize_workflow),
            input={
                "instance_id": ctx.instance_id,
                "final_output": final_message.get("content", ""),
                "end_time": ctx.current_utc_datetime.isoformat(),
                "triggering_workflow_instance_id": trigger_instance_id,
                "final_message": final_message,
            },
            retry_policy=self._retry_policy,
        )

        if _workflow_exc is not None:
            verdict = DaprWorkflowStatus.FAILED
        elif turn == self.execution.max_iterations:
            ctx.set_custom_status("max_iterations_reached")
            logger.info(
                "Workflow reached max iterations without final response (instance=%s)",
                ctx.instance_id,
            )
            verdict = DaprWorkflowStatus.COMPLETED
        else:
            verdict = DaprWorkflowStatus.COMPLETED
        logger.info(
            "Workflow %s finalized for agent %s with verdict=%s",
            ctx.instance_id,
            self.name,
            verdict,
        )

        if _workflow_exc is not None:
            raise AgentError(
                f"Agent {self.name} workflow failed: {_workflow_exc}"
            ) from _workflow_exc

        return final_message

    def _schedule_run_tool(
        self, ctx: wf.DaprWorkflowContext, activity_input: Dict[str, Any]
    ) -> Any:
        """
        Schedule one ``run_tool`` activity.

        With ``tool_call_headers`` set, the run's start event is propagated to
        the activity (``START_EVENT_ONLY``) so it can derive the headers from it.
        Propagation does not change which activities run or their order, so
        turning it on or off is replay-safe.

        Args:
            ctx: The workflow context.
            activity_input: The activity's input.

        Returns:
            The scheduled activity task.
        """
        if self._tool_call_headers is None:
            return ctx.call_activity(
                self._activity_name(self.run_tool),
                input=activity_input,
                retry_policy=self._retry_policy,
            )
        # Only the start event: the run's full history grows with every turn
        # and can exceed the gRPC message limit. A 1.18 engine without this
        # scope builds the caller's own chunk for any scope other than NONE
        # (durabletask-go AssembleProtoPropagatedHistory), i.e. OWN_HISTORY,
        # which also carries the start event.
        return ctx.call_activity(
            self._activity_name(self.run_tool),
            input=activity_input,
            retry_policy=self._retry_policy,
            propagation=wf.PropagationScope.START_EVENT_ONLY,
        )

    # human-in-the-loop helpers
    def _call_llm_step(
        self,
        ctx: wf.DaprWorkflowContext,
        transcript: Transcript,
        payload: Dict[str, Any],
        prompt: Optional[str] = None,
    ):
        """
        Run ``call_llm`` on the conversation so far; ``yield from`` it.

        Args:
            ctx: Workflow context.
            transcript: The workflow's conversation cursor, advanced on return.
            payload: ``call_llm`` input besides the conversation keys.
            prompt: Optional user message to add before the call.

        Returns:
            The assistant message.
        """
        if prompt is not None:
            transcript.add({"role": "user", "content": prompt})
        response: Dict[str, Any] = yield ctx.call_activity(
            self._activity_name(self.call_llm),
            input={**payload, **transcript.payload()},
            retry_policy=self._retry_policy,
        )
        transcript.advance(response)
        return response

    def _request_approval(
        self,
        ctx: wf.DaprWorkflowContext,
        instance_id: str,
        tool_call: Dict[str, Any],
        decision: RequireApproval,
        *,
        turn: int,
        call_index: int,
    ):
        """
        Pause the workflow and wait for a human to approve or deny a tool call.

        Called with ``yield from``; see ``_await_approval`` for the flow.

        Returns:
            True if the human approved, False if not approved or the timeout elapsed.
        """
        approved, _ = yield from self._await_approval(
            ctx,
            instance_id,
            tool_call,
            decision,
            turn=turn,
            call_index=call_index,
        )
        return approved

    def _await_approval(
        self,
        ctx: wf.DaprWorkflowContext,
        instance_id: str,
        tool_call: Dict[str, Any],
        decision: RequireApproval,
        *,
        turn: int,
        call_index: int,
        source: Optional[str] = None,
    ):
        """
        Pause the workflow and wait for a human to approve or deny a tool call.

        Called with ``yield from`` from agent_workflow when a before_tool_call hook
        returns RequireApproval. Publishes an ApprovalRequiredEvent, then suspends via
        wait_for_external_event. On replay, the activity result is cached so the
        publish does not fire again.

        The approval request id is scoped to the turn and the call's position in
        that turn, not to the LLM-assigned tool_call_id, which models reuse across
        turns (``call_0``) and may leave empty or repeat within a turn. A response
        whose ``approval_request_id`` does not match the pending request is ignored.

        Args:
            ctx: Dapr workflow context.
            instance_id: Running workflow instance ID.
            tool_call: Tool call dict with 'id' and 'function' keys.
            decision: The RequireApproval decision returned by the hook.
            turn: The agent loop turn that produced this tool call.
            call_index: Position of this call in the turn's ``tool_calls``.
            source: Where the tool comes from ('local', 'mcp', ...); looked up
                in the agent's tool executor when omitted.

        Returns:
            ``(approved, reason)``: ``approved`` is False when not approved or
            the timeout elapsed; ``reason`` is the approver's reason, if any.
        """
        approval_config = self.execution.approval
        fn_name = tool_call.get("function", {}).get("name", "unknown")
        tool_call_id = tool_call.get("id", "")

        # use the decision's timeout first, then fall back to the agent-level default
        timeout_seconds = (
            decision.timeout_seconds
            if decision.timeout_seconds is not None
            else approval_config.default_timeout_seconds
        )

        approval_request_id = _approval_request_id(
            instance_id,
            ctx.current_utc_datetime.isoformat(),
            turn,
            call_index,
            tool_call_id,
        )

        raw_args = tool_call.get("function", {}).get("arguments", "")
        try:
            tool_args = json.loads(raw_args) if raw_args else {}
        except json.JSONDecodeError:
            tool_args = {}

        if source is None:
            tool_obj = self.tool_executor.get_tool(fn_name)
            source = getattr(tool_obj, "source", "local")
        approval_event = ApprovalRequiredEvent(
            approval_request_id=approval_request_id,
            instance_id=instance_id,
            step_name=fn_name,
            step_kind="tool",
            source=source,
            tool_call_id=tool_call_id,
            tool_arguments=tool_args,
            timeout_seconds=timeout_seconds,
            instructions=decision.instructions,
        )

        logger.info(
            f"Requesting approval: tool='{fn_name}' approval_request_id={approval_request_id} instance={instance_id} timeout={timeout_seconds}s"
        )

        # Always yield this activity unconditionally — DurableTask returns the cached
        # result on replay without re-executing the function
        published_id = yield ctx.call_activity(
            self._activity_name(self.publish_approval_request),
            input={
                "event": approval_event.model_dump(mode="json"),
                "pubsub_name": approval_config.pubsub_name,
                "topic": approval_config.topic,
            },
            retry_policy=self._retry_policy,
        )
        accepted_ids = self._accepted_approval_ids(
            published_id, approval_request_id, instance_id, tool_call_id
        )
        logger.info(
            f"Approval request {' / '.join(accepted_ids)} published to topic '{approval_config.topic}' (tool='{fn_name}', instance={instance_id})"
        )

        # History order: waits before the timer, as before. Each
        # wait_for_external_event also schedules an optional timer action, so
        # this order keeps the sequence ids of histories recorded by older code.
        waits = {
            rid: ctx.wait_for_external_event(f"approval_response_{rid}")
            for rid in accepted_ids
        }
        timer_task = (
            ctx.create_timer(timedelta(seconds=timeout_seconds))
            if timeout_seconds is not None
            else None
        )

        return (
            yield from self._await_approval_decision(
                ctx, accepted_ids, waits, timer_task, fn_name, instance_id
            )
        )

    @staticmethod
    def _accepted_approval_ids(
        published_id: Optional[str], new_id: str, instance_id: str, tool_call_id: str
    ) -> List[str]:
        """Return the request ids to listen on, the one to report first.

        Waits on the id that was actually published, read from the recorded
        activity result. A None result means the publish ran on older code:
        either before the upgrade (the approver holds the legacy id) or on a
        not-yet-upgraded replica during a rolling upgrade (it published the new
        id it was given). Listen on both names in that case.

        The legacy name only serves runs that were waiting on an approval when
        they were upgraded; it can be removed once no such runs remain.
        """
        if published_id is not None:
            return [str(published_id)]
        return [new_id, _legacy_approval_request_id(instance_id, tool_call_id)]

    # Task arguments are typed Any: dapr.ext.workflow exposes no public Task type.
    def _await_approval_decision(
        self,
        ctx: wf.DaprWorkflowContext,
        accepted_ids: List[str],
        waits: Dict[str, Any],
        timer_task: Optional[Any],
        fn_name: str,
        instance_id: str,
    ):
        """Wait for a valid approval response or the timer; use ``yield from``.

        Returns ``(approved, reason)``; approved is True only for a matching,
        approving response. A timeout returns ``(False, None)``. Ignored responses re-arm only their own wait, so the other waits
        and the single timer stay in place. After
        ``MAX_IGNORED_APPROVAL_RESPONSES`` ignored responses the request is
        denied with ``(False, None)``.
        """
        ignored = 0
        while True:
            pending = [waits[rid] for rid in accepted_ids]
            if timer_task is None and len(pending) == 1:
                # No timeout: suspend indefinitely until a human sends the approval event. The workflow stays paused in Dapr's durable state.
                yield pending[0]
                winner = pending[0]
            else:
                # Race the approval event(s) against the timer, if any
                race = pending + ([timer_task] if timer_task is not None else [])
                winner = yield wf.when_any(race)
                if winner is timer_task:
                    logger.warning(
                        f"Approval request {accepted_ids[0]} timed out for tool '{fn_name}' (instance={instance_id}) — auto-denying"
                    )
                    return False, None

            wait_id = next(rid for rid in accepted_ids if waits[rid] is winner)
            response = self._parse_approval_response(
                winner, wait_id, fn_name, instance_id
            )
            if response is None:
                ignored += 1
                if ignored >= MAX_IGNORED_APPROVAL_RESPONSES:
                    logger.warning(
                        "Approval request %s ignored %d responses for tool '%s' "
                        "(instance=%s) — denying",
                        accepted_ids[0],
                        ignored,
                        fn_name,
                        instance_id,
                    )
                    return False, None
                # Ignored: listen on that name again; other waits and the timer stay.
                waits[wait_id] = ctx.wait_for_external_event(
                    f"approval_response_{wait_id}"
                )
                continue

            logger.info(
                f"Approval decision for request {wait_id}, tool '{fn_name}': {'approved' if response.approved else 'not approved'} (instance={instance_id})"
            )
            return response.approved, response.reason

    @staticmethod
    def _parse_approval_response(
        event_task: Any, wait_id: str, fn_name: str, instance_id: str
    ) -> Optional[ApprovalResponseEvent]:
        """Return the response for ``wait_id``, or None if it must be ignored.

        Fails closed: a malformed body, or one whose ``approval_request_id`` does
        not match the name it arrived on, is logged at WARNING and never decides
        the request. Only structured metadata is logged for a bad body: the raw
        exception embeds the input, which can carry an ``approver_token``.
        """

        def _ignore_unparseable(reason: Any) -> None:
            logger.warning(
                "Ignoring unparseable approval response for request %s: %s "
                "(tool='%s', instance=%s)",
                wait_id,
                reason,
                fn_name,
                instance_id,
            )

        try:
            response = ApprovalResponseEvent(**event_task.get_result())
        except ValidationError as exc:
            _ignore_unparseable(
                [
                    (e["loc"], e["type"])
                    for e in exc.errors(include_input=False, include_url=False)
                ]
            )
            return None
        except Exception as exc:
            _ignore_unparseable(type(exc).__name__)
            return None
        if response.approval_request_id != wait_id:
            logger.warning(
                "Ignoring approval response for request %r while waiting on %s "
                "(tool='%s', instance=%s)",
                response.approval_request_id[:_LOGGED_APPROVAL_ID_MAX_LEN],
                wait_id,
                fn_name,
                instance_id,
            )
            return None
        return response

    def orchestration_workflow(self, ctx: wf.DaprWorkflowContext, message: dict):
        """Dedicated orchestration workflow using strategy pattern.

        This is an internal workflow called via call_child_workflow from agent_workflow.

        Args:
            ctx: Dapr workflow context
            message: Input dict with task, instance_id, triggering_workflow_instance_id, start_time

        Returns:
            Final message dict to be returned to caller
        """
        # Runs that started before this patch replay on the old body. Keep this
        # check after the old body is deleted: removing it stalls every run that
        # recorded the patch. See docs/development/README.md, "Changing workflow code".
        if not ctx.is_patched(_HISTORY_CONVERSATION_PATCH):
            return (yield from self._orchestration_workflow_legacy(ctx, message))
        task = message.get("task")
        instance_id = message.get("instance_id")
        metadata = message.get(MESSAGE_METADATA, {}) or {}
        stream_ctx = metadata.get(STREAM_CONTEXT)

        logger.info(
            f"Orchestration workflow started for instance {instance_id} with task: {task}"
        )

        agents_result = yield ctx.call_activity(
            self._activity_name(self.get_team_members),
            retry_policy=self._retry_policy,
        )
        transcript = Transcript(execution=ctx.current_utc_datetime.isoformat())

        def llm_input(**extra: Any) -> Dict[str, Any]:
            return {
                "instance_id": instance_id,
                "time": ctx.current_utc_datetime.isoformat(),
                "stream_context": stream_ctx,
                **extra,
            }

        if isinstance(self._orchestration_strategy, AgentOrchestrationStrategy):
            agents_formatted = agents_result["formatted"]
            plan_prompt = TASK_PLANNING_PROMPT.format(
                task=task, agents=agents_formatted, plan_schema=schemas.plan
            )
            init_response = yield from self._call_llm_step(
                ctx,
                transcript,
                llm_input(
                    response_format="IterablePlanStep", **{STREAM_PHASE: "planning"}
                ),
                prompt=plan_prompt,
            )

            content = init_response.get("content", "{}")
            try:
                parsed_content = json.loads(content)
                plan = parsed_content.get("objects", [])
            except json.JSONDecodeError as e:
                logger.error(f"Failed to parse LLM response content: {e}")
                plan = []

            logger.info(f"Received plan from initialization with {len(plan)} steps")

            plan_content = json.dumps({"objects": plan}, indent=2)
            plan_message = {
                "role": "assistant",
                "name": self.name,
                "content": plan_content,
            }

            yield ctx.call_activity(
                self._activity_name(self.save_plan),
                input={
                    "instance_id": instance_id,
                    "plan_message": plan_message,
                    "history_len": transcript.length,
                    "time": ctx.current_utc_datetime.isoformat(),
                },
                retry_policy=self._retry_policy,
            )
            transcript.add(plan_message)

            orch_state = {
                "task": task,
                "agents": agents_formatted,
                "agents_metadata": agents_result["metadata"],
                "plan": plan,
                "task_history": [],
                "verdict": None,
            }
        else:
            agents_metadata = agents_result["metadata"]
            orch_state = yield ctx.call_activity(
                self._activity_name(self.initialize_orchestration),
                input={
                    "task": task,
                    "agents": agents_metadata,
                    "instance_id": instance_id,
                },
                retry_policy=self._retry_policy,
            )

            orch_state["agents_metadata"] = agents_metadata

        for turn in range(1, self.execution.max_iterations + 1):
            logger.debug(
                f"Orchestration turn {turn}/{self.execution.max_iterations} (instance={instance_id})"
            )

            if isinstance(self._orchestration_strategy, AgentOrchestrationStrategy):
                plan = orch_state.get("plan", [])
                agents_formatted = orch_state.get("agents", "")

                if turn > 1:
                    logger.info(f"Plan has {len(plan)} steps (turn {turn})")

                    if len(plan) == 0:
                        raise AgentError(
                            "No plan available; cannot continue orchestration."
                        )

                next_step_prompt = NEXT_STEP_PROMPT.format(
                    task=task,
                    agents=agents_formatted,
                    plan=plan,
                    next_step_schema=schemas.next_step,
                )
                next_step_response = yield from self._call_llm_step(
                    ctx,
                    transcript,
                    llm_input(response_format="NextStep", **{STREAM_PHASE: "routing"}),
                    prompt=next_step_prompt,
                )

                try:
                    parsed_content = json.loads(next_step_response.get("content", "{}"))
                    next_agent = parsed_content.get("next_agent")
                    instruction = parsed_content.get("instruction")
                    step_id = parsed_content.get("step")
                    substep_id = parsed_content.get("substep")
                except json.JSONDecodeError as e:
                    logger.error(f"Failed to parse LLM response content: {e}")
                    raise AgentError(f"Failed to parse next step from LLM: {e}")

                logger.info(
                    f"Next step decided: agent={next_agent}, step={step_id}, "
                    f"substep={substep_id}, instruction={instruction}"
                )

                is_valid = yield ctx.call_activity(
                    self._activity_name(self.validate_step),
                    input={
                        "instance_id": instance_id,
                        "plan": self._convert_plan_objects_to_dicts(plan),
                        "step": step_id,
                        "substep": substep_id,
                    },
                    retry_policy=self._retry_policy,
                )

                if not is_valid:
                    logger.warning(
                        f"Step {step_id}, substep {substep_id} not found in plan; skipping turn"
                    )
                    orch_state["verdict"] = "continue"
                    continue

                action = {
                    "agent": next_agent,
                    "instruction": instruction,
                    "metadata": {"step_id": step_id, "substep_id": substep_id},
                }

                orch_state["current_step_id"] = step_id
                orch_state["current_substep_id"] = substep_id
                orch_state["plan"] = plan

            else:
                action = yield ctx.call_activity(
                    self._activity_name(self.select_next_task),
                    input={"state": orch_state, "turn": turn, "task": task},
                    retry_policy=self._retry_policy,
                )

            next_agent = action["agent"]
            instruction = action["instruction"]

            logger.info(
                f"Turn {turn}: Selected agent '{next_agent}' with instruction: {instruction[:100]}..."
            )

            agents_metadata = orch_state.get("agents_metadata") or {}
            agent_entry = agents_metadata.get(next_agent)

            if agent_entry is None:
                next_lower = next_agent.lower()
                for key, meta in agents_metadata.items():
                    if key.lower() == next_lower:
                        agent_entry = meta
                        break
                    if next_lower in key.lower() or key.lower() in next_lower:
                        agent_entry = meta
                        break

            if agent_entry is None:
                raise AgentError(
                    f"Agent '{next_agent}' not found in registry. "
                    f"Available agents: {list(agents_metadata.keys())}"
                )

            agent_meta = agent_entry.get("agent")
            if agent_meta is None or not isinstance(agent_meta, dict):
                raise AgentError(
                    f"Agent '{next_agent}' has invalid agent metadata. "
                    f"Available agents: {list(agents_metadata.keys())}"
                )
            agent_appid = agent_entry["agent"]["appid"]
            agent_type = agent_entry["agent"].get("type", "agents").lower()

            agent_appid = agent_meta.get("appid")
            if not agent_appid:
                raise AgentError(
                    f"Agent '{next_agent}' missing appid in metadata. "
                    f"Available agents: {list(agents_metadata.keys())}"
                )

            framework = agent_meta.get("framework")

            child_instance_id = str(uuid.uuid4())
            agent_workflow_name = (
                agent_meta.get("metadata", {}).get("workflow_name")
                if isinstance(agent_meta.get("metadata"), dict)
                else None
            )
            _agent_tool = agent_to_tool(
                next_agent,
                description="",
                agent_type=agent_type,
                target_app_id=agent_appid,
                framework=framework,
                workflow_name=agent_workflow_name,
            )
            _agent_tool_kwargs: Dict[str, Any] = {
                "ctx": ctx,
                "task": instruction,
                "_source_agent": self.name,
                "_child_instance_id": child_instance_id,
            }
            if stream_ctx:
                child_stream_ctx = dict(stream_ctx)
                child_stream_ctx["parent_agent"] = self.name
                child_stream_ctx["parent_instance_id"] = ctx.instance_id
                child_stream_ctx["depth"] = int(stream_ctx.get("depth", 0)) + 1
                _agent_tool_kwargs["_stream_context"] = child_stream_ctx

                yield ctx.call_activity(
                    self._activity_name(self.publish_stream_event),
                    input={
                        "stream_context": stream_ctx,
                        "instance_id": instance_id,
                        "event_type": "orchestration_decision",
                        "event_data": {
                            "selected_agent": next_agent,
                            "instruction": instruction,
                            "child_instance_id": child_instance_id,
                        },
                        "phase": "routing",
                    },
                    retry_policy=self._retry_policy,
                )
                yield ctx.call_activity(
                    self._activity_name(self.publish_stream_event),
                    input={
                        "stream_context": stream_ctx,
                        "instance_id": instance_id,
                        "event_type": "turn_paused",
                        "event_data": {
                            "reason": "orchestration_dispatch",
                            "child_agent": next_agent,
                            "child_instance_id": child_instance_id,
                        },
                        "phase": "routing",
                    },
                    retry_policy=self._retry_policy,
                )
            try:
                result = yield _agent_tool(**_agent_tool_kwargs)
            except Exception as dispatch_exc:
                # Enrich registration-not-found errors with the dispatch context
                # so users can tell whether the name, framework, app_id, or
                # missing sub-agent registration is at fault. We match by class
                # name + message substring to avoid a hard dependency on
                # durabletask-client's exception module.
                exc_name = type(dispatch_exc).__name__
                exc_msg = str(dispatch_exc)
                if (
                    "OrchestratorNotRegisteredError" in exc_name
                    or "was not registered" in exc_msg
                ):
                    raise AgentError(
                        f"Failed to dispatch to sub-agent '{next_agent}': "
                        f"{exc_msg}. Dispatch context: framework={framework!r}, "
                        f"target_app_id={agent_appid!r}, "
                        f"published_workflow_name={agent_workflow_name!r}. "
                        f"Verify the target app is running and registered a "
                        f"workflow whose ID matches what the orchestrator "
                        f"dispatches. If framework casing or separators "
                        f"differ across processes, publish "
                        f"'metadata.workflow_name' from the sub-agent side "
                        f"to pin the canonical name."
                    ) from dispatch_exc
                raise
            if stream_ctx:
                yield ctx.call_activity(
                    self._activity_name(self.publish_stream_event),
                    input={
                        "stream_context": stream_ctx,
                        "instance_id": instance_id,
                        "event_type": "turn_resumed",
                        "event_data": {
                            "child_agent": next_agent,
                            "child_instance_id": child_instance_id,
                        },
                        "phase": "routing",
                    },
                    retry_policy=self._retry_policy,
                )
            result_content = result.get("content", "")
            if result_content.startswith("Error:"):
                raise AgentError(f"Agent '{next_agent}' failed: {result_content}")

            logger.info(
                f"Turn {turn}: Agent '{next_agent}' responded: {result_content[:100]}..."
            )

            if isinstance(self._orchestration_strategy, AgentOrchestrationStrategy):
                plan = orch_state.get("plan", [])
                step_id = orch_state.get("current_step_id")
                substep_id = orch_state.get("current_substep_id")

                target = find_step_in_plan(plan, step_id, substep_id)
                if target:
                    target["status"] = "completed"
                plan = update_step_statuses(plan)

                progress_prompt = PROGRESS_CHECK_PROMPT.format(
                    task=task,
                    plan=plan,
                    step=step_id,
                    substep=substep_id,
                    results=result.get("content", ""),
                    progress_check_schema=schemas.progress_check,
                )
                progress_response = yield from self._call_llm_step(
                    ctx,
                    transcript,
                    llm_input(
                        response_format="ProgressCheckOutput",
                        **{STREAM_PHASE: "evaluating"},
                    ),
                    prompt=progress_prompt,
                )

                progress = yield ctx.call_activity(
                    self._activity_name(self.evaluate_progress),
                    input={
                        "content": progress_response.get("content", ""),
                        "instance_id": instance_id,
                        "plan_objects": plan,
                    },
                    retry_policy=self._retry_policy,
                )

                plan = progress["plan"]
                verdict = progress["verdict"]

                plan_content = json.dumps({"objects": plan}, indent=2)
                plan_message = {
                    "role": "assistant",
                    "name": self.name,
                    "content": plan_content,
                }
                yield ctx.call_activity(
                    self._activity_name(self.save_plan),
                    input={
                        "instance_id": instance_id,
                        "plan_message": plan_message,
                        "history_len": transcript.length,
                        "time": ctx.current_utc_datetime.isoformat(),
                    },
                    retry_policy=self._retry_policy,
                )
                transcript.add(plan_message)

                orch_state["plan"] = plan
                orch_state["verdict"] = verdict
                orch_state["last_agent"] = next_agent
                orch_state["last_result"] = result.get("content", "")

            else:
                process_result = yield ctx.call_activity(
                    self._activity_name(self.handle_response),
                    input={
                        "state": orch_state,
                        "response": result,
                        "action": action,
                        "task": task,
                    },
                    retry_policy=self._retry_policy,
                )

                orch_state = process_result["updated_state"]
                verdict = process_result.get("verdict", "continue")

            if isinstance(self._orchestration_strategy, AgentOrchestrationStrategy):
                verdict = orch_state.get("verdict", "continue")
                should_continue = (verdict == "continue") and (
                    turn < self.execution.max_iterations
                )
            else:
                should_continue = yield ctx.call_activity(
                    self._activity_name(self.check_completion),
                    input={"state": orch_state, "turn": turn},
                    retry_policy=self._retry_policy,
                )

            if not should_continue:
                logger.info(f"Orchestration stopping after turn {turn}")
                break

        if isinstance(self._orchestration_strategy, AgentOrchestrationStrategy):
            plan = orch_state.get("plan", [])
            verdict = orch_state.get("verdict", "continue")
            step_id = orch_state.get("current_step_id")
            substep_id = orch_state.get("current_substep_id")
            last_agent = orch_state.get("last_agent", "")
            last_result = orch_state.get("last_result", "")

            if verdict == "continue":
                ctx.set_custom_status("max_iterations_reached")
                verdict = "max_iterations_reached"
                logger.info(
                    "Workflow reached max iterations without final response (instance=%s)",
                    ctx.instance_id,
                )

            summary_prompt = SUMMARY_GENERATION_PROMPT.format(
                task=task,
                verdict=verdict,
                plan=plan,
                step=step_id,
                substep=substep_id,
                agent=last_agent,
                result=last_result,
            )
            summary_response = yield from self._call_llm_step(
                ctx,
                transcript,
                llm_input(**{STREAM_PHASE: "summarizing"}),
                prompt=summary_prompt,
            )

            final_message = {
                "role": "assistant",
                "content": summary_response.get("content", "Orchestration completed."),
                "name": self.name,
            }

        else:
            final_message = yield ctx.call_activity(
                self._activity_name(self.finalize_orchestration),
                input={"state": orch_state, "task": task, "instance_id": instance_id},
                retry_policy=self._retry_policy,
            )

        # Broadcast the final plan state to the team so workers have the completed picture.
        # Done here (after all turns) rather than at plan-creation time so workers receive
        # accurate step statuses, not an all-not_started snapshot.
        if self.broadcast_topic_name:
            if isinstance(self._orchestration_strategy, AgentOrchestrationStrategy):
                plan = orch_state.get("plan", [])
                broadcast_msg = {
                    "role": "assistant",
                    "name": self.name,
                    "content": json.dumps({"objects": plan}, indent=2),
                }
            else:
                broadcast_msg = final_message
            yield ctx.call_activity(
                self._activity_name(self.broadcast_to_team),
                input={"message": broadcast_msg},
                retry_policy=self._retry_policy,
            )

        # Saved under the parent's instance id, like a plain agent's summary.
        if self.memory is not None and self._memory.summarize_on_completion:
            yield ctx.call_activity(
                self._activity_name(self.summarize),
                input={"instance_id": instance_id, **transcript.payload()},
                retry_policy=self._retry_policy,
            )

        logger.info(f"Orchestration workflow completed for instance {instance_id}")

        return final_message

    def _orchestration_workflow_legacy(
        self, ctx: wf.DaprWorkflowContext, message: dict
    ):
        """Dedicated orchestration workflow using strategy pattern.

        This is an internal workflow called via call_child_workflow from agent_workflow.

        Args:
            ctx: Dapr workflow context
            message: Input dict with task, instance_id, triggering_workflow_instance_id, start_time

        Returns:
            Final message dict to be returned to caller
        """
        task = message.get("task")
        instance_id = message.get("instance_id")
        metadata = message.get(MESSAGE_METADATA, {}) or {}
        stream_ctx = metadata.get(STREAM_CONTEXT)

        logger.info(
            f"Orchestration workflow started for instance {instance_id} with task: {task}"
        )

        agents_result = yield ctx.call_activity(
            self._activity_name(self.get_team_members),
            retry_policy=self._retry_policy,
        )

        if isinstance(self._orchestration_strategy, AgentOrchestrationStrategy):
            agents_formatted = agents_result["formatted"]
            plan_prompt = TASK_PLANNING_PROMPT.format(
                task=task, agents=agents_formatted, plan_schema=schemas.plan
            )
            init_response = yield ctx.call_activity(
                self._activity_name(self.call_llm),
                input={
                    "instance_id": instance_id,
                    "task": plan_prompt,
                    "time": ctx.current_utc_datetime.isoformat(),
                    "response_format": "IterablePlanStep",
                    STREAM_PHASE: "planning",
                },
                retry_policy=self._retry_policy,
            )

            content = init_response.get("content", "{}")
            try:
                parsed_content = json.loads(content)
                plan = parsed_content.get("objects", [])
            except json.JSONDecodeError as e:
                logger.error(f"Failed to parse LLM response content: {e}")
                plan = []

            logger.info(f"Received plan from initialization with {len(plan)} steps")

            plan_content = json.dumps({"objects": plan}, indent=2)
            plan_message = {
                "role": "assistant",
                "name": self.name,
                "content": plan_content,
            }

            yield ctx.call_activity(
                self._activity_name(self.save_plan),
                input={
                    "instance_id": instance_id,
                    "plan_message": plan_message,
                    "time": ctx.current_utc_datetime.isoformat(),
                },
                retry_policy=self._retry_policy,
            )

            orch_state = {
                "task": task,
                "agents": agents_formatted,
                "agents_metadata": agents_result["metadata"],
                "plan": plan,
                "task_history": [],
                "verdict": None,
            }
        else:
            agents_metadata = agents_result["metadata"]
            orch_state = yield ctx.call_activity(
                self._activity_name(self.initialize_orchestration),
                input={
                    "task": task,
                    "agents": agents_metadata,
                    "instance_id": instance_id,
                },
                retry_policy=self._retry_policy,
            )

            orch_state["agents_metadata"] = agents_metadata

        for turn in range(1, self.execution.max_iterations + 1):
            logger.debug(
                f"Orchestration turn {turn}/{self.execution.max_iterations} (instance={instance_id})"
            )

            if isinstance(self._orchestration_strategy, AgentOrchestrationStrategy):
                plan = orch_state.get("plan", [])
                agents_formatted = orch_state.get("agents", "")

                if turn > 1:
                    logger.info(f"Plan has {len(plan)} steps (turn {turn})")

                    if len(plan) == 0:
                        raise AgentError(
                            "No plan available; cannot continue orchestration."
                        )

                next_step_prompt = NEXT_STEP_PROMPT.format(
                    task=task,
                    agents=agents_formatted,
                    plan=plan,
                    next_step_schema=schemas.next_step,
                )
                next_step_response = yield ctx.call_activity(
                    self._activity_name(self.call_llm),
                    input={
                        "instance_id": instance_id,
                        "task": next_step_prompt,
                        "time": ctx.current_utc_datetime.isoformat(),
                        "response_format": "NextStep",
                        STREAM_PHASE: "routing",
                    },
                    retry_policy=self._retry_policy,
                )

                try:
                    parsed_content = json.loads(next_step_response.get("content", "{}"))
                    next_agent = parsed_content.get("next_agent")
                    instruction = parsed_content.get("instruction")
                    step_id = parsed_content.get("step")
                    substep_id = parsed_content.get("substep")
                except json.JSONDecodeError as e:
                    logger.error(f"Failed to parse LLM response content: {e}")
                    raise AgentError(f"Failed to parse next step from LLM: {e}")

                logger.info(
                    f"Next step decided: agent={next_agent}, step={step_id}, "
                    f"substep={substep_id}, instruction={instruction}"
                )

                is_valid = yield ctx.call_activity(
                    self._activity_name(self.validate_step),
                    input={
                        "instance_id": instance_id,
                        "plan": self._convert_plan_objects_to_dicts(plan),
                        "step": step_id,
                        "substep": substep_id,
                    },
                    retry_policy=self._retry_policy,
                )

                if not is_valid:
                    logger.warning(
                        f"Step {step_id}, substep {substep_id} not found in plan; skipping turn"
                    )
                    orch_state["verdict"] = "continue"
                    continue

                action = {
                    "agent": next_agent,
                    "instruction": instruction,
                    "metadata": {"step_id": step_id, "substep_id": substep_id},
                }

                orch_state["current_step_id"] = step_id
                orch_state["current_substep_id"] = substep_id
                orch_state["plan"] = plan

            else:
                action = yield ctx.call_activity(
                    self._activity_name(self.select_next_task),
                    input={"state": orch_state, "turn": turn, "task": task},
                    retry_policy=self._retry_policy,
                )

            next_agent = action["agent"]
            instruction = action["instruction"]

            logger.info(
                f"Turn {turn}: Selected agent '{next_agent}' with instruction: {instruction[:100]}..."
            )

            agents_metadata = orch_state.get("agents_metadata") or {}
            agent_entry = agents_metadata.get(next_agent)

            if agent_entry is None:
                next_lower = next_agent.lower()
                for key, meta in agents_metadata.items():
                    if key.lower() == next_lower:
                        agent_entry = meta
                        break
                    if next_lower in key.lower() or key.lower() in next_lower:
                        agent_entry = meta
                        break

            if agent_entry is None:
                raise AgentError(
                    f"Agent '{next_agent}' not found in registry. "
                    f"Available agents: {list(agents_metadata.keys())}"
                )

            agent_meta = agent_entry.get("agent")
            if agent_meta is None or not isinstance(agent_meta, dict):
                raise AgentError(
                    f"Agent '{next_agent}' has invalid agent metadata. "
                    f"Available agents: {list(agents_metadata.keys())}"
                )
            agent_appid = agent_entry["agent"]["appid"]
            agent_type = agent_entry["agent"].get("type", "agents").lower()

            agent_appid = agent_meta.get("appid")
            if not agent_appid:
                raise AgentError(
                    f"Agent '{next_agent}' missing appid in metadata. "
                    f"Available agents: {list(agents_metadata.keys())}"
                )

            framework = agent_meta.get("framework")

            child_instance_id = str(uuid.uuid4())
            dispatch_time = ctx.current_utc_datetime.isoformat()
            agent_workflow_name = (
                agent_meta.get("metadata", {}).get("workflow_name")
                if isinstance(agent_meta.get("metadata"), dict)
                else None
            )
            _agent_tool = agent_to_tool(
                next_agent,
                description="",
                agent_type=agent_type,
                target_app_id=agent_appid,
                framework=framework,
                workflow_name=agent_workflow_name,
            )
            _agent_tool_kwargs: Dict[str, Any] = {
                "ctx": ctx,
                "task": instruction,
                "_source_agent": self.name,
                "_child_instance_id": child_instance_id,
            }
            if stream_ctx:
                child_stream_ctx = dict(stream_ctx)
                child_stream_ctx["parent_agent"] = self.name
                child_stream_ctx["parent_instance_id"] = ctx.instance_id
                child_stream_ctx["depth"] = int(stream_ctx.get("depth", 0)) + 1
                _agent_tool_kwargs["_stream_context"] = child_stream_ctx

                yield ctx.call_activity(
                    self._activity_name(self.publish_stream_event),
                    input={
                        "instance_id": instance_id,
                        "event_type": "orchestration_decision",
                        "event_data": {
                            "selected_agent": next_agent,
                            "instruction": instruction,
                            "child_instance_id": child_instance_id,
                        },
                        "phase": "routing",
                    },
                    retry_policy=self._retry_policy,
                )
                yield ctx.call_activity(
                    self._activity_name(self.publish_stream_event),
                    input={
                        "instance_id": instance_id,
                        "event_type": "turn_paused",
                        "event_data": {
                            "reason": "orchestration_dispatch",
                            "child_agent": next_agent,
                            "child_instance_id": child_instance_id,
                        },
                        "phase": "routing",
                    },
                    retry_policy=self._retry_policy,
                )
            try:
                result = yield _agent_tool(**_agent_tool_kwargs)
            except Exception as dispatch_exc:
                # Enrich registration-not-found errors with the dispatch context
                # so users can tell whether the name, framework, app_id, or
                # missing sub-agent registration is at fault. We match by class
                # name + message substring to avoid a hard dependency on
                # durabletask-client's exception module.
                exc_name = type(dispatch_exc).__name__
                exc_msg = str(dispatch_exc)
                if (
                    "OrchestratorNotRegisteredError" in exc_name
                    or "was not registered" in exc_msg
                ):
                    raise AgentError(
                        f"Failed to dispatch to sub-agent '{next_agent}': "
                        f"{exc_msg}. Dispatch context: framework={framework!r}, "
                        f"target_app_id={agent_appid!r}, "
                        f"published_workflow_name={agent_workflow_name!r}. "
                        f"Verify the target app is running and registered a "
                        f"workflow whose ID matches what the orchestrator "
                        f"dispatches. If framework casing or separators "
                        f"differ across processes, publish "
                        f"'metadata.workflow_name' from the sub-agent side "
                        f"to pin the canonical name."
                    ) from dispatch_exc
                raise
            if stream_ctx:
                yield ctx.call_activity(
                    self._activity_name(self.publish_stream_event),
                    input={
                        "instance_id": instance_id,
                        "event_type": "turn_resumed",
                        "event_data": {
                            "child_agent": next_agent,
                            "child_instance_id": child_instance_id,
                        },
                        "phase": "routing",
                    },
                    retry_policy=self._retry_policy,
                )
            # Use the child workflow instance ID as the tool_call_id — there is
            # no LLM-assigned ID here since the orchestrator dispatches agents
            # directly (not via LLM tool calls).  save_tool_results will derive
            # agent_workflow_instance_id from tool_call_id because is_agent_call=True
            # and no separate child_instance_id is provided.
            yield ctx.call_activity(
                self._activity_name(self.save_tool_results),
                input={
                    "instance_id": instance_id,
                    "tool_results": [
                        {
                            "content": result.get("content", "")
                            if isinstance(result, dict)
                            else str(result),
                            "role": "tool",
                            "name": next_agent,
                            "tool_call_id": child_instance_id,
                        }
                    ],
                    "tool_calls_by_id": {
                        child_instance_id: {
                            "tool_call": {
                                "id": child_instance_id,
                                "type": "function",
                                "function": {
                                    "name": next_agent,
                                    "arguments": json.dumps({"task": instruction}),
                                },
                            },
                            "is_agent_call": True,
                            "dispatch_time": dispatch_time,
                        }
                    },
                    # Do NOT append to entry.messages — the orchestrator dispatches
                    # agents directly (no assistant+tool_calls message exists to
                    # pair with), so adding role:tool messages would violate the
                    # OpenAI constraint and cause a 400 on the next call_llm.
                    "skip_messages": True,
                },
                retry_policy=self._retry_policy,
            )

            result_content = result.get("content", "")
            if result_content.startswith("Error:"):
                raise AgentError(f"Agent '{next_agent}' failed: {result_content}")

            logger.info(
                f"Turn {turn}: Agent '{next_agent}' responded: {result_content[:100]}..."
            )

            if isinstance(self._orchestration_strategy, AgentOrchestrationStrategy):
                plan = orch_state.get("plan", [])
                step_id = orch_state.get("current_step_id")
                substep_id = orch_state.get("current_substep_id")

                target = find_step_in_plan(plan, step_id, substep_id)
                if target:
                    target["status"] = "completed"
                plan = update_step_statuses(plan)

                progress_prompt = PROGRESS_CHECK_PROMPT.format(
                    task=task,
                    plan=plan,
                    step=step_id,
                    substep=substep_id,
                    results=result.get("content", ""),
                    progress_check_schema=schemas.progress_check,
                )
                progress_response = yield ctx.call_activity(
                    self._activity_name(self.call_llm),
                    input={
                        "instance_id": instance_id,
                        "task": progress_prompt,
                        "time": ctx.current_utc_datetime.isoformat(),
                        "response_format": "ProgressCheckOutput",
                        STREAM_PHASE: "evaluating",
                    },
                    retry_policy=self._retry_policy,
                )

                progress = yield ctx.call_activity(
                    self._activity_name(self.evaluate_progress),
                    input={
                        "content": progress_response.get("content", ""),
                        "instance_id": instance_id,
                        "plan_objects": plan,
                    },
                    retry_policy=self._retry_policy,
                )

                plan = progress["plan"]
                verdict = progress["verdict"]

                plan_content = json.dumps({"objects": plan}, indent=2)
                plan_message = {
                    "role": "assistant",
                    "name": self.name,
                    "content": plan_content,
                }
                yield ctx.call_activity(
                    self._activity_name(self.save_plan),
                    input={
                        "instance_id": instance_id,
                        "plan_message": plan_message,
                        "time": ctx.current_utc_datetime.isoformat(),
                    },
                    retry_policy=self._retry_policy,
                )

                orch_state["plan"] = plan
                orch_state["verdict"] = verdict
                orch_state["last_agent"] = next_agent
                orch_state["last_result"] = result.get("content", "")

            else:
                process_result = yield ctx.call_activity(
                    self._activity_name(self.handle_response),
                    input={
                        "state": orch_state,
                        "response": result,
                        "action": action,
                        "task": task,
                    },
                    retry_policy=self._retry_policy,
                )

                orch_state = process_result["updated_state"]
                verdict = process_result.get("verdict", "continue")

            if isinstance(self._orchestration_strategy, AgentOrchestrationStrategy):
                verdict = orch_state.get("verdict", "continue")
                should_continue = (verdict == "continue") and (
                    turn < self.execution.max_iterations
                )
            else:
                should_continue = yield ctx.call_activity(
                    self._activity_name(self.check_completion),
                    input={"state": orch_state, "turn": turn},
                    retry_policy=self._retry_policy,
                )

            if not should_continue:
                logger.info(f"Orchestration stopping after turn {turn}")
                break

        if isinstance(self._orchestration_strategy, AgentOrchestrationStrategy):
            plan = orch_state.get("plan", [])
            verdict = orch_state.get("verdict", "continue")
            step_id = orch_state.get("current_step_id")
            substep_id = orch_state.get("current_substep_id")
            last_agent = orch_state.get("last_agent", "")
            last_result = orch_state.get("last_result", "")

            if verdict == "continue":
                ctx.set_custom_status("max_iterations_reached")
                verdict = "max_iterations_reached"
                logger.info(
                    "Workflow reached max iterations without final response (instance=%s)",
                    ctx.instance_id,
                )

            summary_prompt = SUMMARY_GENERATION_PROMPT.format(
                task=task,
                verdict=verdict,
                plan=plan,
                step=step_id,
                substep=substep_id,
                agent=last_agent,
                result=last_result,
            )
            summary_response = yield ctx.call_activity(
                self._activity_name(self.call_llm),
                input={
                    "instance_id": instance_id,
                    "task": summary_prompt,
                    "time": ctx.current_utc_datetime.isoformat(),
                    STREAM_PHASE: "summarizing",
                },
                retry_policy=self._retry_policy,
            )

            final_message = {
                "role": "assistant",
                "content": summary_response.get("content", "Orchestration completed."),
                "name": self.name,
            }

        else:
            final_message = yield ctx.call_activity(
                self._activity_name(self.finalize_orchestration),
                input={"state": orch_state, "task": task, "instance_id": instance_id},
                retry_policy=self._retry_policy,
            )

        # Broadcast the final plan state to the team so workers have the completed picture.
        # Done here (after all turns) rather than at plan-creation time so workers receive
        # accurate step statuses, not an all-not_started snapshot.
        if self.broadcast_topic_name:
            if isinstance(self._orchestration_strategy, AgentOrchestrationStrategy):
                plan = orch_state.get("plan", [])
                broadcast_msg = {
                    "role": "assistant",
                    "name": self.name,
                    "content": json.dumps({"objects": plan}, indent=2),
                }
            else:
                broadcast_msg = final_message
            yield ctx.call_activity(
                self._activity_name(self.broadcast_to_team),
                input={"message": broadcast_msg},
                retry_policy=self._retry_policy,
            )

        logger.info(f"Orchestration workflow completed for instance {instance_id}")

        return final_message

    # ------------------------------------------------------------------
    # Strategy Delegation Activities
    # ------------------------------------------------------------------

    def initialize_orchestration(self, ctx: Any, payload: dict) -> dict:
        """Initialize orchestration state via strategy.

        Args:
            ctx: Activity context
            payload: Dict with task, agents, instance_id

        Returns:
            Initial orchestration state from strategy
        """
        if not self._orchestration_strategy:
            raise AgentError("No orchestration strategy configured")

        return self._orchestration_strategy.initialize(
            ctx, payload["task"], payload["agents"]
        )

    def select_next_task(self, ctx: Any, payload: dict) -> dict:
        """Select next agent and instruction via strategy.

        Args:
            ctx: Activity context
            payload: Dict with state, turn, task

        Returns:
            Action dict with agent, instruction, and metadata
        """
        if not self._orchestration_strategy:
            raise AgentError("No orchestration strategy configured")

        return self._orchestration_strategy.select_next_agent(
            ctx, payload["state"], payload["turn"]
        )

    def handle_response(self, ctx: Any, payload: dict) -> dict:
        """Process agent response via strategy.

        Args:
            ctx: Activity context
            payload: Dict with state, response, action, task

        Returns:
            Dict with updated_state and verdict
        """
        if not self._orchestration_strategy:
            raise AgentError("No orchestration strategy configured")

        return self._orchestration_strategy.process_response(
            ctx, payload["state"], payload["response"]
        )

    def check_completion(self, ctx: Any, payload: dict) -> bool:
        """Check if orchestration should continue via strategy.

        Args:
            ctx: Activity context
            payload: Dict with state, turn

        Returns:
            True if should continue, False otherwise
        """
        if not self._orchestration_strategy:
            raise AgentError("No orchestration strategy configured")

        return self._orchestration_strategy.should_continue(
            payload["state"], payload["turn"], self.execution.max_iterations
        )

    def finalize_orchestration(self, ctx: Any, payload: dict) -> dict:
        """Finalize orchestration and generate summary via strategy.

        Args:
            ctx: Activity context
            payload: Dict with state, task, instance_id

        Returns:
            Final message dict for caller
        """
        if not self._orchestration_strategy:
            raise AgentError("No orchestration strategy configured")

        return self._orchestration_strategy.finalize(ctx, payload["state"])

    @message_router(message_model=BroadcastMessage, broadcast=True)
    def on_broadcast(self, ctx: wf.DaprWorkflowContext, message: dict):
        """
        Handle incoming broadcast messages from team agents.

        Stores received context in agent memory so future LLM calls are
        informed by peer activity. Self-originated broadcasts are silently
        ignored to prevent feedback loops.

        Args:
            ctx: Dapr workflow context.
            message: Broadcast payload containing content and metadata.
        """
        metadata = message.get(MESSAGE_METADATA, {}) or {}
        source = metadata.get("source") or "unknown"
        if source == self.name:
            logger.debug("Agent %s ignoring self-originated broadcast.", self.name)
            return

        logger.info(f"Agent {self.name} received broadcast from {source}")
        yield ctx.call_activity(
            self._activity_name(self.record_broadcast),
            input=message,
            retry_policy=self._retry_policy,
        )

    @staticmethod
    def _convert_plan_objects_to_dicts(plan_objects: List[Any]) -> List[Dict[str, Any]]:
        """
        Converts plan objects (Pydantic models or dictionaries) into dictionaries.

        Args:
            plan_objects (List[Any]): A list of plan objects to convert.

        Returns:
            List[Dict[str, Any]]: The converted plan objects as dictionaries.
        """
        if not plan_objects:
            return []
        return [
            obj.model_dump() if hasattr(obj, "model_dump") else dict(obj)
            for obj in plan_objects
        ]

    def get_plan_from_messages(
        self, messages: List[AgentWorkflowMessage]
    ) -> Optional[List[Dict[str, Any]]]:
        # Find all assistant messages with JSON content starting with {
        plan_messages = [
            m
            for m in messages
            if m.role == "assistant" and m.content.strip().startswith("{")
        ]

        # Get the LAST (most recent) plan message
        if not plan_messages:
            return None

        plan_msg = plan_messages[-1]  # Get the last one

        try:
            data = json.loads(plan_msg.content)
            return self._convert_plan_objects_to_dicts(
                [PlanStep(**obj) for obj in data.get("objects", [])]
            )
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            logger.debug("Failed to parse plan from message: %s", e)
            return None

    async def update_plan_internal(
        self,
        *,
        instance_id: str,
        plan: List[Dict[str, Any]],
        status_updates: Optional[List[Dict[str, Any]]] = None,
        plan_updates: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Apply status/structure updates to the plan and persist them.

        Args:
            instance_id: Workflow instance id.
            plan: Current plan snapshot.
            status_updates: Optional status updates, each with `step`, optional `substep`,
                and `status` fields.
            plan_updates: Optional structural updates (see `restructure_plan` utility).

        Returns:
            The updated plan after applying changes.

        Raises:
            ValueError: If a referenced step/substep is not found in the plan.
        """

        logger.debug("Updating plan for instance %s", instance_id)

        # Validate and apply status updates.
        if status_updates:
            logger.info("Applying %d status update(s) to plan", len(status_updates))
            for u in status_updates:
                step_id = u["step"]
                sub_id = u.get("substep")
                new_status = u["status"]

                logger.debug(
                    f"Updating step {step_id}/{sub_id} to status '{new_status}'"
                )
                target = find_step_in_plan(plan, step_id, sub_id)
                if not target:
                    logger.warning(
                        "Step %s/%s not present in plan — skipping status update.",
                        step_id,
                        sub_id,
                    )
                    continue

                # Apply status update
                target["status"] = new_status
                logger.debug(
                    "Successfully updated status of step %s/%s to '%s'",
                    step_id,
                    sub_id,
                    new_status,
                )

        # Apply structural updates while preserving substeps unless explicitly overridden.
        if plan_updates:
            logger.debug("Applying %d plan restructuring update(s)", len(plan_updates))
            plan = restructure_plan(plan, plan_updates)

        # Apply global consistency checks for statuses
        plan = update_step_statuses(plan)

        logger.debug("Plan successfully updated for instance %s", instance_id)
        return plan

    async def finish_workflow_internal(
        self,
        *,
        instance_id: str,
        plan: List[Dict[str, Any]],
        step: int,
        substep: Optional[float],
        verdict: DaprWorkflowStatus,
        summary: str,
        wf_time: Optional[str],
    ) -> None:
        """
        Finalize workflow by updating statuses (if completed) and storing the summary.

        Args:
            instance_id: Workflow instance id.
            plan: Current plan snapshot.
            step: Completed step id.
            substep: Completed substep id (if any).
            verdict: Outcome category as DaprWorkflowStatus enum
                (e.g., DaprWorkflowStatus.COMPLETED, DaprWorkflowStatus.FAILED).
            summary: Final summary content to persist.
            wf_time: Workflow timestamp (ISO 8601 string) to set as end time if provided.

        Returns:
            None

        Raises:
            ValueError: If a completed step/substep reference is invalid.
        """

        logger.debug(
            "Finalizing workflow for instance %s with verdict '%s'",
            instance_id,
            verdict,
        )

        status_updates: List[Dict[str, Any]] = []

        if verdict == DaprWorkflowStatus.COMPLETED:
            # Find and validate the step or substep
            step_entry = find_step_in_plan(plan, step, substep)
            if not step_entry:
                msg = f"Step {step}/{substep} not found in plan; cannot mark as completed."
                logger.error(msg)
                raise ValueError(msg)

            # Mark the step or substep as completed
            step_entry["status"] = "completed"
            status_updates.append(
                {"step": step, "substep": substep, "status": "completed"}
            )
            logger.debug(f"Marked step {step}/{substep} as completed")

            # If it's a substep, check if all sibling substeps are completed
            if substep is not None:
                parent_step = find_step_in_plan(
                    plan, step
                )  # Get parent without substep
                if parent_step:
                    # Ensure "substeps" is a valid list before iteration
                    substeps = parent_step.get("substeps", [])
                    if not isinstance(substeps, list):
                        substeps = []

                    all_substeps_completed = all(
                        ss.get("status") == "completed" for ss in substeps
                    )
                    if all_substeps_completed:
                        parent_step["status"] = "completed"
                        status_updates.append({"step": step, "status": "completed"})
                        logger.debug(
                            "All substeps of step %s completed; marked parent as completed",
                            step,
                        )

        # Apply updates in one call if any status changes were made
        if status_updates:
            await self.update_plan_internal(
                instance_id=instance_id,
                plan=plan,
                status_updates=status_updates,
            )

        logger.info(
            "Workflow %s finalized with verdict '%s'",
            instance_id,
            verdict,
        )

    # ------------------------------------------------------------------
    # Activities
    # ------------------------------------------------------------------
    def record_initial_entry(
        self, ctx: wf.WorkflowActivityContext, payload: Dict[str, Any]
    ) -> None:
        """
        Record the initial entry for a workflow instance.
        Input/output/status/timestamps come from Dapr get_workflow.
        We only source, triggering_workflow_instance_id, trace_context,
        and stream_context.
        """
        instance_id = ctx.workflow_id
        trace_context = payload.get("trace_context")
        source = payload.get("source", "direct")
        triggering_instance = payload.get("triggering_workflow_instance_id")
        stream_context = payload.get("stream_context")

        try:
            entry = self._infra.get_state(instance_id)
        except Exception:
            logger.exception(
                "Failed to get workflow state for instance_id: %s", instance_id
            )
            raise
        if entry is None:
            return

        entry.source = source
        entry.triggering_workflow_instance_id = triggering_instance
        entry.trace_context = trace_context
        entry.stream_context = stream_context
        self.save_state(instance_id, entry=entry)

    def record_broadcast(self, _ctx: wf.WorkflowActivityContext, message: dict) -> None:
        """
        Persist a received team broadcast in agent memory.

        Stored as a user message so it is available as context for future
        LLM calls. Called by on_broadcast when a non-self-originated broadcast
        arrives on the shared team topic.

        Args:
            message: Broadcast payload containing content and metadata.
        """
        # Use a fixed session key so all broadcasts accumulate in one memory slot.
        # Key in store: {agent_name}:_memory_broadcast
        session_id = "broadcast"
        metadata = message.get(MESSAGE_METADATA, {}) or {}
        source = metadata.get("source") or "unknown"
        content = message.get("content", "")
        if self.memory is not None:
            self.memory.add_message(
                UserMessage(content=f"[Broadcast from {source}]: {content}"),
                session_id,
            )
        logger.info(
            "Agent %s recorded broadcast from %s in memory (session=%s)",
            self.name,
            source,
            session_id,
        )

    def call_llm(
        self,
        ctx: wf.WorkflowActivityContext,
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Ask the LLM to generate the next assistant message.

        Args:
            payload: ``instance_id`` and the conversation keys ``new_messages``
                (messages added since the previous call), ``history_len`` and
                ``last_id`` (see ``dapr_agents.agents.conversation``); optional
                ``source``, ``turn``, ``stream_context``, ``response_format``
                and ``_stream_phase``.

        Returns:
            Assistant message as a dict, with a fresh ``id``.

        Raises:
            AgentError: If the LLM call fails or yields no message, or the
                conversation cannot be rebuilt from the workflow history.
        """
        if "history_len" not in payload:  # scheduled by a run on the old path
            return self._call_llm_legacy(ctx, payload)
        instance_id = payload.get("instance_id")
        source = payload.get("source")
        response_format_name = payload.get("response_format")
        new_messages: List[Dict[str, Any]] = list(payload.get("new_messages") or [])

        response_model = None
        if response_format_name:
            model_map = {
                "IterablePlanStep": IterablePlanStep,
                "NextStep": NextStep,
                "ProgressCheckOutput": ProgressCheckOutput,
            }
            response_model = model_map.get(response_format_name)
            if response_model is None:
                logger.warning(
                    "Unknown response_format '%s', ignoring", response_format_name
                )

        history_id = self._history_instance_id(ctx, payload)
        execution = payload.get("execution")
        recorded = self._recorded_result(
            history_id,
            payload.get("history_len", 0),
            payload.get("last_id"),
            new_messages,
            execution,
        )
        if recorded is not None:
            logger.info(
                "call_llm redelivered for %s; returning the recorded message",
                history_id,
            )
            return recorded
        conversation = (
            self._conversation(
                history_id,
                payload.get("history_len", 0),
                payload.get("last_id"),
                execution,
            )
            + new_messages
        )
        # A trailing user message is the template's user input; everything
        # before it is chat history.
        user_input: Optional[Dict[str, Any]] = None
        chat_history = conversation
        if new_messages and new_messages[-1].get("role") == "user":
            user_input = dict(new_messages[-1])
            chat_history = conversation[:-1]
        messages = self.prompting_helper.build_initial_messages(
            user_input=user_input,
            # Models, not dicts: the template keeps a model's ``name`` but
            # rebuilds a dict from its role and content alone.
            chat_history=[
                MessageContent(**m) for m in self._recent_broadcasts() + chat_history
            ],
        )

        # Skip printing for orchestrators' internal LLM calls
        if not self.orchestrator:
            for message in new_messages:
                if message.get("role") == "user":
                    self.text_formatter.print_message(
                        self._label_message_with_source(dict(message), source)
                    )

        # Build generate kwargs. When the caller requested structured output
        # AND the conversation isn't mid-tool-loop (no tool_calls on the last
        # assistant message), omit tools/tool_choice so the model can't
        # legitimately respond with a tool call instead of JSON.
        last_assistant = next(
            (
                m
                for m in reversed(messages)
                if isinstance(m, dict) and m.get("role") == "assistant"
            ),
            None,
        )
        last_had_tool_calls = bool(last_assistant and last_assistant.get("tool_calls"))

        tools = self.get_llm_tools()
        generate_kwargs: Dict[str, Any] = {"messages": messages}
        fresh_structured_turn: bool = (
            response_model is not None and not last_had_tool_calls
        )

        if response_model is not None:
            generate_kwargs["response_format"] = response_model

        if tools and not fresh_structured_turn:
            generate_kwargs["tools"] = tools
            if self.execution.tool_choice is not None:
                generate_kwargs["tool_choice"] = self.execution.tool_choice

        # Resolve streaming context: if the session opted in, we emit chunks
        # via a StreamListener in addition to returning the final message.
        # stream_ctx is the frozen per-session decision ("this session streams"),
        # set once in _resolve_stream_context and passed in by the workflow, never
        # re-derived from the live self.execution.streaming flag: re-reading the
        # live flag mid-session let content deltas stop while control + terminal
        # chunks kept flowing (a partial, confusing stream).
        stream_ctx = payload.get("stream_context")
        streaming_requested = bool(stream_ctx and response_model is None)
        if streaming_requested:
            generate_kwargs["stream"] = True

        # before_llm_call hook dispatch. Hooks fire inside this activity (rather
        # than in the workflow body) so they can perform non-deterministic work
        # like web search; the activity boundary records the final assistant
        # message so replays use the recorded output rather than re-running the
        # hook. First non-Proceed decision wins, mirroring before_tool_call.
        before_llm_decision: Optional[HookDecision] = None
        if self._hooks and self._hooks.before_llm_call:
            hook_payload: Dict[str, Any] = dict(generate_kwargs)
            if "messages" in hook_payload:
                hook_payload["messages"] = list(hook_payload["messages"])
            before_ctx = LLMHookContext(payload=hook_payload)
            for hook in self._hooks.before_llm_call:
                result = hook(before_ctx)
                if result is not None and not isinstance(result, Proceed):
                    before_llm_decision = result
                    break

        if isinstance(before_llm_decision, RequireApproval):
            raise NotImplementedError(
                "RequireApproval is not supported on before_llm_call. LLM hooks "
                "run inside the call_llm activity so they can perform non-"
                "deterministic work (e.g. web search). Workflow yields for "
                "external approval require the deterministic workflow body, "
                "where such hooks would not be replay-safe. Use RequireApproval "
                "on before_tool_call for HITL on tool dispatch instead."
            )

        synthesized_message: Optional[Dict[str, Any]] = None
        if isinstance(before_llm_decision, Skip):
            skip_content = (
                str(before_llm_decision.result)
                if before_llm_decision.result is not None
                else ""
            )
            synthesized_message = {"role": "assistant", "content": skip_content}
        elif isinstance(before_llm_decision, Deny):
            deny_reason = before_llm_decision.reason or "policy denial"
            synthesized_message = {
                "role": "assistant",
                "content": f"LLM call blocked: {deny_reason}",
            }
        elif (
            isinstance(before_llm_decision, Mutate)
            and before_llm_decision.payload is not None
        ):
            # Shallow-merge so a hook can override just the keys it cares about
            # (e.g. only `messages` for RAG) without dropping `tools`,
            # `response_format`, or `tool_choice` from generate_kwargs.
            generate_kwargs = {**generate_kwargs, **before_llm_decision.payload}

        response: Any = None
        if synthesized_message is not None:
            assistant_message = synthesized_message
        else:
            try:
                response = self.llm.generate(**generate_kwargs)
            except Exception as exc:  # noqa: BLE001
                # When structured output was requested (orchestration plan,
                # routing, progress check, etc.) a flaky LLM response surfaces a
                # StructureError deep inside the nested activity / sub-orchestration
                # chain. Attach enough context so the workflow log shows the
                # failing schema/provider/model instead of a bare
                # "Extraction failed: No content found for JSON mode".
                if response_model is not None:
                    provider = getattr(self.llm, "provider", "unknown")
                    model_name = getattr(self.llm, "model", "unknown")
                    raise AgentError(
                        f"LLM structured-output call failed (schema="
                        f"{response_format_name!r}, provider={provider!r}, "
                        f"model={model_name!r}, agent={self.name!r}): {exc}"
                    ) from exc
                raise AgentError(str(exc)) from exc

            # Handle structured output (Pydantic model) vs streaming vs regular.
            if response_model is not None:
                # Structured output: response is the Pydantic model itself
                if hasattr(response, "model_dump"):
                    # Response is the structured Pydantic object
                    content = json.dumps(response.model_dump())
                else:
                    # Fallback: try to serialize as-is
                    content = json.dumps(response)

                assistant_message = {
                    "role": "assistant",
                    "content": content,
                }
                # Structured-output path still honours streaming: emit a uniform
                # START+TURN_COMPLETE so consumers see the final payload.
                if stream_ctx:
                    self._emit_non_streaming_stream(
                        stream_ctx=stream_ctx,
                        instance_id=instance_id,
                        turn=int(payload.get("turn", 0)),
                        phase=payload.get(STREAM_PHASE),
                        assistant_message=assistant_message,
                        metadata={"structured_output": True},
                    )
            elif streaming_requested and self._is_chunk_iterator(response):
                assistant_message = self._consume_llm_stream(
                    response=response,
                    stream_ctx=stream_ctx,
                    instance_id=instance_id,
                    turn=int(payload.get("turn", 0)),
                    phase=payload.get(STREAM_PHASE),
                )
            else:
                # Regular chat response: either streaming wasn't requested or the
                # provider fell back (e.g., Dapr Conversation API pre-streaming).
                stream_metadata: Optional[Dict[str, Any]] = None
                if isinstance(response, LLMChatResponse):
                    assistant_message = response.get_message()
                    # Forward provider metadata (usage, model, fallback tag, …)
                    # so TURN_COMPLETE carries it, mirroring the real streaming
                    # path, which forwards the accumulator metadata.
                    if response.metadata:
                        stream_metadata = dict(response.metadata)
                    finish_reason = (
                        response.results[0].finish_reason if response.results else None
                    )
                    if finish_reason:
                        stream_metadata = stream_metadata or {}
                        stream_metadata.setdefault("finish_reason", finish_reason)
                    fallback = bool(
                        (response.metadata or {}).get(
                            "dapr_conversation_streaming_unsupported"
                        )
                    )
                else:
                    assistant_message = response.get_message()
                    fallback = False
                if assistant_message is None:
                    raise AgentError("LLM returned no assistant message.")
                assistant_message = assistant_message.model_dump()
                if streaming_requested or fallback:
                    # Preserve the uniform stream shape when a streaming request
                    # ended up non-streaming (Dapr fallback, future providers).
                    if stream_ctx:
                        self._emit_non_streaming_stream(
                            stream_ctx=stream_ctx,
                            instance_id=instance_id,
                            turn=int(payload.get("turn", 0)),
                            phase=payload.get(STREAM_PHASE),
                            assistant_message=assistant_message,
                            metadata=stream_metadata,
                        )

        # after_llm_call hook dispatch. Receives a copy of the built
        # assistant_message and may return Mutate(payload=<replacement dict>) to
        # replace it before persistence. Skip / Deny / RequireApproval are no-ops
        # on the after-path since the LLM has already produced output. Hooks
        # receive a shallow copy so in-place mutation cannot bypass the Mutate
        # contract.
        if self._hooks and self._hooks.after_llm_call:
            after_payload: Dict[str, Any] = dict(generate_kwargs)
            if "messages" in after_payload:
                after_payload["messages"] = list(after_payload["messages"])
            # Surface provider response metadata (token usage, finish_reason, …)
            # so hooks can do per-call usage accounting without having to
            # wrap/monkeypatch the LLM client themselves.
            if isinstance(response, LLMChatResponse) and response.metadata:
                after_payload["response_metadata"] = dict(response.metadata)
            after_ctx = LLMHookContext(payload=after_payload)
            for hook in self._hooks.after_llm_call:
                result = hook(after_ctx, dict(assistant_message))
                if isinstance(result, Mutate) and result.payload is not None:
                    assistant_message = result.payload
                    break

        # Sanitize agent name to comply with OpenAI's message name requirements
        assistant_message["name"] = sanitize_openai_tool_name(self.name)
        # Lets the next call check that a cached conversation ends with the
        # message the workflow actually recorded (see _conversation).
        assistant_message["id"] = str(uuid.uuid4())
        # Skip printing for orchestrators' internal LLM calls
        if not self.orchestrator:
            self.text_formatter.print_message(assistant_message)
        self._remember(history_id, conversation + [assistant_message], execution)
        return assistant_message

    def _call_llm_legacy(
        self,
        ctx: wf.WorkflowActivityContext,
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Ask the LLM to generate the next assistant message.

        Args:
            payload: Must contain 'instance_id'; may include 'task', 'time', and 'response_format'.

        Returns:
            Assistant message as a dict.

        Raises:
            AgentError: If the LLM call fails or yields no message.
        """
        # TODO(@sicoyle): i think i can use the instance_id in teh ctx instead here!!
        instance_id = payload.get("instance_id")
        task = payload.get("task")
        source = payload.get("source")
        response_format_name = payload.get("response_format")

        response_model = None
        if response_format_name:
            model_map = {
                "IterablePlanStep": IterablePlanStep,
                "NextStep": NextStep,
                "ProgressCheckOutput": ProgressCheckOutput,
            }
            response_model = model_map.get(response_format_name)
            if response_model is None:
                logger.warning(
                    "Unknown response_format '%s', ignoring", response_format_name
                )

        # Load state once for all sub-operations in this activity
        entry = self._infra.get_state(instance_id)

        # Activities run at least once: if a previous execution of this same
        # activity already saved its assistant message but the completion never
        # reached the sidecar, Dapr re-delivers it with the same task id and
        # input. Return the recorded message instead of appending the user turn
        # again and calling the LLM a second time, which would leave the first
        # execution's tool_calls without tool replies.
        assistant_message_id = self._call_llm_message_id(ctx, payload)
        if assistant_message_id:
            recorded = self._find_recorded_message(entry, assistant_message_id)
            if recorded is not None:
                logger.debug(
                    f"call_llm re-executed for instance {instance_id}; returning the "
                    "assistant message recorded by the previous execution"
                )
                return recorded

        chat_history = self._reconstruct_conversation_history(instance_id, entry=entry)
        messages = self.prompting_helper.build_initial_messages(
            user_input=task,
            chat_history=chat_history,
        )

        # Sync current system messages into per-instance state
        self._sync_system_messages_with_state(instance_id, messages, entry=entry)

        # Persist the user's turn (if any) into the instance timeline + memory
        # Only process and print user message if task is provided (initial turn)
        if task:
            user_message = self._get_last_user_message(messages)
            user_copy = dict(user_message) if user_message else None
            self._process_user_message(
                instance_id, task, user_copy, entry=entry, skip_save=True
            )

            # Skip printing for orchestrators' internal LLM calls
            if user_copy is not None and not self.orchestrator:
                self.text_formatter.print_message(
                    self._label_message_with_source(user_copy, source)
                )

        # Build generate kwargs. When the caller requested structured output
        # AND the conversation isn't mid-tool-loop (no tool_calls on the last
        # assistant message), omit tools/tool_choice so the model can't
        # legitimately respond with a tool call instead of JSON.
        last_assistant = next(
            (
                m
                for m in reversed(messages)
                if isinstance(m, dict) and m.get("role") == "assistant"
            ),
            None,
        )
        last_had_tool_calls = bool(last_assistant and last_assistant.get("tool_calls"))

        tools = self.get_llm_tools()
        generate_kwargs: Dict[str, Any] = {"messages": messages}
        fresh_structured_turn: bool = (
            response_model is not None and not last_had_tool_calls
        )

        if response_model is not None:
            generate_kwargs["response_format"] = response_model

        if tools and not fresh_structured_turn:
            generate_kwargs["tools"] = tools
            if self.execution.tool_choice is not None:
                generate_kwargs["tool_choice"] = self.execution.tool_choice

        # Resolve streaming context: if the session opted in, we emit chunks
        # via a StreamListener in addition to returning the final message.
        # NOTE: the actual ``self.llm.generate(...)`` call happens below, after
        # before_llm_call hook dispatch (HEAD moved generation past the hooks).
        stream_ctx = getattr(entry, "stream_context", None)
        # stream_ctx is the frozen per-session decision ("this session streams"),
        # set once in _resolve_stream_context and never re-derived from the live
        # self.execution.streaming flag. Gate streaming on stream_ctx alone here,
        # consistent with publish_stream_event / finalize_workflow — re-reading the
        # live flag mid-session let content deltas stop while control + terminal
        # chunks kept flowing (a partial, confusing stream).
        streaming_requested = bool(stream_ctx and response_model is None)
        if streaming_requested:
            generate_kwargs["stream"] = True

        # before_llm_call hook dispatch. Hooks fire inside this activity (rather
        # than in the workflow body) so they can perform non-deterministic work
        # like web search; the activity boundary records the final assistant
        # message so replays use the recorded output rather than re-running the
        # hook. First non-Proceed decision wins, mirroring before_tool_call.
        before_llm_decision: Optional[HookDecision] = None
        if self._hooks and self._hooks.before_llm_call:
            hook_payload: Dict[str, Any] = dict(generate_kwargs)
            if "messages" in hook_payload:
                hook_payload["messages"] = list(hook_payload["messages"])
            before_ctx = LLMHookContext(payload=hook_payload)
            for hook in self._hooks.before_llm_call:
                result = hook(before_ctx)
                if result is not None and not isinstance(result, Proceed):
                    before_llm_decision = result
                    break

        if isinstance(before_llm_decision, RequireApproval):
            raise NotImplementedError(
                "RequireApproval is not supported on before_llm_call. LLM hooks "
                "run inside the call_llm activity so they can perform non-"
                "deterministic work (e.g. web search). Workflow yields for "
                "external approval require the deterministic workflow body, "
                "where such hooks would not be replay-safe. Use RequireApproval "
                "on before_tool_call for HITL on tool dispatch instead."
            )

        synthesized_message: Optional[Dict[str, Any]] = None
        if isinstance(before_llm_decision, Skip):
            skip_content = (
                str(before_llm_decision.result)
                if before_llm_decision.result is not None
                else ""
            )
            synthesized_message = {"role": "assistant", "content": skip_content}
        elif isinstance(before_llm_decision, Deny):
            deny_reason = before_llm_decision.reason or "policy denial"
            synthesized_message = {
                "role": "assistant",
                "content": f"LLM call blocked: {deny_reason}",
            }
        elif (
            isinstance(before_llm_decision, Mutate)
            and before_llm_decision.payload is not None
        ):
            # Shallow-merge so a hook can override just the keys it cares about
            # (e.g. only `messages` for RAG) without dropping `tools`,
            # `response_format`, or `tool_choice` from generate_kwargs.
            generate_kwargs = {**generate_kwargs, **before_llm_decision.payload}

        response: Any = None
        if synthesized_message is not None:
            assistant_message = synthesized_message
        else:
            try:
                response = self.llm.generate(**generate_kwargs)
            except Exception as exc:  # noqa: BLE001
                # When structured output was requested (orchestration plan,
                # routing, progress check, etc.) a flaky LLM response surfaces a
                # StructureError deep inside the nested activity / sub-orchestration
                # chain. Attach enough context so the workflow log shows the
                # failing schema/provider/model instead of a bare
                # "Extraction failed: No content found for JSON mode".
                if response_model is not None:
                    provider = getattr(self.llm, "provider", "unknown")
                    model_name = getattr(self.llm, "model", "unknown")
                    raise AgentError(
                        f"LLM structured-output call failed (schema="
                        f"{response_format_name!r}, provider={provider!r}, "
                        f"model={model_name!r}, agent={self.name!r}): {exc}"
                    ) from exc
                raise AgentError(str(exc)) from exc

            # Handle structured output (Pydantic model) vs streaming vs regular.
            if response_model is not None:
                # Structured output: response is the Pydantic model itself
                if hasattr(response, "model_dump"):
                    # Response is the structured Pydantic object
                    content = json.dumps(response.model_dump())
                else:
                    # Fallback: try to serialize as-is
                    content = json.dumps(response)

                assistant_message = {
                    "role": "assistant",
                    "content": content,
                }
                # Structured-output path still honours streaming: emit a uniform
                # START+TURN_COMPLETE so consumers see the final payload.
                if stream_ctx:
                    self._emit_non_streaming_stream(
                        stream_ctx=stream_ctx,
                        instance_id=instance_id,
                        turn=int(payload.get("turn", 0)),
                        phase=payload.get(STREAM_PHASE),
                        assistant_message=assistant_message,
                        metadata={"structured_output": True},
                    )
            elif streaming_requested and self._is_chunk_iterator(response):
                assistant_message = self._consume_llm_stream(
                    response=response,
                    stream_ctx=stream_ctx,
                    instance_id=instance_id,
                    turn=int(payload.get("turn", 0)),
                    phase=payload.get(STREAM_PHASE),
                )
            else:
                # Regular chat response — either streaming wasn't requested or the
                # provider fell back (e.g., Dapr Conversation API pre-streaming).
                stream_metadata: Optional[Dict[str, Any]] = None
                if isinstance(response, LLMChatResponse):
                    assistant_message = response.get_message()
                    # Forward provider metadata (usage, model, fallback tag, …)
                    # so TURN_COMPLETE carries it — mirroring the real streaming
                    # path, which forwards the accumulator metadata.
                    if response.metadata:
                        stream_metadata = dict(response.metadata)
                    finish_reason = (
                        response.results[0].finish_reason if response.results else None
                    )
                    if finish_reason:
                        stream_metadata = stream_metadata or {}
                        stream_metadata.setdefault("finish_reason", finish_reason)
                    fallback = bool(
                        (response.metadata or {}).get(
                            "dapr_conversation_streaming_unsupported"
                        )
                    )
                else:
                    assistant_message = response.get_message()
                    fallback = False
                if assistant_message is None:
                    raise AgentError("LLM returned no assistant message.")
                assistant_message = assistant_message.model_dump()
                if streaming_requested or fallback:
                    # Preserve the uniform stream shape when a streaming request
                    # ended up non-streaming (Dapr fallback, future providers).
                    if stream_ctx:
                        self._emit_non_streaming_stream(
                            stream_ctx=stream_ctx,
                            instance_id=instance_id,
                            turn=int(payload.get("turn", 0)),
                            phase=payload.get(STREAM_PHASE),
                            assistant_message=assistant_message,
                            metadata=stream_metadata,
                        )

        # after_llm_call hook dispatch. Receives a copy of the built
        # assistant_message and may return Mutate(payload=<replacement dict>) to
        # replace it before persistence. Skip / Deny / RequireApproval are no-ops
        # on the after-path since the LLM has already produced output. Hooks
        # receive a shallow copy so in-place mutation cannot bypass the Mutate
        # contract.
        if self._hooks and self._hooks.after_llm_call:
            after_payload: Dict[str, Any] = dict(generate_kwargs)
            if "messages" in after_payload:
                after_payload["messages"] = list(after_payload["messages"])
            # Surface provider response metadata (token usage, finish_reason, …)
            # so hooks can do per-call usage accounting without having to
            # wrap/monkeypatch the LLM client themselves.
            if isinstance(response, LLMChatResponse) and response.metadata:
                after_payload["response_metadata"] = dict(response.metadata)
            after_ctx = LLMHookContext(payload=after_payload)
            for hook in self._hooks.after_llm_call:
                result = hook(after_ctx, dict(assistant_message))
                if isinstance(result, Mutate) and result.payload is not None:
                    assistant_message = result.payload
                    break

        if assistant_message_id:
            assistant_message["id"] = assistant_message_id
        self._save_assistant_message(
            instance_id, assistant_message, entry=entry, skip_save=True
        )
        # Skip printing for orchestrators' internal LLM calls
        if not self.orchestrator:
            self.text_formatter.print_message(assistant_message)
        # Single save for the entire activity
        self.save_state(instance_id, entry=entry)
        return assistant_message

    @staticmethod
    def _history_instance_id(ctx: Any, payload: Dict[str, Any]) -> str:
        """The workflow instance that scheduled this activity: its history holds the conversation."""
        workflow_id = getattr(ctx, "workflow_id", None)
        if isinstance(workflow_id, str):
            return workflow_id
        return str(payload.get("instance_id"))

    def _conversation(
        self,
        instance_id: str,
        length: int,
        last_id: Optional[str],
        execution: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Return the conversation of ``instance_id`` so far, as a new list.

        Served from this worker's cache when it holds exactly ``length``
        messages of this ``execution`` ending with the assistant message
        ``last_id``. Otherwise the
        conversation is rebuilt from the instance's workflow history, which
        covers a cold or restarted worker, an eviction, and a retried call
        whose earlier attempt ran elsewhere.

        Raises:
            AgentError: If the history does not hold ``length`` messages.
        """
        if length == 0:
            return []
        with self._conversations_lock:
            entry = self._conversations.get(instance_id)
        if entry is not None and entry[0] == execution:
            cached = entry[1]
            if len(cached) == length and cached[-1].get("id") == last_id:
                return list(cached)
        messages = fold_conversation(
            self._instance_history(instance_id), self._activity_name(self.call_llm)
        )
        if len(messages) != length:
            raise AgentError(
                f"Workflow history of instance {instance_id} holds {len(messages)} "
                f"conversation messages; the workflow expected {length}. Runs "
                "started on an older dapr-agents version cannot continue on "
                "this one; restart them."
            )
        logger.debug(
            "Rebuilt conversation of %s from workflow history (%d messages)",
            instance_id,
            len(messages),
        )
        return messages

    def _recorded_result(
        self,
        instance_id: str,
        length: int,
        last_id: Optional[str],
        new_messages: List[Dict[str, Any]],
        execution: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        The assistant message this call already produced on this worker, if any.

        An activity is delivered at least once. When its completion was lost
        after it ran here, the cache still holds the conversation it left: the
        prefix this call was given, its new messages, then its answer. The
        entry must come from the same execution: a new execution can reuse the
        instance id and start with the same task.
        """
        with self._conversations_lock:
            entry = self._conversations.get(instance_id)
        if entry is None or entry[0] != execution:
            return None
        cached = entry[1]
        if len(cached) != length + len(new_messages) + 1:
            return None
        if length and cached[length - 1].get("id") != last_id:
            return None
        if cached[length:-1] != new_messages:
            return None
        return dict(cached[-1])

    def _remember(
        self,
        instance_id: str,
        messages: List[Dict[str, Any]],
        execution: Optional[str] = None,
    ) -> None:
        with self._conversations_lock:
            self._conversations[instance_id] = (execution, messages)

    def _forget(self, instance_id: str) -> None:
        with self._conversations_lock:
            self._conversations.pop(instance_id, None)

    def _instance_history(self, instance_id: str) -> List[Any]:
        """Committed history events of ``instance_id``, with payloads, from the sidecar."""
        # ponytail: the SDK's public get_workflow_history drops activity
        # payloads, so this reads the raw events through the durabletask client
        # the workflow client wraps. Switch to a public accessor once there is one.
        client = self._get_wf_client()._DaprWorkflowClient__obj
        try:
            return client.get_instance_history(instance_id)
        except grpc.RpcError as exc:
            code = getattr(exc, "code", None)
            if callable(code) and code() == grpc.StatusCode.UNIMPLEMENTED:
                raise AgentError(
                    "Rebuilding a conversation from workflow history needs a "
                    "Dapr runtime of 1.17 or later."
                ) from exc
            raise

    @staticmethod
    def _call_llm_message_id(
        ctx: wf.WorkflowActivityContext, payload: Dict[str, Any]
    ) -> Optional[str]:
        """
        Deterministic id for the assistant message a ``call_llm`` execution saves.

        The id is derived from the workflow instance, the activity attempt key
        and the activity input, all of which are identical when Dapr re-runs the
        same ``call_llm`` call, so a re-execution can find what the previous
        execution recorded. The attempt key is the SDK's ``task_execution_id``,
        which is stable across both re-delivery and retry-policy retries (a
        retry is rescheduled under a new ``task_id``). Sidecars that do not send
        a ``task_execution_id`` fall back to ``task_id``, which still covers
        re-delivery. The input is included so that reusing an instance id for a
        new run does not match messages left over from an earlier run.

        Returns ``None`` when ``ctx`` is not a ``WorkflowActivityContext`` (for
        example when ``call_llm`` is invoked directly rather than as a workflow
        activity): there is nothing to key on, so every execution calls the
        LLM.

        Raises:
            AgentError: If ``ctx`` is a ``WorkflowActivityContext`` without a
                ``task_execution_id`` whose ``task_id`` is missing or not an
                ``int``. The Dapr SDK declares ``task_id`` as an ``int``;
                failing here keeps a change to that contract from silently
                disabling the re-delivery guard.
        """
        if not isinstance(ctx, wf.WorkflowActivityContext):
            return None
        execution_id = DurableAgent._task_execution_id(ctx)
        if execution_id:
            attempt_key = f"exec:{execution_id}"
        else:
            task_id = getattr(ctx, "task_id", None)
            if not isinstance(task_id, int) or isinstance(task_id, bool):
                raise AgentError(
                    "call_llm expected WorkflowActivityContext.task_id to be an int, "
                    f"got {type(task_id).__name__}; it is needed to detect a "
                    "re-delivered call_llm activity, so the Dapr workflow SDK in use "
                    "may be incompatible with this version of dapr-agents"
                )
            attempt_key = f"task:{task_id}"
        workflow_id = getattr(ctx, "workflow_id", None)
        if not isinstance(workflow_id, str):
            workflow_id = str(payload.get("instance_id"))
        activity_input = json.dumps(payload, sort_keys=True, default=str)
        return str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"dapr-agents:call_llm:{workflow_id}:{attempt_key}:{activity_input}",
            )
        )

    @staticmethod
    def _task_execution_id(ctx: wf.WorkflowActivityContext) -> Optional[str]:
        """
        Return the activity's ``task_execution_id``, or ``None`` if unavailable.

        ``WorkflowActivityContext`` only exposes it on the inner durabletask
        ``ActivityContext``. Older sidecars send an empty string.
        """
        get_inner_context = getattr(ctx, "get_inner_context", None)
        if not callable(get_inner_context):
            return None
        execution_id = getattr(get_inner_context(), "task_execution_id", None)
        if isinstance(execution_id, str) and execution_id:
            return execution_id
        return None

    @staticmethod
    def _find_recorded_message(entry: Any, message_id: str) -> Optional[Dict[str, Any]]:
        """Return the message with ``message_id`` from ``entry`` as a dict, if any."""
        for msg in reversed(getattr(entry, "messages", None) or []):
            if isinstance(msg, dict):
                if msg.get("id") == message_id:
                    return dict(msg)
            elif getattr(msg, "id", None) == message_id:
                return msg.model_dump(mode="json", exclude={"timestamp"})
        return None

    # ------------------------------------------------------------------
    # Built-in tool registration
    # ------------------------------------------------------------------

    def _register_builtin_tools(self) -> None:
        """Install the framework's built-in tools (``ask_user``, ...).

        Gated so upgrading agents don't accidentally expose new tools to the
        LLM (backwards-compatibility preservation):

        - Skipped when ``streaming`` is disabled — ``ask_user`` only functions
          when a session ``stream_context`` is present; surfacing it to the
          LLM without streaming would hang on ``wait_for_external_event`` and
          eventually time out with a sentinel, which is a regression.
        - Skipped for orchestrators — they coordinate via strategy, not by
          asking the user directly.
        - Skipped unless the user explicitly lists the tool in
          ``AgentExecutionConfig.builtin_tools`` (default is an empty list).
        """

        if self.execution.streaming:
            _warn_streaming_alpha()
        if self.execution.orchestration_mode:
            return
        if not self.execution.streaming:
            return
        for name in self.execution.builtin_tools or []:
            factory = BUILTIN_TOOL_FACTORIES.get(name)
            if factory is None:
                logger.warning(
                    "Unknown builtin tool %r requested for agent '%s'; known "
                    "built-ins: %s. Skipping.",
                    name,
                    self.name,
                    sorted(BUILTIN_TOOL_FACTORIES),
                )
                continue
            if self.tool_executor.get_tool(name) is None:
                self.tool_executor.register_tool(factory(self))

    # ------------------------------------------------------------------
    # Streaming helpers
    # ------------------------------------------------------------------

    def _resolve_stream_context(
        self,
        *,
        metadata: Dict[str, Any],
        instance_id: str,
        otel_span_context: Optional[Dict[str, Any]],
    ) -> Optional[StreamContextDict]:
        """Return the stream context for this workflow, or ``None`` when not streaming.

        Pure function of inputs — safe to call from the workflow body. Does
        **not** read ``self.execution.streaming`` or
        ``self.execution.stream_listener`` because those are mutable at
        runtime (hot-reload via Configuration Store) and reading them here
        would make workflow replays non-deterministic. The runner is
        responsible for stamping ``STREAM_LISTENER_CONFIG`` into the payload
        metadata before scheduling when streaming is enabled for the
        session; for ``.subscribe()`` callers that want streaming on
        pub/sub-triggered invocations, include ``_stream_listener_config``
        in the ``TriggerAction._message_metadata`` at publish time.

        Resolution order:
        - If inbound metadata carries ``STREAM_CONTEXT``, inherit it and
          append ``self.name`` to ``call_path``.
        - Otherwise, if metadata has ``STREAM_LISTENER_CONFIG``, synthesize
          a root context with ``depth=0`` and ``call_path=[self.name]``.
        - If neither is present, streaming is disabled for this run.
        """

        incoming = metadata.get(STREAM_CONTEXT) if metadata else None
        if incoming:
            ctx_copy = dict(incoming)
            path = list(ctx_copy.get("call_path") or [])
            if not path or path[-1] != self.name:
                path.append(self.name)
            ctx_copy["call_path"] = path
            return ctx_copy

        listener_config = None
        if metadata:
            listener_config = metadata.get(STREAM_LISTENER_CONFIG)

        if not listener_config:
            return None

        trace_parent = None
        if otel_span_context and isinstance(otel_span_context, dict):
            trace_parent = otel_span_context.get("traceparent")

        include_complete = bool((metadata or {}).get(INCLUDE_COMPLETE_MESSAGE, False))

        return {
            "root_instance_id": instance_id,
            "listener_config": listener_config,
            "parent_agent": None,
            "parent_instance_id": None,
            "depth": 0,
            "call_path": [self.name],
            "trace_parent": trace_parent,
            "include_complete_message": include_complete,
        }

    @staticmethod
    def _is_chunk_iterator(response: Any) -> bool:
        """Return True if the LLM response is a streaming chunk iterator.

        Non-streaming responses from every provider are ``LLMChatResponse``
        (or a subclass). Anything else that is iterable but not a string
        we treat as a chunk stream.
        """

        if isinstance(response, LLMChatResponse):
            return False
        if isinstance(response, (str, bytes, dict)):
            return False
        return hasattr(response, "__iter__") or hasattr(response, "__next__")

    # Listener types worth caching per-session (building them spawns a
    # background thread + event loop; rebuilding per event is wasteful in
    # orchestrators that emit many lightweight events like
    # ORCHESTRATION_DECISION / TURN_PAUSED). In-process listeners are
    # excluded because they're cheap to build and bound to a specific
    # asyncio loop whose lifetime the runner manages.
    _CACHEABLE_LISTENER_TYPES: frozenset = frozenset({"pubsub", "webhook", "composite"})
    # Listener types the agent will build from a config that arrived via
    # durable workflow state. Explicitly excludes ``"custom"`` (dotted-import
    # factory): the HTTP surface already rejects custom types at the 400
    # boundary, but state can be populated through other paths (compromised
    # child agent, direct state-store write during migration). Keeping this
    # allowlist here is defence-in-depth for that eventuality. Registered
    # user factories are referenced by their registered name — they don't
    # need the ``"custom"`` type discriminator — so they remain reachable
    # for the legitimate use case.
    _STATE_SAFE_LISTENER_TYPES: frozenset = frozenset(
        {"pubsub", "in_process", "webhook", "composite"}
    )

    def _acquire_listener(
        self,
        listener_cfg: Dict[str, Any],
        instance_id: str,
        root_instance_id: Optional[str] = None,
    ) -> Tuple[Optional[StreamListener], bool]:
        """Return ``(listener, owns_it)`` for this session's listener config.

        When the listener type is cacheable, stores the built listener on
        ``self._stream_listener_cache`` keyed by ``(root_instance_id, cfg_hash)``
        so every agent in a multi-agent session reuses a single transport
        thread rather than each spawning its own. Only the root agent's
        ``finalize_workflow`` reaps the cache entry on session end; sub-agent
        finalizations don't touch it.

        For non-cacheable types (in-process), builds fresh and transfers
        ownership to the caller (``owns_it=True``).

        Listener construction runs with ``allow_custom=False`` to prevent
        the dotted-import factory from being reachable via any path that
        writes into workflow state. Registered user factories (via
        ``register_stream_listener("my-type", ...)``) remain usable — they
        are looked up by their registered name, not the ``"custom"``
        discriminator.
        """

        ltype = listener_cfg.get("type")
        with _LISTENER_REGISTRY_LOCK:
            registered_user_types = set(_USER_LISTENERS)
        if (
            ltype not in self._STATE_SAFE_LISTENER_TYPES
            and ltype not in registered_user_types
        ):
            logger.error(
                "Refusing to build listener of unknown/unsafe type %r for "
                "instance=%s (listener_cfg came from workflow state).",
                ltype,
                instance_id,
            )
            return None, False

        cacheable = ltype in self._CACHEABLE_LISTENER_TYPES
        cache_key: Optional[tuple] = None
        # Fall back to the current instance id only when the caller
        # couldn't provide the root — keeps single-agent sessions working
        # even without stream_ctx propagation.
        cache_owner = root_instance_id or instance_id
        if cacheable:
            cache_key = (
                cache_owner,
                json.dumps(listener_cfg, sort_keys=True, default=str),
            )
            with self._stream_listener_cache_lock:
                cached = self._stream_listener_cache.get(cache_key)
            if cached is not None:
                return cached, False
        try:
            listener = build_listener(
                listener_cfg, infra=self._infra, allow_custom=False
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed to build stream listener for instance=%s: %s",
                instance_id,
                exc,
            )
            return None, False
        if cacheable and cache_key is not None:
            with self._stream_listener_cache_lock:
                # Another activity may have raced us; prefer the cached one.
                existing = self._stream_listener_cache.get(cache_key)
                if existing is not None:
                    listener.close()
                    return existing, False
                self._stream_listener_cache[cache_key] = listener
            return listener, False
        return listener, True

    def _drop_session_listeners(self, root_instance_id: str) -> None:
        """Close and remove every cached listener for the given session.

        Only the ROOT instance's ``finalize_workflow`` should call this —
        sub-agents share the same cache entries and would otherwise tear
        down the listener while orchestrator turns are still emitting.
        """
        to_close: List[StreamListener] = []
        with self._stream_listener_cache_lock:
            for key in list(self._stream_listener_cache.keys()):
                if key[0] == root_instance_id:
                    to_close.append(self._stream_listener_cache.pop(key))
        for listener in to_close:
            try:
                listener.close()
            except Exception as exc:  # noqa: BLE001
                logger.debug(
                    "Cached listener close raised for root=%s: %s",
                    root_instance_id,
                    exc,
                )

    def _build_stream_emitter(
        self,
        *,
        stream_ctx: Dict[str, Any],
        instance_id: str,
        turn: int,
        phase: Optional[str],
    ) -> Optional[StreamEmitter]:
        """Resolve the listener for this session and wrap it in a ``StreamEmitter``.

        Returns ``None`` when the listener cannot be built (misconfigured
        session). Errors are logged at WARNING; the activity falls back to
        the non-streaming code path so durability is never compromised.
        """

        listener_cfg = stream_ctx.get("listener_config")
        if not listener_cfg:
            logger.warning(
                "stream_context on entry=%s is missing 'listener_config'; "
                "skipping stream emission",
                instance_id,
            )
            return None
        root_instance_id = stream_ctx.get("root_instance_id", instance_id)
        listener, owns = self._acquire_listener(
            listener_cfg, instance_id, root_instance_id=root_instance_id
        )
        if listener is None:
            return None
        include_complete = bool(stream_ctx.get("include_complete_message", False))
        return StreamEmitter(
            listener=listener,
            owns_listener=owns,
            agent_name=self.name,
            workflow_instance_id=instance_id,
            turn=turn,
            root_instance_id=root_instance_id,
            parent_agent=stream_ctx.get("parent_agent"),
            parent_instance_id=stream_ctx.get("parent_instance_id"),
            depth=int(stream_ctx.get("depth", 0)),
            call_path=stream_ctx.get("call_path"),
            phase=phase,
            trace_parent=stream_ctx.get("trace_parent"),
            include_complete_message=include_complete,
        )

    def _consume_llm_stream(
        self,
        *,
        response: Any,
        stream_ctx: Dict[str, Any],
        instance_id: str,
        turn: int,
        phase: Optional[str],
    ) -> Dict[str, Any]:
        """Iterate a provider chunk stream through the configured listener."""

        emitter = self._build_stream_emitter(
            stream_ctx=stream_ctx,
            instance_id=instance_id,
            turn=turn,
            phase=phase,
        )
        if emitter is None:
            # Listener unavailable — accumulate locally without emission.
            accumulator = AssistantMessageAccumulator()
            for packet in response:
                accumulator.ingest(packet)
            return accumulator.assistant_message()
        try:
            return emitter.consume(response)
        finally:
            emitter.close()

    def _emit_non_streaming_stream(
        self,
        *,
        stream_ctx: Dict[str, Any],
        instance_id: str,
        turn: int,
        phase: Optional[str],
        assistant_message: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Emit a uniform ``START + TURN_COMPLETE`` when no real streaming happened."""

        emitter = self._build_stream_emitter(
            stream_ctx=stream_ctx,
            instance_id=instance_id,
            turn=turn,
            phase=phase,
        )
        if emitter is None:
            return
        try:
            emitter.consume_non_streaming(assistant_message, metadata=metadata)
        finally:
            emitter.close()

    def run_tool(
        self, ctx: wf.WorkflowActivityContext, payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Execute a single tool call.

        Once the validation guards below pass, always returns a ToolMessage
        — even if tool execution itself fails. This ensures every
        tool_call_id has a corresponding tool message, maintaining proper
        conversation history.

        Args:
            payload: Keys 'tool_call', 'instance_id', 'time', 'order'.

        Returns:
            ToolMessage as a dict. Contains error message if execution failed.

        Raises:
            AgentError: If tool arguments contain invalid JSON, or if the
                resolved tool is a ``WorkflowContextInjectedTool`` (which
                cannot run inside an activity — see the guard below).
        """
        tool_call = payload.get("tool_call", {})
        fn_name = tool_call["function"]["name"]
        raw_args = tool_call["function"].get("arguments", "")
        try:
            args = json.loads(raw_args) if raw_args else {}
        except json.JSONDecodeError as exc:
            raise AgentError(f"Invalid JSON in tool args: {exc}") from exc

        # Unwrap MCP-style kwargs wrapper so executor receives flat arguments.
        # This is necessary bc some tool schemas expose a single "kwargs" object and so the llm may return that shape.
        if (
            isinstance(args, dict)
            and len(args) == 1
            and "kwargs" in args
            and isinstance(args.get("kwargs"), dict)
        ):
            args = args["kwargs"]

        # Sanity-check: run_tool activities cannot execute
        # WorkflowContextInjectedTool instances because activities don't have
        # a workflow context to inject. If a tool that needs ctx somehow
        # reached this path (e.g. registration drift between workflow replay
        # and activity execution), fail with an actionable error instead of
        # the opaque "Missing workflow context" that surfaces two layers up.
        tool_obj = self.tool_executor.get_tool(fn_name)
        if isinstance(tool_obj, WorkflowContextInjectedTool):
            raise AgentError(
                f"Tool '{fn_name}' ({type(tool_obj).__name__}) requires a "
                f"DaprWorkflowContext and cannot run inside the run_tool "
                f"activity. The workflow's dispatch loop should have routed "
                f"this tool inline. Check for tool-executor state drift "
                f"between dispatch and activity execution, or for code "
                f"paths that invoke run_tool directly."
            )

        async def _execute_tool() -> Any:
            # Set inside the coroutine, so the tool call's own task sees the
            # headers however _run_asyncio_task runs it. A failure deriving
            # them fails this tool call like any other tool error.
            with with_tool_call_headers(self._run_tool_headers(ctx)):
                return await self.tool_executor.run_tool(fn_name, **args)

        try:
            result = self._run_asyncio_task(_execute_tool())
            logger.debug(f"Tool {fn_name} returned: {result} (type: {type(result)})")
        except Exception as exc:
            # Ensure we always return a tool result, even on failure
            # This prevents orphaned tool_call_ids that would break conversation history and tool call validations by the LLM provider.
            logger.exception(
                f"Error executing tool '{fn_name}' with tool_call_id '{tool_call.get('id') if isinstance(tool_call, dict) else tool_call}': {exc}"
            )
            err_type = type(exc).__name__
            error_msg = f"Error executing tool '{fn_name}': {err_type}: {str(exc)}"
            result = error_msg

        # Serialize the tool result using centralized utility
        serialized_result = serialize_tool_result(result)

        tool_result = ToolMessage(
            content=serialized_result,
            role="tool",
            name=fn_name,
            tool_call_id=tool_call["id"],
        )

        # Print the tool result for visibility
        self.text_formatter.print_message(tool_result)
        return tool_result.model_dump()

    def _run_tool_headers(self, ctx: wf.WorkflowActivityContext) -> Dict[str, str]:
        """
        Derive the HTTP headers for the tool call of one ``run_tool`` activity.

        Args:
            ctx: The ``run_tool`` activity's context.

        Returns:
            What ``tool_call_headers`` returns for the run's start event.
            Empty when the option is not set, or when the run propagated no
            start event to the activity (a sidecar without history
            propagation, or an activity scheduled before the option was set).

        Raises:
            TypeError: If ``tool_call_headers`` returns a name or value that
                is not a string.
        """
        if self._tool_call_headers is None:
            return {}
        start = WorkflowRunStart.from_activity(ctx)
        if start is None:
            logger.warning(
                f"tool_call_headers is set but run {ctx.workflow_id} propagated "
                "no start event to its run_tool activity; calling the tool "
                "without headers"
            )
            return {}
        headers = dict(self._tool_call_headers(start))
        for name, value in headers.items():
            # Checked here so a bad value never reaches a client, where an
            # error message could echo it.
            if not isinstance(name, str) or not isinstance(value, str):
                raise TypeError(
                    "tool_call_headers must return string header names and "
                    f"values; header {name!r} is not a string with a string value"
                )
        return headers

    def save_tool_results(
        self, ctx: wf.WorkflowActivityContext, payload: Dict[str, Any]
    ) -> None:
        """
        Save tool results to instance state (``entry.messages`` + ``entry.tool_history``).

        This single activity handles two distinct call patterns:

        **Regular agent workflow** (``skip_messages=False``, the default):
            The LLM produced an ``assistant`` message containing ``tool_calls``,
            the tools ran (in parallel), and their results now need to be
            appended to ``entry.messages`` so the *next* ``call_llm`` sees a
            valid conversation sequence::

                [user, assistant+tool_calls, tool(A), tool(B)] → LLM

            Results are also recorded in ``entry.tool_history`` for
            observability and debugging.

        **Orchestration workflow** (``skip_messages=True``):
            Orchestrators dispatch agents *directly* via structured-output
            planning — there is **no** preceding ``assistant+tool_calls`` message
            in the conversation history.  Appending ``role:tool`` messages in
            this case would break the OpenAI API constraint that every tool
            message must immediately follow an assistant message that contains a
            matching ``tool_calls`` entry (HTTP 400).  With ``skip_messages=True``
            results are written to ``entry.tool_history`` only, preserving full
            observability without corrupting the message chain.

        Args:
            payload:
                - ``instance_id`` (str)
                - ``tool_results`` (list[dict]): ToolMessage-shaped dicts
                - ``tool_calls_by_id`` (dict): tool_call_id → dispatch metadata
                  (``tool_call``, ``is_agent_call``, ``child_instance_id``,
                  ``dispatch_time``)
                - ``tool_call_meta`` (list, optional): the same metadata by
                  position, aligned with ``tool_results``; preferred over
                  ``tool_calls_by_id`` so calls sharing an id are each recorded
                - ``skip_messages`` (bool, default ``False``): when ``True``,
                  skip appending to ``entry.messages`` (orchestration workflow
                  path — see above)
        """
        instance_id: str = payload.get("instance_id", "")
        tool_results_raw: List[Dict[str, Any]] = payload.get("tool_results", [])
        tool_results: List[ToolMessage] = [ToolMessage(**tr) for tr in tool_results_raw]
        tool_calls_by_id: Dict[str, Any] = payload.get("tool_calls_by_id", {})
        tool_call_meta: List[Optional[Dict[str, Any]]] = payload.get(
            "tool_call_meta"
        ) or [None] * len(tool_results)
        if len(tool_call_meta) != len(tool_results):
            logger.debug(
                "tool_call_meta has %d entries for %d results; falling back to "
                "tool_calls_by_id",
                len(tool_call_meta),
                len(tool_results),
            )
            tool_call_meta = [None] * len(tool_results)
        # When True, results go to tool_history only — not entry.messages.
        # See docstring for the full rationale.
        skip_messages: bool = payload.get("skip_messages", False)

        try:
            entry = self._infra.get_state(instance_id)
        except Exception:
            logger.exception(
                f"Failed to get workflow state for instance_id: {instance_id}"
            )
            raise

        last_message_is_assistant_with_tool_calls = False
        messages_list: list = []
        if entry is not None and hasattr(entry, "messages"):
            messages_list = getattr(entry, "messages")

        # Check if the last non-tool message is an assistant with tool_calls.
        # Scan messages_list from the end, skipping tool messages already saved
        # and counting them: they are this turn's replies so far.
        # Only set True when we actually confirm the right message is present;
        # an empty messages_list stays False so we never append tool results
        # to a message list that has no preceding assistant+tool_calls message.
        turn_replies: Counter[str] = Counter()
        scan_failed = False
        if messages_list:
            try:
                for msg in reversed(messages_list):
                    role = _message_field(msg, "role")
                    if role == "tool":
                        turn_replies[_message_field(msg, "tool_call_id") or ""] += 1
                        continue  # keep scanning back
                    # Anything else means it is not safe to append.
                    last_message_is_assistant_with_tool_calls = bool(
                        role == "assistant" and _message_field(msg, "tool_calls")
                    )
                    break
            except Exception as e:
                logger.warning(
                    "Could not scan messages to verify tool result ordering "
                    "for instance %s; proceeding with save (optimistic), "
                    "falling back to tool_history dedupe: %s",
                    instance_id,
                    e,
                    exc_info=True,
                )
                last_message_is_assistant_with_tool_calls = True
                scan_failed = True

        # Results already saved, so a re-run of this activity (Dapr may
        # re-deliver it) does not save them twice. Counted per id, so ids
        # repeated within a batch ("" or reused) are each matched once.
        already_saved: Counter[str] = Counter()
        if (
            skip_messages
            or scan_failed
            or not last_message_is_assistant_with_tool_calls
        ):
            # Orchestrator tool_call_ids are the child instance ID, which the
            # orchestrator dispatch code (the only caller that sets
            # skip_messages) generates once per dispatch, so they cannot repeat
            # across dispatches; the LLM never chooses them.
            # For the other cases, tool_history is the only record of an
            # earlier run.
            if entry is not None and hasattr(entry, "tool_history"):
                for record in getattr(entry, "tool_history", []):
                    tid = getattr(record, "tool_call_id", None)
                    if tid:
                        already_saved[tid] += 1
        else:
            # Only this turn's replies count. Providers reuse tool_call_ids
            # across turns (e.g. "call_0" every turn), so an id from an
            # earlier turn must not suppress this turn's result.
            # This relies on each turn's results being saved in one call:
            # agent_workflow collects every result of a turn (executed,
            # hook-denied, hook-skipped, approval outcomes, ask_user) into one
            # list before calling this activity once. Any reply already after
            # the assistant message therefore comes from a re-run of this same
            # call. Splitting a turn's save across calls would need a
            # different dedupe key.
            already_saved = turn_replies

        # Process each tool result
        for tool_result, positional_info in zip(tool_results, tool_call_meta):
            tool_call_id = tool_result.tool_call_id

            if already_saved[tool_call_id or ""] > 0:
                already_saved[tool_call_id or ""] -= 1
                logger.debug(f"Tool result {tool_call_id} already in entry, skipping")
                continue

            # Append role:tool message so the LLM sees the response on the next
            # turn.  Skipped for orchestrator dispatches — see docstring.
            # Also validate message ordering when skip_messages=False
            if not skip_messages:
                # Only proceed if the last message is an assistant message with tool_calls
                # All tool messages in this batch are responses to that assistant message
                if not last_message_is_assistant_with_tool_calls:
                    logger.warning(
                        f"Skipping tool result {tool_call_id}: tool messages must follow "
                        "an assistant message with tool_calls. Last message is not an assistant "
                        "with tool_calls."
                    )
                elif entry is not None and hasattr(entry, "messages"):
                    tool_message_model = (
                        self._message_coercer(tool_result.model_dump())
                        if getattr(self, "_message_coercer", None)
                        else self._message_dict_to_message_model(
                            tool_result.model_dump()
                        )
                    )
                    entry.messages.append(tool_message_model)
                    if hasattr(entry, "last_message"):
                        entry.last_message = tool_message_model

            # Always record in tool_history regardless of skip_messages so that
            # every agent dispatch (including orchestrator ones) is observable.
            if entry is not None and hasattr(entry, "tool_history"):
                tc_info = positional_info or tool_calls_by_id.get(tool_call_id, {})
                tc = tc_info.get("tool_call", {})
                fn = tc.get("function", {})
                raw_args = fn.get("arguments", "")
                try:
                    args = json.loads(raw_args) if raw_args else {}
                except json.JSONDecodeError:
                    args = {}
                raw_dispatch = tc_info.get("dispatch_time")
                if raw_dispatch:
                    started_at = self._coerce_datetime(
                        datetime.fromisoformat(raw_dispatch)
                    )
                else:
                    started_at = self._coerce_datetime(datetime.now(timezone.utc))
                completed_at = self._coerce_datetime(datetime.now(timezone.utc))
                is_agent_call = tc_info.get("is_agent_call", False)
                # For regular agent-as-tool calls, child_instance_id is the
                # UUID we pre-generated and passed to ctx.call_child_workflow.
                # For orchestrator dispatches the tool_call_id IS the child
                # instance ID (no separate field needed), so fall back to it.
                agent_wf_instance_id = tc_info.get("child_instance_id") or (
                    tool_call_id if is_agent_call else None
                )
                # map hook decision labels to the right execution status
                hook_decision_label = tc_info.get("hook_decision")
                if hook_decision_label == "denied":
                    exec_status = ToolExecutionStatus.DENIED
                elif hook_decision_label == "skipped":
                    exec_status = ToolExecutionStatus.SKIPPED
                else:
                    exec_status = ToolExecutionStatus.COMPLETED
                entry.tool_history.append(
                    ToolExecutionRecord(
                        tool_call_id=tool_call_id,
                        tool_name=tool_result.name or fn.get("name", ""),
                        tool_args=args,
                        status=exec_status,
                        is_agent_call=is_agent_call,
                        execution_result=tool_result.content,
                        executing_agent=self.name,
                        agent_workflow_instance_id=agent_wf_instance_id,
                        started_at=started_at,
                        completed_at=completed_at,
                    )
                )

            logger.debug(f"Added tool result {tool_call_id} to memory")

        self.save_state(instance_id, entry=entry)

    def _get_wf_client(self) -> wf.DaprWorkflowClient:
        """Return the shared workflow client, creating it on first use."""
        with self._wf_client_lock:
            if self._wf_client is None:
                self._wf_client = wf.DaprWorkflowClient()
            return self._wf_client

    def _pending_approvals_key(self) -> str:
        """Dapr State Store key for the agent-scoped pending-approvals dict."""
        return f"{self.name}:pending_approvals".lower()

    def _persist_pending_approvals(self) -> None:
        """
        Write the current _pending_approvals dict to Dapr State Store so it
        survives process crashes.  No-op when no state store is configured or
        the agent cannot wait for approvals.
        """
        if not self._approvals_possible:
            return
        if not self.state_store:
            return
        try:
            self.state_store.save(
                key=self._pending_approvals_key(),
                value=self._pending_approvals,
            )
        except Exception:
            logger.exception("Failed to persist pending approvals to state store")

    def _restore_pending_approvals(self) -> None:
        """
        Load previously persisted pending approvals from Dapr State Store into
        _pending_approvals on agent startup.  Entries whose workflow is no longer
        RUNNING are dropped so stale requests from already-finished workflows are
        not surfaced.  No-op when no state store is configured or the agent
        cannot wait for approvals.
        """
        if not self._approvals_possible:
            return
        if not self.state_store:
            return
        try:
            data = self.state_store.load(key=self._pending_approvals_key(), default={})
            if not data:
                return
            wf_client = self._get_wf_client()
            _ACTIVE = {wf.WorkflowStatus.RUNNING, wf.WorkflowStatus.SUSPENDED}
            for approval_request_id, event_data in data.items():
                instance_id = event_data.get("instance_id", "")
                try:
                    state = wf_client.get_workflow_state(
                        instance_id, fetch_payloads=False
                    )
                    if state is not None and state.runtime_status in _ACTIVE:
                        self._pending_approvals[approval_request_id] = event_data
                except Exception:
                    logger.debug(
                        f"Could not check workflow state for instance {instance_id} during approval restore; skipping."
                    )
            logger.info(
                f"Restored {len(self._pending_approvals)} pending approval(s) from state store for agent '{self.name}'."
            )
        except Exception:
            logger.exception(
                f"Failed to restore pending approvals from state store for agent '{self.name}'."
            )

    def publish_approval_request(
        self, ctx: wf.WorkflowActivityContext, payload: Dict[str, Any]
    ) -> str:
        """
        Deliver an ApprovalRequiredEvent and track it for HTTP polling.

        This activity is called from _request_approval inside agent_workflow.
        Wrapping the delivery in an activity keeps the workflow deterministic — the
        activity result is cached, so on replay the delivery does not fire again.

        Always stores the event in _pending_approvals so GET /hitl/approvals can
        surface it regardless of serving mode. If pubsub_name is set, also publishes
        to the configured Dapr pub/sub topic so external listeners (Slack bots,
        dashboards) can receive it.

        Args:
            payload: Keys 'event' (serialized ApprovalRequiredEvent dict),
                'pubsub_name' (optional pub/sub component name), 'topic' (topic name).

        Returns:
            The published approval_request_id. The workflow waits on this recorded
            value, so replays keep waiting on the id the approver received.
        """
        event_data = payload["event"]
        pubsub_name = payload.get("pubsub_name")
        topic = payload.get("topic")
        approval_request_id = event_data.get("approval_request_id")
        if not approval_request_id:
            # The workflow treats a None result as a publish by older code.
            logger.error(
                "Refusing to publish approval request without an id "
                "(tool='%s', instance=%s)",
                event_data.get("step_name"),
                event_data.get("instance_id"),
            )
            raise ValueError("approval request event has no approval_request_id")

        self._pending_approvals[approval_request_id] = event_data
        self._persist_pending_approvals()

        if pubsub_name:

            async def _publish() -> None:
                await publish_message(
                    pubsub_name=pubsub_name,
                    topic_name=topic,
                    message=event_data,
                    client_factory=self.async_client_factory,
                )

            self._run_asyncio_task(_publish())
            logger.info(
                f"Published approval request {approval_request_id} for step '{event_data.get('step_name')}' to topic '{topic}'"
            )
        else:
            logger.info(
                f"Stored approval request {approval_request_id} for step '{event_data.get('step_name')}' (no pub/sub configured; poll GET /hitl/approvals or use Dapr sidecar raiseEvent API)"
            )
        return approval_request_id

    def broadcast_to_team(
        self, ctx: wf.WorkflowActivityContext, payload: Dict[str, Any]
    ) -> None:
        """
        Broadcast a message to all agents via pub/sub (if a broadcast topic is set).

        Args:
            payload: Dict containing 'message' (assistant/user-like dict).
        """
        message = payload.get("message", {})
        if not isinstance(message, dict) or not self.broadcast_topic_name:
            logger.debug(
                "Skipping broadcast because payload is invalid or topic is unset."
            )
            return

        try:
            agents_metadata = self.get_agents_metadata(
                exclude_self=False, exclude_orchestrator=False
            )
        except Exception:  # noqa: BLE001
            logger.exception("Unable to load agents metadata; broadcast aborted.")
            return

        # Sanitize agent name to comply with OpenAI's message name requirements
        message["role"] = "user"
        message["name"] = sanitize_openai_tool_name(self.name)
        response_message = BroadcastMessage(**message)

        async def _broadcast() -> None:
            await broadcast_message(
                message=response_message,
                broadcast_topic=self.broadcast_topic_name,
                message_bus=self.message_bus_name,
                source=self.name,
                agents_metadata=agents_metadata,
                client_factory=self.async_client_factory,
            )

        try:
            self._run_asyncio_task(_broadcast())
        except Exception:  # noqa: BLE001
            logger.exception("Failed to publish broadcast message.")

    def summarize(
        self, ctx: wf.WorkflowActivityContext, payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Summarize the conversation and its tool calls, then save the summary
        to the configured memory store (keyed by workflow instance id).

        Args:
            payload: ``instance_id`` (the memory key) and the scheduling
                workflow's conversation keys, as for ``call_llm``:
                ``new_messages``, ``history_len``, ``last_id``, ``execution``.

        Returns:
            Dict with "content" key holding the summary text, or empty dict if
            no memory/store or no conversation to summarize.
        """
        if "history_len" not in payload:  # scheduled by a run on the old path
            return self._summarize_legacy(ctx, payload)
        history_id = self._history_instance_id(ctx, payload)
        # The last turn's tool replies are still pending: no call_llm followed them.
        messages = self._conversation(
            history_id,
            payload.get("history_len", 0),
            payload.get("last_id"),
            payload.get("execution"),
        ) + list(payload.get("new_messages") or [])
        # The last reader of the conversation.
        self._forget(history_id)
        tool_calls = [
            call
            for m in messages
            if m.get("role") == "assistant"
            for call in m.get("tool_calls") or []
        ]
        return self._summarize_conversation(
            payload.get("instance_id") or history_id, messages, tool_calls
        )

    def _summarize_legacy(
        self, ctx: wf.WorkflowActivityContext, payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Summarize the conversation history and tool calls, then save the summary
        to the configured memory store (keyed by workflow instance id).

        Returns:
            Dict with "content" key holding the summary text, or empty dict if
            no memory/store or no conversation to summarize.
        """
        instance_id = ctx.workflow_id
        try:
            entry = self._infra.get_state(instance_id)
        except Exception:
            logger.exception(
                "Failed to get workflow state for instance_id: %s", instance_id
            )
            raise AgentError(
                f"Failed to get workflow state for instance_id: {instance_id}"
            )

        tool_history = getattr(entry, "tool_history", None) or []
        return self._summarize_conversation(instance_id, entry.messages, tool_history)

    # TODO(@sicoyle): I think we can rm this, but need to double check in follow up PR if dapr captures under the hood triggering workflow instance id.
    def finalize_workflow(
        self, ctx: wf.WorkflowActivityContext, payload: Dict[str, Any]
    ) -> None:
        """
        Release the instance's cached conversation.

        If this instance is the root of a streaming session (``depth == 0``),
        emit a ``SESSION_COMPLETE`` chunk so consumers know the whole session
        is done (vs. a sub-agent ``TURN_COMPLETE`` which only terminates one
        agent's turn).

        Args:
            payload: ``instance_id``, ``final_message`` and ``stream_context``.
        """
        if "stream_context" not in payload:  # scheduled by a run on the old path
            return self._finalize_workflow_legacy(ctx, payload)
        instance_id = payload.get("instance_id")
        if instance_id:
            self._forget(instance_id)

        stream_ctx = payload.get("stream_context")
        if not stream_ctx or int(stream_ctx.get("depth", 0)) != 0:
            return
        self._publish_session_complete(
            stream_ctx=stream_ctx,
            instance_id=instance_id,
            final_message=payload.get("final_message"),
        )
        # Reap cached listeners only from the session root. Sub-agents
        # share cache entries keyed by root_instance_id and must not close
        # the transport while orchestrator turns are still emitting.
        self._drop_session_listeners(stream_ctx.get("root_instance_id", instance_id))

    def _finalize_workflow_legacy(
        self, ctx: wf.WorkflowActivityContext, payload: Dict[str, Any]
    ) -> None:
        """
        Finalize workflow state: persist triggering_workflow_instance_id if provided.
        Status/output/end_time come from Dapr get_workflow; we do not store them here.

        If this instance is the root of a streaming session (``depth == 0``),
        emit a ``SESSION_COMPLETE`` chunk so consumers know the whole session
        is done (vs. a sub-agent ``TURN_COMPLETE`` which only terminates one
        agent's turn).
        """
        instance_id = payload.get("instance_id")
        triggering_workflow_instance_id = payload.get("triggering_workflow_instance_id")
        final_message = payload.get("final_message")

        try:
            entry = self._infra.get_state(instance_id)
        except Exception:
            logger.exception(
                "Failed to get workflow state for instance_id: %s", instance_id
            )
            raise

        if not entry:
            logger.warning("Workflow state not found for instance_id: %s", instance_id)
            return

        entry.triggering_workflow_instance_id = triggering_workflow_instance_id
        self.save_state(instance_id, entry=entry)

        stream_ctx = getattr(entry, "stream_context", None)
        if stream_ctx and int(stream_ctx.get("depth", 0)) == 0:
            self._publish_session_complete(
                stream_ctx=stream_ctx,
                instance_id=instance_id,
                final_message=final_message,
            )

        # Reap cached listeners only from the session root. Sub-agents
        # share cache entries keyed by root_instance_id and must not close
        # the transport while orchestrator turns are still emitting.
        if stream_ctx and int(stream_ctx.get("depth", 0)) == 0:
            root_id = stream_ctx.get("root_instance_id", instance_id)
            self._drop_session_listeners(root_id)

    def publish_stream_event(
        self, ctx: wf.WorkflowActivityContext, payload: Dict[str, Any]
    ) -> None:
        """Emit a one-off stream event (orchestration decision, turn pause, etc.).

        Takes a ``StreamChunkType`` value and an optional ``event_data`` /
        ``phase`` and publishes the envelope through the session's configured
        listener (``stream_context``). Activity so replay semantics remain clean:
        on workflow replay the cached activity result ensures we don't double-emit.
        """
        if not payload.get("stream_context"):  # scheduled by a run on the old path
            return self._publish_stream_event_legacy(ctx, payload)
        instance_id = payload.get("instance_id")
        event_type_raw = payload.get("event_type")
        event_data = payload.get("event_data")
        phase = payload.get("phase")
        turn = int(payload.get("turn", 0))
        stream_ctx = payload.get("stream_context")
        if not instance_id or not event_type_raw or not stream_ctx:
            return
        try:
            event_type = StreamChunkType(event_type_raw)
        except ValueError:
            logger.warning("Unknown stream event type: %s", event_type_raw)
            return

        emitter = self._build_stream_emitter(
            stream_ctx=stream_ctx,
            instance_id=instance_id,
            turn=turn,
            phase=phase,
        )
        if emitter is None:
            return
        try:
            # Bump sequence, emit a standalone event.
            emitter.emit_event(event_type, event_data=event_data)
        finally:
            emitter.close()

    def _publish_stream_event_legacy(
        self, ctx: wf.WorkflowActivityContext, payload: Dict[str, Any]
    ) -> None:
        """Emit a one-off stream event (orchestration decision, turn pause, etc.).

        Takes a ``StreamChunkType`` value and an optional ``event_data`` /
        ``phase`` and publishes the envelope through the session's configured
        listener. Activity so replay semantics remain clean: on workflow
        replay the cached activity result ensures we don't double-emit.
        """
        instance_id = payload.get("instance_id")
        event_type_raw = payload.get("event_type")
        event_data = payload.get("event_data")
        phase = payload.get("phase")
        turn = int(payload.get("turn", 0))
        if not instance_id or not event_type_raw:
            return
        try:
            event_type = StreamChunkType(event_type_raw)
        except ValueError:
            logger.warning("Unknown stream event type: %s", event_type_raw)
            return
        try:
            entry = self._infra.get_state(instance_id)
        except Exception:  # noqa: BLE001
            logger.exception(
                "publish_stream_event: load state failed for %s", instance_id
            )
            return
        stream_ctx = getattr(entry, "stream_context", None) if entry else None
        if not stream_ctx:
            return

        # Persist/clear outstanding ask_user prompts in durable state so a client
        # reconnecting after a restart can recover them: the USER_INPUT_REQUESTED
        # chunk is a cached activity that won't re-fire on replay, and pub/sub
        # doesn't retain. Keyed by request_id; cleared on answer or timeout (both
        # of which ask_user routes back through this same activity).
        if entry is not None and hasattr(entry, "pending_inputs"):
            data = event_data or {}
            req_id = data.get("request_id")
            if req_id:
                self._save_pending_input(instance_id, entry, event_type_raw, data)

        emitter = self._build_stream_emitter(
            stream_ctx=stream_ctx,
            instance_id=instance_id,
            turn=turn,
            phase=phase,
        )
        if emitter is None:
            return
        try:
            # Bump sequence, emit a standalone event.
            emitter.emit_event(event_type, event_data=event_data)
        finally:
            emitter.close()

    def _save_pending_input(
        self,
        instance_id: str,
        entry: Any,
        event_type_raw: str,
        data: Dict[str, Any],
    ) -> None:
        """Record or clear one ask_user prompt in ``entry.pending_inputs``.

        ask_user schedules ``publish_stream_event`` without a retry policy, and
        the chunk it emits must still go out, so a save conflict is handled
        here: the change is re-applied once to a freshly read entry. If that
        save conflicts too, the bookkeeping is skipped with a warning rather
        than overwriting the newer state or failing the activity.
        """
        req_id = data["request_id"]
        for attempt in (1, 2):
            if event_type_raw == "user_input_requested":
                entry.pending_inputs[req_id] = dict(data)
            elif event_type_raw in ("user_input_received", "user_input_timed_out"):
                if entry.pending_inputs.pop(req_id, None) is None:
                    return
            else:
                return
            try:
                self.save_state(instance_id, entry=entry)
                return
            except WorkflowStateConflictError:
                if attempt == 2:
                    logger.warning(
                        "publish_stream_event: pending input %s for %s not "
                        "persisted after repeated state conflicts",
                        req_id,
                        instance_id,
                    )
                    return
            try:
                entry = self._infra.get_state(instance_id)
            except Exception:  # noqa: BLE001
                logger.exception(
                    "publish_stream_event: reload state failed for %s", instance_id
                )
                return

    def _publish_session_complete(
        self,
        *,
        stream_ctx: Dict[str, Any],
        instance_id: str,
        final_message: Optional[Dict[str, Any]],
    ) -> None:
        """Emit a terminal ``SESSION_COMPLETE`` chunk from the root instance."""

        emitter = self._build_stream_emitter(
            stream_ctx=stream_ctx,
            instance_id=instance_id,
            turn=0,
            phase=None,
        )
        if emitter is None:
            return
        try:
            payload: Dict[str, Any] = {"event_data": {"status": "completed"}}
            include_complete = bool(stream_ctx.get("include_complete_message", False))
            if include_complete and final_message is not None:
                payload["complete_message"] = final_message
            emitter.emit_event(StreamChunkType.SESSION_COMPLETE, **payload)
        finally:
            emitter.close()

    # ------------------------------------------------------------------
    # Agent-as-tool: registry discovery activity
    # ------------------------------------------------------------------

    def load_tools(self, ctx: wf.WorkflowActivityContext) -> List[str]:
        """
        Discover all agents in the shared registry and register each as an
        ``AgentWorkflowTool`` in this agent's tool executor.

        Any agent registered in the same registry is automatically treated as a
        callable tool — no opt-in flag required.  Orchestrators are excluded
        since they coordinate rather than execute tasks.

        The activity is idempotent: agents already present in the tool executor
        are skipped.  It is called at the start of every ``agent_workflow``
        invocation so that newly-registered agents are visible without restarting.

        Returns:
            List of agent names that were newly registered during this call.
        """
        # orchestrators dispatch via strategy, not tool_executor
        if self.orchestrator:
            return []
        if not self.registry:
            return []

        agents_metadata = self._infra.get_agents_metadata(
            exclude_self=True, exclude_orchestrator=True
        )
        registered: List[str] = []

        for name, meta in agents_metadata.items():
            # Normalize name for lookup: AgentTool strips spec-illegal chars at registration
            sanitized_name = sanitize_openai_tool_name(name)
            if not self.tool_executor.get_tool(sanitized_name):
                # Defensive check: ensure meta is a dict
                # This should not happen if get_agents_metadata validation works correctly,
                # but we keep this as a safety check.
                if meta is None or not isinstance(meta, dict):
                    logger.error(
                        "Skipping agent %s: metadata is None or not a dict. "
                        "This indicates a bug in get_agents_metadata or corrupted registry data.",
                        name,
                    )
                    continue

                agent_meta = meta.get("agent")
                # Defensive check: ensure agent_meta is a dict
                # This should not happen if get_agents_metadata validation works correctly,
                # but we keep this as a safety check.
                if agent_meta is None or not isinstance(agent_meta, dict):
                    logger.error(
                        "Skipping agent %s: agent metadata is None or not a dict. "
                        "This indicates a bug in get_agents_metadata or corrupted registry data.",
                        name,
                    )
                    continue

                framework = agent_meta.get("framework")

                # Prefer the canonical workflow name published by the sub-agent
                # in its registry metadata. When present, it is the literal
                # name the target agent registered with its Dapr runtime, so
                # dispatch does not depend on sanitization agreement across
                # processes. Falls back to framework + name construction.
                workflow_name = None
                metadata_dict = agent_meta.get("metadata")
                if isinstance(metadata_dict, dict):
                    candidate = metadata_dict.get("workflow_name")
                    if isinstance(candidate, str) and candidate:
                        workflow_name = candidate

                tool = agent_to_tool(
                    name,
                    description=(
                        f"{agent_meta.get('role', '')}. "
                        f"Goal: {agent_meta.get('goal', '')}"
                    ),
                    target_app_id=agent_meta.get("appid"),
                    framework=framework,
                    workflow_name=workflow_name,
                )
                self.tool_executor.register_tool(tool)
                registered.append(name)
                logger.debug(
                    "Auto-registered registry agent as tool: %s (framework=%s)",
                    name,
                    framework,
                )

        if registered:
            logger.info(
                "Agent %s: loaded %d agent tool(s): %s",
                self.name,
                len(registered),
                registered,
            )
            if self.execution.tool_choice is None:
                self.execution.tool_choice = AGENT_DEFAULT_TOOL_CHOICE

        return registered

    # ------------------------------------------------------------------
    # Orchestrator Activities
    # ------------------------------------------------------------------

    def get_team_members(self, ctx: wf.WorkflowActivityContext) -> Dict[str, Any]:
        """
        Return available agents metadata and formatted string.

        Args:
            ctx: The Dapr Workflow context.

        Returns:
            Dict with 'metadata' (dict) and 'formatted' (str) keys.
        """
        agents_metadata = self.get_agents_metadata(
            exclude_self=True, exclude_orchestrator=True, team=self.effective_team
        )
        if not agents_metadata:
            return {
                "metadata": {},
                "formatted": "No available agents to assign tasks.",
            }
        lines = []
        for name, meta in agents_metadata.items():
            # Defensive check: ensure meta is a dict
            # This should not happen if get_agents_metadata validation works correctly,
            # but we keep this as a safety check.
            if meta is None or not isinstance(meta, dict):
                logger.error(
                    "Skipping agent %s in team members: metadata is None or not a dict. "
                    "This indicates a bug in get_agents_metadata or corrupted registry data.",
                    name,
                )
                continue

            agent_meta = meta.get("agent")
            # Defensive check: ensure agent_meta is a dict
            # This should not happen if get_agents_metadata validation works correctly,
            # but we keep this as a safety check.
            if agent_meta is None or not isinstance(agent_meta, dict):
                logger.error(
                    "Skipping agent %s in team members: agent metadata is None or not a dict. "
                    "This indicates a bug in get_agents_metadata or corrupted registry data.",
                    name,
                )
                continue

            role = agent_meta.get("role", "Unknown role")
            goal = agent_meta.get("goal", "Unknown")
            lines.append(f"- {name}: {role} (Goal: {goal})")
        return {
            "metadata": agents_metadata,
            "formatted": "\n".join(lines),
        }

    def validate_step(
        self, ctx: wf.WorkflowActivityContext, payload: Dict[str, Any]
    ) -> bool:
        """Return True if (step, substep) exists in the plan."""
        step = payload["step"]
        substep = payload.get("substep")
        plan = payload["plan"]
        ok = bool(find_step_in_plan(plan, step, substep))
        if not ok:
            logger.error(
                "Step %s/%s not in plan for instance %s",
                step,
                substep,
                payload.get("instance_id"),
            )
        return ok

    def evaluate_progress(
        self, ctx: wf.WorkflowActivityContext, payload: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """
        Parse progress information from assistant content.

        Args:
            payload: Dict with 'content', 'instance_id', and 'plan_objects'.
        Returns:
            Parsed progress dict or None if not found.
        """

        content = payload["content"]
        plan_objects = list(payload["plan_objects"])
        instance_id = payload["instance_id"]

        if hasattr(content, "choices") and content.choices:
            data = content.choices[0].message.content
            progress = ProgressCheckOutput(**json.loads(data))
        elif isinstance(content, ProgressCheckOutput):
            progress = content
        else:
            try:
                data = json.loads(content) if isinstance(content, str) else content
                progress = ProgressCheckOutput(**data)
            except (json.JSONDecodeError, TypeError, ValueError) as e:
                logger.error(
                    f"Failed to parse progress check output: {e}. Content: {content}"
                )
                raise AgentError(f"Invalid progress check format: {e}")

        status_updates = [
            (u.model_dump() if hasattr(u, "model_dump") else u)
            for u in (progress.plan_status_update or [])
        ]
        plan_updates = [
            (u.model_dump() if hasattr(u, "model_dump") else u)
            for u in (progress.plan_restructure or [])
        ]

        async def _update_plan() -> List[Dict[str, Any]]:
            if status_updates or plan_updates:
                updated_plan = await self.update_plan_internal(
                    instance_id=instance_id,
                    plan=plan_objects,
                    status_updates=status_updates,
                    plan_updates=plan_updates,
                )
            else:
                updated_plan = plan_objects
            return updated_plan

        return {
            "plan": self._run_asyncio_task(_update_plan()),
            "verdict": progress.verdict,
            "status_updates": status_updates,
            "plan_updates": plan_updates,
            "status": "success",
        }

    def save_plan(
        self, ctx: wf.WorkflowActivityContext, payload: Dict[str, Any]
    ) -> None:
        """
        Save the plan to long-term memory as an assistant message.

        Args:
            payload: Dict with 'instance_id', 'plan_message', and 'time'.
        """
        if "history_len" not in payload:  # scheduled by a run on the old path
            return self._save_plan_legacy(ctx, payload)
        instance_id = payload.get("instance_id")
        plan_message = payload.get("plan_message")
        self.memory.add_message(
            AssistantMessage(
                content=plan_message.get("content", ""), name=plan_message.get("name")
            ),
            instance_id,
        )
        logger.info(f"Saved plan to memory for instance {instance_id}")

    def _save_plan_legacy(
        self, ctx: wf.WorkflowActivityContext, payload: Dict[str, Any]
    ) -> None:
        """
        Save the plan as an assistant message to the workflow state.

        Args:
            payload: Dict with 'instance_id', 'plan_message', and 'time'.
        """

        instance_id = payload.get("instance_id")
        if self.state_store:
            self._infra.load_state(instance_id)

        plan_message = payload.get("plan_message")

        try:
            entry = self._infra.get_state(instance_id)
        except Exception:
            logger.exception(
                f"Failed to get workflow state for instance_id: {instance_id}"
            )
            raise

        if entry is not None and hasattr(entry, "messages"):
            plan_message_model = (
                self._message_coercer(plan_message)
                if getattr(self, "_message_coercer", None)
                else self._message_dict_to_message_model(plan_message)
            )
            entry.messages.append(plan_message_model)
            if hasattr(entry, "last_message"):
                entry.last_message = plan_message_model

        # Also add to memory
        self.memory.add_message(
            AssistantMessage(
                content=plan_message.get("content", ""), name=plan_message.get("name")
            ),
            instance_id,
        )

        self.save_state(instance_id, entry=entry)
        logger.info(f"Saved plan to memory for instance {instance_id}")

    # human-in-the-loop control API
    def raise_approval_event(
        self,
        instance_id: str,
        approval_request_id: str,
        approved: bool,
        reason: Optional[str] = None,
        approver_token: Optional[str] = None,
    ) -> None:
        """
        Send a human approval decision back to a workflow that is waiting for it.

        External approval services — a Slack bot, a web dashboard, a CLI script —
        call this method after a human reviews the ApprovalRequiredEvent they
        received. The workflow resumes immediately after the event is delivered.

        Args:
            instance_id: Workflow instance ID from the ApprovalRequiredEvent.
            approval_request_id: Unique request ID from the ApprovalRequiredEvent.
            approved: True to allow the tool to run, False to block it.
            reason: Optional human-provided explanation for the decision.
            approver_token: Optional raw JWT from the approving user, which may be
                required by downstream HITL plugins when the originating approval
                declared approver scopes or subjects. Passed through opaquely — the
                plugin verifies it before honoring approved=True. Treated as
                sensitive and never logged here.

        Raises:
            Exception: If the Dapr workflow client cannot deliver the event.
        """
        event_name = f"approval_response_{approval_request_id}"
        response = ApprovalResponseEvent(
            approval_request_id=approval_request_id,
            approved=approved,
            reason=reason,
            approver_token=approver_token,
        )

        wf_client = self._wf_client

        # Guard against late responses: Dapr silently drops events on finished workflows, leaving the human with no feedback. Fail explicitly instead.
        _TERMINAL = {
            wf.WorkflowStatus.COMPLETED,
            wf.WorkflowStatus.FAILED,
            wf.WorkflowStatus.TERMINATED,
        }
        state = wf_client.get_workflow_state(instance_id, fetch_payloads=False)
        if state is None or state.runtime_status in _TERMINAL:
            status_label = state.runtime_status.name if state else "NOT_FOUND"
            raise RuntimeError(
                f"Workflow '{instance_id}' is no longer waiting for approval "
                f"(status: {status_label}). The approval request has already expired or "
                f"the workflow has finished — your response was not delivered."
            )

        wf_client.raise_workflow_event(
            instance_id=instance_id,
            event_name=event_name,
            data=response.model_dump(mode="json"),
        )

        self._pending_approvals.pop(approval_request_id, None)
        self._persist_pending_approvals()

        logger.info(
            f"Raised approval event '{event_name}' for instance {instance_id}: {'approved' if approved else 'not approved'}"
        )

    def list_pending_approvals(self) -> List[Dict[str, Any]]:
        """
        Return all approval requests currently waiting for a human decision.

        Used by GET /hitl/approvals when the agent is served over HTTP. The list
        is populated by publish_approval_request and cleared by raise_approval_event.
        On startup, _restore_pending_approvals reloads this from Dapr State Store
        (when a state store is configured) and drops entries whose workflow is no
        longer running, so pending approvals survive process crashes.
        """
        return list(self._pending_approvals.values())

    # ------------------------------------------------------------------
    # Runtime control
    # ------------------------------------------------------------------
    def start(
        self,
        runtime: Optional[wf.WorkflowRuntime] = None,
        *,
        auto_register: bool = True,
    ) -> None:
        """
        Start the workflow runtime and register this agent's components.

        Behavior:
        • If a runtime is provided, attach to it (we still consider it not owned).
        • Register workflows once (if not already).
        • Always attempt to start the runtime; treat start() as idempotent:
            - If it's already running, swallow/log the exception and continue.
        • We only call shutdown() later if we own the runtime.
        """
        if self._started:
            raise RuntimeError("Agent has already been started.")

        # Set up lifecycle-managed resources (e.g., configuration subscription)
        super().start()

        # Reload any pending approvals that were persisted before a crash.
        self._restore_pending_approvals()

        if runtime is not None:
            self._runtime = runtime
            self._runtime_owned = False
            self._registered = False
            logger.info(
                "Attached injected WorkflowRuntime (owned=%s).", self._runtime_owned
            )

        if auto_register and not self._registered:
            self.register_workflows(self._runtime)
            self._registered = True
            logger.info(
                "Registered workflows/activities on WorkflowRuntime for agent '%s'.",
                self.name,
            )

        # Always try to start; treat as idempotent.
        try:
            self._runtime.start()
            logger.info(
                "WorkflowRuntime started for agent '%s' (owned=%s).",
                self.name,
                self._runtime_owned,
            )
        except Exception as exc:  # noqa: BLE001
            # Most common benign case: runtime already running
            logger.warning(
                "WorkflowRuntime.start() raised for agent '%s' (likely already running): %s",
                self.name,
                exc,
                exc_info=True,
            )

        self._started = True

    def stop(self) -> None:
        """Stop the workflow runtime if it is owned by this instance."""
        if not self._started:
            return

        super().stop()

        if self._runtime_owned:
            try:
                self._runtime.shutdown()
            except Exception:  # noqa: BLE001
                logger.debug(
                    "Error while shutting down workflow runtime", exc_info=True
                )

        self._started = False

    async def connect_mcpservers(self) -> None:
        """Auto-connect to all MCPServer resources discovered from the sidecar.

        This is called automatically by :class:`AgentRunner` before
        ``agent.start()``.  It uses the SDK's :class:`DaprMCPClient` to
        discover tools, then converts each :class:`MCPToolDef` into a
        :class:`WorkflowContextInjectedTool` and registers it.

        The method is idempotent — calling it multiple times is safe.
        """
        if self._mcp_tools_connected:
            return
        if not self._mcp_config.enabled:
            logger.debug("MCP auto-discovery disabled via AgentMCPConfig.")
            self._mcp_tools_connected = True
            return

        server_names: List[str] = getattr(self, "_discovered_mcpserver_names", [])
        if not server_names:
            logger.debug("No MCPServer resources discovered from sidecar metadata.")
            self._mcp_tools_connected = True
            return

        from dapr.ext.workflow.aio import DaprMCPClient

        client = DaprMCPClient(
            timeout_in_seconds=self._mcp_config.timeout_in_seconds,
            allowed_tools=self._mcp_config.allowed_tools,
        )

        for name in server_names:
            try:
                await client.connect(name)
            except Exception as exc:
                logger.exception(
                    "Failed to connect to MCPServer '%s': %s",
                    name,
                    exc,
                )
                raise AgentError(
                    f"Failed to connect to MCPServer '{name}': {exc}"
                ) from exc

        tools = [mcp_tool_def_to_workflow_tool(td) for td in client.get_all_tools()]
        for tool in tools:
            # MCP auto-discovery may run more than once (e.g., a restart that
            # re-bootstraps the agent). Skip re-registering tools whose names
            # are already present so the call stays idempotent without masking
            # genuine collisions elsewhere in the codebase.
            if self.tool_executor.get_tool(tool.name) is None:
                self.tool_executor.register_tool(tool)

        if tools and self.execution.tool_choice is None:
            self.execution.tool_choice = "auto"

        self._mcp_tools_connected = True

        connected = client.get_connected_servers()
        if tools:
            logger.debug(
                "MCP auto-discovery: connected to %d MCPServer(s), %d tool(s) loaded.",
                len(connected),
                len(tools),
            )
        else:
            logger.warning(
                "MCP auto-discovery: connected to %d MCPServer(s) but 0 tools loaded "
                "(servers may have no tools or allowed_tools filtered all out).",
                len(connected),
            )

    def register(self, runtime: wf.WorkflowRuntime) -> None:
        """
        Register workflows and activities on a provided runtime.

        Args:
            runtime: An externally-managed workflow runtime to register with.
        """
        self._runtime = runtime
        self._runtime_owned = False
        self.register_workflows(runtime)
        self._registered = True

    @staticmethod
    def _named(func: Any, name: str) -> Any:
        """
        Wrap a callable so the Dapr runtime registers it under ``name``
        instead of the method's ``__name__``.  Used for workflows to give
        each agent a unique registration name (EX: ``dapr.agents.frodo.workflow``).
        """

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            return func(*args, **kwargs)

        wrapper.__name__ = name
        return wrapper

    def _register_versions(
        self,
        runtime: wf.WorkflowRuntime,
        name: str,
        versions: Sequence[Tuple[str, Callable[..., Any]]],
    ) -> None:
        """
        Register every version of one workflow under ``name``.

        ``versions`` lists ``(version_name, method)`` pairs, oldest first. New
        instances run the last one, and so do instances started before
        versioning; any other instance keeps the version it started on. See
        "Changing workflow code" in ``docs/development/README.md``.
        """
        for i, (version, method) in enumerate(versions):
            runtime.register_versioned_workflow(
                self._named(method, name),
                name=name,
                version_name=version,
                is_latest=i == len(versions) - 1,
            )

    def _activity_name(self, method: Union[str, Callable[..., Any]]) -> str:
        """
        Return the agent-scoped registered name of an activity.

        Accepts either a method-name string or a bound method reference;
        bound methods are preferred at call sites because static-analysis
        renames follow the reference automatically — passing
        ``self.call_llm`` keeps building ``…<sanitized>.call_llm`` even if
        the method is renamed.

        Activities are registered under
        ``{DAPR_AGENTS_NAMESPACE}.<sanitized_agent_name>.<method>`` so that
        multiple agents sharing a ``WorkflowRuntime`` (e.g. development or
        test setups where agents are co-located) do not clobber each
        other's bindings. Dapr's ``register_activity`` is last-write-wins
        by name: without this scoping, the second agent's ``run_tool``
        would silently replace the first's, and cross-agent activity
        calls would execute against the wrong ``self``.
        """
        method_name = method if isinstance(method, str) else method.__name__
        return f"{DAPR_AGENTS_NAMESPACE}.{sanitize_openai_tool_name(self.name)}.{method_name}"

    # The three groupings below identify which methods get registered as
    # activities for each orchestration shape. Using bound-method references
    # (rather than name strings) lets renames flow through automatically and
    # keeps registration / call-site / activity-name builders all reading
    # from the same source of truth.
    def _standard_activities(self) -> tuple[Callable[..., Any], ...]:
        """Activities every DurableAgent registers for the standard loop."""
        return (
            self.record_initial_entry,
            self.record_broadcast,
            self.call_llm,
            self.run_executor,
            self.run_tool,
            self.save_tool_results,
            self.publish_approval_request,
            self.broadcast_to_team,
            self.summarize,
            self.finalize_workflow,
            self.publish_stream_event,
            self.get_team_members,
            self.load_tools,
        )

    def _agent_orchestration_activities(self) -> tuple[Callable[..., Any], ...]:
        """Extra activities for plan-based (LLM-driven) orchestration."""
        return (self.validate_step, self.evaluate_progress, self.save_plan)

    def _static_orchestration_activities(self) -> tuple[Callable[..., Any], ...]:
        """Extra activities for round-robin / random orchestration."""
        return (
            self.initialize_orchestration,
            self.select_next_task,
            self.handle_response,
            self.check_completion,
            self.finalize_orchestration,
        )

    def register_workflows(self, runtime: wf.WorkflowRuntime) -> None:
        """
        Register workflows/activities for this agent.

        Every registration is agent-scoped so multiple agents sharing a
        ``WorkflowRuntime`` don't clobber each other (Dapr's
        ``register_activity`` is last-write-wins by name; unscoped
        registration would let a second agent silently replace the first).
        The exact names come from per-purpose helpers and differ slightly:

        - Workflows (``agent_workflow_name``, ``broadcast_workflow_name``,
          ``orchestration_workflow_id``) use
          ``dapr.<framework>.<sanitized_name>.<kind>`` where ``<kind>`` is
          ``workflow`` / ``broadcast`` / ``orchestration``. ``<framework>``
          defaults to ``agents`` but can be overridden per agent via the
          registry.
        - Activities (``_activity_name``) always use the fixed prefix
          ``dapr.agents.<sanitized_name>.<method>``.

        ``AgentRunner`` discovers the registered names via the
        ``agent_workflow_name`` / ``broadcast_workflow_name`` properties and
        passes them as strings to ``schedule_new_workflow`` — no wrapper
        bookkeeping is needed here. The broadcast workflow (``*.broadcast``)
        is registered only when a broadcast/pubsub topic is configured
        (i.e., when ``broadcast_topic_name`` is set), so callers should use
        ``broadcast_workflow_name`` only in that case.

        Args:
            runtime: The Dapr workflow runtime to register with.
        """
        runtime_version = getattr(self, "_dapr_runtime_version", None)
        if isinstance(runtime_version, str) and not is_version_supported(
            runtime_version, ">=1.17.0"
        ):
            raise DaprRuntimeVersionNotSupportedError(
                f"DurableAgent needs Dapr runtime 1.17 or later, the sidecar runs "
                f"{runtime_version}. Workflow patches and history reads need 1.17."
            )
        # Primary entry point — unique per agent
        self._register_versions(
            runtime, self.agent_workflow_name, (("v1", self.agent_workflow),)
        )
        if self.broadcast_topic_name:
            self._register_versions(
                runtime, self.broadcast_workflow_name, (("v1", self.on_broadcast),)
            )

        # Standard agent activities, all scoped per agent
        for activity in self._standard_activities():
            runtime.register_activity(
                self._named(activity, self._activity_name(activity))
            )

        # Internal orchestration workflow and activities
        if self._orchestration_strategy:
            self._register_versions(
                runtime,
                orchestration_workflow_id(self.name, infra=self._infra),
                (("v1", self.orchestration_workflow),),
            )

            extras = (
                self._agent_orchestration_activities()
                if isinstance(self._orchestration_strategy, AgentOrchestrationStrategy)
                else self._static_orchestration_activities()
            )
            for activity in extras:
                runtime.register_activity(
                    self._named(activity, self._activity_name(activity))
                )
