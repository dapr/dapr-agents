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

import copy
import functools
import logging
import os
import re
from enum import StrEnum
from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    Dict,
    Final,
    List,
    MutableMapping,
    Optional,
    Sequence,
    Type,
    TypeVar,
    Union,
)
import warnings

from pydantic import BaseModel, Field

from dapr_agents.agents.utils._headers import parse_header_string
from dapr_agents.utils import _config as config_utils
from dapr_agents.utils.models import _merge_models
from dapr_agents.types.agent import ToolChoice, ToolExecutionMode, OrchestrationMode
from dapr_agents.agents.constants import (
    AGENT_DEFAULT_MAX_ITERATIONS,
    AGENT_DEFAULT_TOOL_CHOICE,
    AGENT_DEFAULT_TOOL_EXECUTION_MODE,
    MIN_TOOL_RESULT_CHARS,
)
from dapr_agents.agents.schemas import (
    AgentWorkflowEntry,
    AgentWorkflowMessage,
)

from dapr_agents.memory import ConversationListMemory, MemoryBase
from dapr_agents.storage.daprstores.stateservice import StateStoreService

_JINJA_PLACEHOLDER_PATTERN = re.compile(r"(?<!\{)\{\s*(\w+)\s*\}(?!\})")

# JSON Schema export constants
_JSON_SCHEMA_KEY = "$schema"
_JSON_SCHEMA_DRAFT_URL = "https://json-schema.org/draft/2020-12/schema"
_JSON_SCHEMA_VERSION_KEY = "version"


class _LegacyConfigFieldDescriptor(config_utils.ConfigFieldDescriptor):
    """Compatibility wrapper preserving the former positional ``ConfigFieldDescriptor``.

    Retained temporarily for backward compatibility and will be removed in a future release.

    Attributes:
        target_type: Expected Python type for the coerced value.
        setter: Callable ``(obj, value) -> None`` that applies the value.
        sensitive: If ``True``, redact the value in log output.
        validator: Optional callable that validates or transforms the coerced value.
        rebuilds_prompt: If ``True``, rebuild the prompt after an update.
        triggers_otel_reload: If ``True``, reload OpenTelemetry after an update.
    """

    def __init__(
        self,
        target_type: type,
        setter: Callable[..., None],
        sensitive: bool = False,
        validator: Optional[Callable[..., Any]] = None,
        rebuilds_prompt: bool = False,
        triggers_otel_reload: bool = False,
    ) -> None:
        super().__init__(
            target_type=target_type,
            setter=setter,
            validator=validator,
            sensitive=sensitive,
            rebuilds_prompt=rebuilds_prompt,
            triggers_otel_reload=triggers_otel_reload,
        )


def _ensure_jinja_placeholders(text: str) -> str:
    return _JINJA_PLACEHOLDER_PATTERN.sub(r"{{\1}}", text)


def _empty_headers() -> Dict[str, str]:
    return {}


# Type hooks for state customization
EntryFactory = Callable[..., Any]
MessageCoercer = Callable[[Dict[str, Any]], Any]
EntryContainerGetter = Callable[[BaseModel], Optional[MutableMapping[str, Any]]]

T = TypeVar("T")

logger = logging.getLogger(__name__)


class _Unset:
    """Sentinel type for constructor arguments omitted by the caller."""

    __slots__ = ()


# Temporary sentinel used during instantiated config construction to track caller-omitted fields.
_UNSET: Final[_Unset] = _Unset()

_AGENT_EXECUTION_CONFIG_INSTANTIATION_TRACKED_FIELDS = (
    "max_iterations",
    "tool_choice",
    "tool_execution_mode",
    "orchestration_mode",
    "max_grpc_inbound_message_size_bytes",
)


def _resolve_unset(value: T | _Unset, default: T) -> T:
    if isinstance(value, _Unset):
        return default
    return value


@dataclass
class StateModelBundle:
    """
    Bundled state schema configuration for an agent/orchestrator type.

    With one-key-per-workflow, each state store key holds a single workflow
    entry (entry_model_cls). This bundle identifies that type and related hooks.

    Attributes:
        entry_model_cls: Pydantic model class for one workflow's state (per key).
        message_model_cls: Pydantic model class for workflow/system messages.
        entry_factory: Optional factory to create workflow entry instances.
        message_coercer: Optional function to transform message dicts.
    """

    entry_model_cls: Type[BaseModel]
    message_model_cls: Type[BaseModel]
    entry_factory: Optional[EntryFactory] = None
    message_coercer: Optional[MessageCoercer] = None


DEFAULT_AGENT_WORKFLOW_BUNDLE = StateModelBundle(
    entry_model_cls=AgentWorkflowEntry,
    message_model_cls=AgentWorkflowMessage,
)


@dataclass
class WorkflowGrpcOptions:
    """
    Optional overrides for Durable Task gRPC channel limits.

    Allows agents/orchestrators to lift the default ~4 MB message size
    ceiling when sending or receiving large payloads through the workflow
    runtime channel.
    """

    max_send_message_length: Optional[int] = None
    max_receive_message_length: Optional[int] = None
    keepalive_time_ms: Optional[int] = None
    keepalive_timeout_ms: Optional[int] = None

    def __post_init__(self) -> None:
        if (
            self.max_send_message_length is not None
            and self.max_send_message_length <= 0
        ):
            raise ValueError("max_send_message_length must be greater than 0")
        if (
            self.max_receive_message_length is not None
            and self.max_receive_message_length <= 0
        ):
            raise ValueError("max_receive_message_length must be greater than 0")
        if self.keepalive_time_ms is not None and self.keepalive_time_ms <= 0:
            raise ValueError("keepalive_time_ms must be greater than 0")
        if self.keepalive_timeout_ms is not None and self.keepalive_timeout_ms <= 0:
            raise ValueError("keepalive_timeout_ms must be greater than 0")


@dataclass(frozen=True)
class RegistryIndexRetryConfig:
    """
    Retry/backoff policy for mutating the shared team-registry ``_index`` document.

    The index is a single document that every agent on a team contends on when it
    registers or deregisters (acutely so during a coordinated shutdown, where a
    whole team writes at once). Under that N-way optimistic-concurrency contention a
    single mutation can need many more attempts than an ordinary per-key state save,
    which is why this policy is intentionally separate from ``max_etag_attempts``
    (that knob governs single-writer workflow-state saves and is clamped low). A
    mutation is bounded by *both* an attempt count and a wall-clock timeout so it can
    never overrun the caller's shutdown grace period, and uses full-jitter
    exponential backoff to de-correlate concurrent writers so the team converges.

    Field names mirror :class:`WorkflowRetryPolicy` for consistency across the
    package's retry configuration.

    .. warning::
        **Alpha.** These fields are user-facing but not yet stable; the names may
        change in a future 0.x release.

    Attributes:
        max_attempts: Maximum optimistic-concurrency attempts before giving up.
        initial_backoff_seconds: Initial ceiling for the full-jitter backoff delay.
        max_backoff_seconds: Maximum ceiling for the full-jitter backoff delay.
        retry_timeout: Wall-clock budget in seconds across all attempts, including
            backoff.
    """

    max_attempts: int = 50
    initial_backoff_seconds: float = 0.05
    max_backoff_seconds: float = 1.0
    retry_timeout: float = 10.0

    def __post_init__(self) -> None:
        if self.max_attempts <= 0:
            raise ValueError("max_attempts must be greater than 0")
        if self.initial_backoff_seconds <= 0:
            raise ValueError("initial_backoff_seconds must be greater than 0")
        if self.max_backoff_seconds <= 0:
            raise ValueError("max_backoff_seconds must be greater than 0")
        if self.retry_timeout <= 0:
            raise ValueError("retry_timeout must be greater than 0")


@dataclass
class AgentStateConfig:
    """
    State persistence configuration.

    Schema is auto-selected by agent/orchestrator type. Supply storage details
    and optional hooks; the framework injects the appropriate schema bundle.

    Examples:
        # Schema auto-selected by agent type
        config = AgentStateConfig(store=StateStoreService(...))
        agent = DurableAgent(state=config, ...)  # → AgentWorkflowState
        orch = DurableAgent(state=config, orchestration_mode='agent', ...)  # → LLMWorkflowState

        # With custom hooks
        config = AgentStateConfig(
            store=StateStoreService(...),
            entry_factory=custom_factory,
        )
    """

    store: "StateStoreService"
    default_state: Optional[Dict[str, Any] | BaseModel] = None
    state_key_prefix: Optional[str] = None

    # Hook overrides (optional - bundle provides defaults)
    entry_factory: Optional[EntryFactory] = None
    message_coercer: Optional[MessageCoercer] = None

    # Internal: schema bundle (injected by agent/orchestrator class)
    _state_model_bundle: Optional[StateModelBundle] = field(
        default=None, init=False, repr=False
    )

    def ensure_bundle(self, bundle: StateModelBundle) -> None:
        """
        Inject schema bundle (called by agent/orchestrator).

        Args:
            bundle: Schema bundle to use.

        Raises:
            RuntimeError: If different bundle already injected.
        """
        if self._state_model_bundle is not None:
            # Already set - verify it matches
            if (
                self._state_model_bundle.entry_model_cls != bundle.entry_model_cls
                or self._state_model_bundle.message_model_cls
                != bundle.message_model_cls
            ):
                raise RuntimeError(
                    f"State config already wired with "
                    f"{self._state_model_bundle.entry_model_cls.__name__} schema. "
                    f"Cannot inject {bundle.entry_model_cls.__name__} schema."
                )
            return  # Same bundle, no-op

        # Merge user hooks with bundle defaults
        self._state_model_bundle = StateModelBundle(
            entry_model_cls=bundle.entry_model_cls,
            message_model_cls=bundle.message_model_cls,
            entry_factory=self.entry_factory or bundle.entry_factory,
            message_coercer=self.message_coercer or bundle.message_coercer,
        )

    def get_state_model_bundle(self) -> StateModelBundle:
        """
        Get injected schema bundle.

        Returns:
            StateModelBundle with schema classes and hooks.

        Raises:
            RuntimeError: If bundle not injected yet.
        """
        if self._state_model_bundle is None:
            raise RuntimeError(
                "State config bundle not initialized. "
                "This should be injected by the agent/orchestrator class."
            )
        return self._state_model_bundle


# ---------------------------------------------------------------------------
# Built-in config validators for agents
# ---------------------------------------------------------------------------


def _validate_integral(v: Any) -> Any:
    """Reject non-integral values with fractional parts."""
    config_utils.coerce_integral(v)  # validate only
    return v


def _validate_positive_int(v: int) -> int:
    """Ensure an integer is at least 1."""
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError(f"Value must be an integer, got {v!r}")
    if v < 1:
        raise ValueError(f"Value must be at least 1, got {v}")
    return v


def _validate_max_tool_result_chars(v: int) -> int:
    """Ensure a shortened tool result has room for more than its marker."""
    if v < MIN_TOOL_RESULT_CHARS:
        raise ValueError(f"Value must be at least {MIN_TOOL_RESULT_CHARS}, got {v}")
    return v


def _validate_tool_execution_mode(v: str) -> ToolExecutionMode:
    """Validate that the tool execution mode is a known ``ToolExecutionMode`` value."""
    try:
        return ToolExecutionMode(v.lower())
    except (ValueError, KeyError):
        raise ValueError(
            f"Unknown tool execution mode '{v}'. "
            f"Valid options: {sorted([e.value for e in ToolExecutionMode])}"
        )


def _validate_orchestration_mode(v: str) -> OrchestrationMode:
    """Validate that the orchestration mode is a known ``OrchestrationMode`` value."""
    try:
        return OrchestrationMode(v.lower())
    except (ValueError, KeyError):
        raise ValueError(
            f"Unknown orchestration mode '{v}'. "
            f"Valid options: {sorted([e.value for e in OrchestrationMode])}"
        )


def validate_non_empty_string(v: str) -> str:
    """Reject empty or whitespace-only strings."""
    if not v or not v.strip():
        raise ValueError("Value must not be empty")
    return v.strip()


def validate_max_iterations(v: int) -> int:
    """Ensure max_iterations is a positive integer."""
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError(f"max_iterations must be an integer, got {v}")
    if v < 1:
        raise ValueError(f"max_iterations must be >= 1, got {v}")
    return v


def validate_tool_choice(v: str) -> str:
    """Warn if tool_choice is non-standard, but allow it. Reject empty and whitespace-only tool choices."""
    v = validate_non_empty_string(v)
    try:
        return ToolChoice(v.lower())
    except (ValueError, KeyError):
        logger.warning(
            f"Tool choice '{v}' not in standard set {sorted([e.value for e in ToolChoice])}; allowing anyway."
        )
        return v


def validate_otel_exporter_tracing(v: str) -> AgentTracingExporter:
    """Validate that the tracing exporter is a known ``AgentTracingExporter`` value."""
    try:
        return AgentTracingExporter(v.lower())
    except (ValueError, KeyError):
        raise ValueError(
            f"Unknown tracing exporter '{v}'. "
            f"Valid options: {sorted([e.value for e in AgentTracingExporter])}"
        )


def validate_otel_exporter_logging(v: str) -> AgentLoggingExporter:
    """Validate that the logging exporter is a known ``AgentLoggingExporter`` value."""
    try:
        return AgentLoggingExporter(v.lower())
    except (ValueError, KeyError):
        raise ValueError(
            f"Unknown logging exporter '{v}'. "
            f"Valid options: {sorted([e.value for e in AgentLoggingExporter])}"
        )


@dataclass
class RuntimeSubscriptionConfig:
    """Configuration for subscribing to a Dapr Configuration Store at runtime.

    Attributes:
        store_name: Name of the Dapr configuration store component.
        default_key: Fallback key used when ``keys`` is empty (defaults to agent name).
        keys: Optional list of keys to subscribe to.
        metadata: Optional metadata for the configuration subscription.
        on_config_change: Optional callback invoked after each successful config update.
            Receives the normalized key and coerced value.
    """

    store_name: str
    default_key: Optional[str] = None
    keys: List[str] = field(default_factory=list)
    metadata: Dict[str, str] = field(default_factory=dict)
    on_config_change: Optional[Callable[[str, Any], None]] = None


@dataclass
class AgentRegistryConfig:
    """Configuration for agent registry storage.

    Attributes:
        store: Dapr state store backing the team registry.
        team_name: Optional team override; falls back to the configured default.
        index_retry: Retry/backoff policy for mutating the shared team-index
            document under multi-agent contention (e.g. coordinated shutdown).
    """

    store: StateStoreService
    team_name: Optional[str] = None
    index_retry: RegistryIndexRetryConfig = field(
        default_factory=RegistryIndexRetryConfig
    )


@dataclass
class AgentMemoryConfig:
    """Configuration wrapper for agent memory selection.

    Attributes:
        store: Conversation memory backend.
        summarize_on_completion: When True (the default), every agent run ends
            with a ``summarize`` activity: one extra LLM call that sends the
            whole conversation plus the tool history and appends the resulting
            summary to ``store``. Set to False to skip that call while keeping
            memory configured, e.g. when nothing reads the summary back.
    """

    store: MemoryBase = field(default_factory=ConversationListMemory)
    summarize_on_completion: bool = True


@dataclass
class AgentPubSubConfig:
    """Declarative pub/sub configuration for durable agents.

    Attributes:
        pubsub_name: Name of the Dapr pub/sub component to use for all agent traffic.
        agent_topic: Primary topic for direct messages to the agent. Defaults to ``name``.
        broadcast_topic: Optional topic shared by a team for broadcast messages.
        stream_topic_prefix: Prefix for per-session streaming topics. The full topic
            name is ``<stream_topic_prefix>.<root_instance_id>``. All descendant agents
            in a session publish chunks to this topic; users subscribe once per session.
        control_topic_prefix: Prefix for per-session control topics carrying inbound
            ``UserInputResponse`` messages. The full topic is
            ``<control_topic_prefix>.<root_instance_id>``.
    """

    pubsub_name: str
    agent_topic: Optional[str] = None
    broadcast_topic: Optional[str] = None
    stream_topic_prefix: str = "agents.stream"
    control_topic_prefix: str = "agents.control"


@dataclass
class AgentMCPConfig:
    """Configuration for MCPServer auto-discovery and tool loading.

    When a ``DurableAgent`` is created, the framework queries the Dapr sidecar
    metadata API for loaded ``MCPServer`` resources and automatically connects
    to each one via the built-in ``dapr.internal.mcp.<server>.ListTools``
    workflow.

    Attributes:
        timeout_in_seconds: Per-server timeout when waiting for the
            ``ListTools`` workflow to complete.
        allowed_tools: Optional allow-list of tool names.  Only tools whose
            name appears in this set are loaded.  ``None`` loads all tools.
        enabled: Set to ``False`` to disable MCP auto-discovery entirely.
    """

    timeout_in_seconds: int = 30
    allowed_tools: Optional[set] = None
    enabled: bool = True


@dataclass
class PromptSection:
    """Reusable block for composing a structured system prompt."""

    title: str
    lines: List[str] = field(default_factory=list)

    def render(self, template_format: str) -> str:
        if not self.lines:
            return ""
        header = self.title.strip()
        body = "\n".join(f"- {line.strip()}" for line in self.lines if line.strip())
        section = f"{header}:\n{body}".strip()
        return (
            _ensure_jinja_placeholders(section)
            if template_format == "jinja2"
            else section
        )


@dataclass
class AgentProfileConfig:
    """
    High-level persona description for an agent.

    Mirrors common fields in OpenAI Agents SDK while remaining lightweight.
    """

    name: Optional[str] = None
    role: Optional[str] = None
    goal: Optional[str] = None
    instructions: List[str] = field(default_factory=list)
    style_guidelines: List[str] = field(default_factory=list)
    system_prompt: Optional[str] = None
    template_format: str = "jinja2"
    modules: Sequence[str] = field(default_factory=tuple)
    module_overrides: Dict[str, PromptSection] = field(default_factory=dict)


class BuiltinTool(StrEnum):
    """Framework-provided tools an agent can opt into via
    ``AgentExecutionConfig.builtin_tools``.

    Values are plain strings so configs stay YAML/JSON-serializable
    (``builtin_tools: ["ask_user"]``); referencing the enum member
    (``builtin_tools=[BuiltinTool.ASK_USER]``) additionally gives editor
    autocomplete and is validated at config time (see
    ``AgentExecutionConfig.__post_init__``). Each member must have a matching
    factory in ``dapr_agents.agents.durable.BUILTIN_TOOL_FACTORIES``.

    ASK_USER: Pauses the workflow to ask the human a question over the
        session's stream and resumes with their answer. Requires
        ``streaming=True`` and is skipped for orchestrators.

    The tools that look up shortened results are not listed here: setting
    ``AgentExecutionConfig.max_tool_result_chars`` adds them, because neither is
    of use without the other.
    """

    ASK_USER = "ask_user"


@dataclass
class AgentApprovalConfig:
    """
    Infrastructure configuration for human-in-the-loop approval.

    This tells the agent how to deliver ApprovalRequiredEvent messages when a
    hook returns RequireApproval. The gate for whether approval runs is the hook
    itself — if no hook returns RequireApproval, this config is never used.

    Delivery modes:
        - pubsub_name set: publishes the event to the configured Dapr pub/sub topic.
          Use this when the agent is running in subscribe() or serve() mode and a
          pub/sub component is available (e.g. a Slack bot or dashboard is listening).
        - pubsub_name None (default): no pub/sub publish. The event is held in memory
          and exposed via GET /hitl/approvals when the agent is running in serve() mode.
          For workflow-only agents, submit responses directly via the Dapr sidecar:
          POST <sidecar>/v1.0-beta1/workflows/dapr/{instance_id}/raiseEvent/approval_response_{id}

    Attributes:
        pubsub_name: Optional Dapr pub/sub component for outbound approval events.
            Set to None (default) to disable pub/sub delivery and use HTTP polling instead.
        topic: Topic name used when pubsub_name is set.
        default_timeout_seconds: Seconds to wait before auto-denying when a
            RequireApproval decision does not specify its own timeout_seconds.
    """

    pubsub_name: Optional[str] = None
    topic: str = "agent-approval-requests"
    # None means wait indefinitely — the workflow suspends until a human responds, with no automatic denial. Use a positive int (seconds) to auto-deny after that window elapses when approvers may be unavailable.
    default_timeout_seconds: Optional[int] = 300


@dataclass(init=False)
class AgentExecutionConfig:
    """
    Dials to configure the agent execution.

    Attributes:
        max_iterations: Cap on LLM/tool iterations per turn.
        max_approval_rounds: Cap on human-approval rounds in one executor
            run (see ``AgentExecutorBase.supports_tool_approval``). ``None``
            uses ``max_iterations``.
        tool_choice: Pass-through for provider ``tool_choice`` parameter.
        tool_execution_mode: Parallel vs. sequential execution of tool calls.
        orchestration_mode: Enable orchestrator strategy (agent/random/roundrobin).
        approval: Human-in-the-loop configuration for the agent.
        max_grpc_inbound_message_size_bytes: Optional gRPC inbound message size
            limit in bytes. When set, takes precedence over
            ``DAPR_GRPC_MAX_INBOUND_MESSAGE_SIZE_BYTES`` for this agent only —
            two agents in the same process can run with independent limits.
            The value is plumbed through a per-agent client factory shared by
            the agent's memory, state, registry, and LLM collaborators.
        streaming: Opt in to streaming responses. When False, non-streaming path is
            byte-for-byte unchanged. When True, the agent emits ``AgentStreamChunk``
            events through a ``StreamListener`` resolved from ``stream_listener``
            (or a mode default).

            Usage notes:

            * ``AgentRunner.run_stream(agent, ...)`` always enables streaming
              for that invocation regardless of this flag — the runner stamps
              the listener config into the payload metadata before scheduling.
              This flag only gates streaming for pub/sub-triggered agents
              (``.subscribe()`` / ``.serve()``'s non-streaming entry), and
              also gates registration of the built-in ``ask_user`` tool.
            * For pub/sub-triggered sessions with ``streaming=True``, the
              caller must stamp ``_stream_listener_config`` into
              ``TriggerAction._message_metadata`` at publish time; without
              it the agent skips streaming silently (not an error).
            * This flag alone does not produce a readable stream — always
              pair with a consumer via ``run_stream`` or by subscribing to
              the configured pub/sub topic.
        stream_listener: Optional listener override as a JSON-serializable config dict
            (``{"type": "pubsub" | "in_process" | "webhook" | "composite" | "custom",
            ...}``). See ``dapr_agents.streaming.listeners`` for accepted shapes. When
            ``None``, the runner/server picks a topology-safe default per mode.
        builtin_tools: Optional list of built-in tools to register. Each name must
            match a member of ``BuiltinTool``. Defaults to an empty list.
        max_tool_result_chars: Optional limit in characters on each tool result
            the LLM sees. A longer result is shortened to its start and end, and
            the agent gets two more tools, ``read_tool_result`` and
            ``search_tool_result``, to look up the rest in the run's workflow
            history. ``before_tool_call`` hooks also see these two tools. A
            lookup reads the whole history, so raise the limit in
            ``WorkflowGrpcOptions`` for runs whose history exceeds 4 MB. At
            least 1,000. With ``None`` (default) the LLM gets full results,
            unless those of one turn take more than about 2 MB together: then
            they are shortened and the rest can't be looked up. Neither can the
            rest of what a hook supplied with ``Skip``, a user answered to
            ``ask_user`` or a tool computed in its own workflow code. Not used by
            orchestrators and by agents with an ``executor``.
    """

    # TODO: add a forceFinalAnswer field in case max_iterations is near/reached. Or do we have a conclusion baked in by default? Do we want this to derive a conclusion by default?
    # TODO: add stop_at_tokens
    max_iterations: Optional[int] = AGENT_DEFAULT_MAX_ITERATIONS
    tool_choice: Optional[str] = AGENT_DEFAULT_TOOL_CHOICE
    tool_execution_mode: Optional[ToolExecutionMode] = AGENT_DEFAULT_TOOL_EXECUTION_MODE
    orchestration_mode: Optional[OrchestrationMode] = None
    approval: Optional[AgentApprovalConfig] = field(default_factory=AgentApprovalConfig)
    max_approval_rounds: Optional[int] = None
    max_grpc_inbound_message_size_bytes: Optional[int] = None

    # ALPHA: streaming emits AgentStreamChunk (schema "1-alpha") and may change
    # in shape/semantics in future 1.x releases. Enabling it logs a one-time
    # alpha warning; consumers should branch on AgentStreamChunk.schema_version.
    streaming: Optional[bool] = False
    stream_listener: Optional[Dict[str, Any]] = field(default=None, repr=False)

    # Built-in tools are opt-in. Default is an empty list to preserve strict
    # backwards compatibility — upgrading agents do not suddenly see new tools
    # in their LLM tool schema. To enable ``ask_user``, set
    # ``builtin_tools=[BuiltinTool.ASK_USER]`` (or the raw string ``"ask_user"``
    # for YAML/JSON config) *and* ``streaming=True``; the tool is registered
    # only when both are true and the agent is not an orchestrator. Names are
    # validated against ``BuiltinTool`` in ``__post_init__``.
    builtin_tools: Optional[List[str]] = field(default_factory=list)
    max_tool_result_chars: Optional[int] = None

    def __init__(
        self,
        max_iterations: Optional[int] | _Unset = _UNSET,
        tool_choice: Optional[str] | _Unset = _UNSET,
        tool_execution_mode: Optional[ToolExecutionMode] | _Unset = _UNSET,
        orchestration_mode: Optional[OrchestrationMode] | _Unset = _UNSET,
        approval: Optional[AgentApprovalConfig] | _Unset = _UNSET,
        max_approval_rounds: Optional[int] | _Unset = _UNSET,
        max_grpc_inbound_message_size_bytes: Optional[int] | _Unset = _UNSET,
        streaming: Optional[bool] | _Unset = _UNSET,
        stream_listener: Optional[Dict[str, Any]] | _Unset = _UNSET,
        builtin_tools: Optional[List[str]] | _Unset = _UNSET,
        max_tool_result_chars: Optional[int] | _Unset = _UNSET,
    ) -> None:
        """Initialize execution fields with public defaults.

        The constructor uses the ``_UNSET`` sentinel to distinguish omitted
        values from explicit overrides. This preserves real defaults in the
        dataclass fields for callers and introspection.
        """
        self.max_iterations = _resolve_unset(
            max_iterations, AGENT_DEFAULT_MAX_ITERATIONS
        )
        self.tool_choice = _resolve_unset(tool_choice, AGENT_DEFAULT_TOOL_CHOICE)
        self.tool_execution_mode = _resolve_unset(
            tool_execution_mode, AGENT_DEFAULT_TOOL_EXECUTION_MODE
        )
        self.orchestration_mode = _resolve_unset(orchestration_mode, None)
        self.approval = _resolve_unset(approval, AgentApprovalConfig())
        self.max_approval_rounds = _resolve_unset(max_approval_rounds, None)
        self.max_grpc_inbound_message_size_bytes = _resolve_unset(
            max_grpc_inbound_message_size_bytes, None
        )
        self.streaming = _resolve_unset(streaming, False)
        self.stream_listener = _resolve_unset(stream_listener, None)
        self.builtin_tools = _resolve_unset(builtin_tools, [])
        self.max_tool_result_chars = _resolve_unset(max_tool_result_chars, None)

        provided_values = locals()
        self._explicitly_set_fields = frozenset(
            field_name
            for field_name in _AGENT_EXECUTION_CONFIG_INSTANTIATION_TRACKED_FIELDS
            if provided_values[field_name] is not _UNSET
        )

        self.__post_init__()

    def __setattr__(self, name: str, value: Any) -> None:
        """Track assignments to fields before and after construction."""
        object.__setattr__(self, name, value)

        # During the custom ``__init__``, tracked fields are assigned before
        # ``_explicitly_set_fields`` exists, so those assignments don't need to update it.
        # After construction, assignments must update ``_explicitly_set_fields`` so that they can be read
        # during config resolution via ``_from_instantiation()``.
        if (
            name in _AGENT_EXECUTION_CONFIG_INSTANTIATION_TRACKED_FIELDS
            and "_explicitly_set_fields" in self.__dict__
        ):
            explicitly_set_fields = set(self._explicitly_set_fields)
            explicitly_set_fields.add(name)
            object.__setattr__(
                self, "_explicitly_set_fields", frozenset(explicitly_set_fields)
            )

    def __post_init__(self) -> None:
        # Accept explicit ``builtin_tools=None`` for template configs, skipping validation.
        if self.builtin_tools is not None:
            # Validate builtin_tools up-front so a typo fails at config time with a
            # clear message instead of being silently skipped when tools are
            # registered later. Accepts BuiltinTool members and raw strings (for
            # declarative config) and normalizes both to the plain string value.
            valid = {tool.value for tool in BuiltinTool}
            normalized: List[str] = []
            for name in self.builtin_tools:
                value = str(name)
                if value not in valid:
                    raise ValueError(
                        f"Unknown builtin tool {value!r} in builtin_tools. "
                        f"Valid values: {sorted(valid)}."
                    )
                normalized.append(value)
            self.builtin_tools = normalized

    @classmethod
    def _from_env(cls) -> "AgentExecutionConfig":
        """
        Validate and create execution configuration from environment variables.
        Only resolvable fields are validated; invalid values are ignored and left unset.

        Returns:
            AgentExecutionConfig instance created from environment variables.
        """
        config_field_map = {
            _EnvConfigKey.MAX_ITERATIONS: config_utils.ConfigFieldDescriptor(
                target_type=Optional[int],
                setter=lambda obj, v: setattr(obj, "max_iterations", v),
                getter=lambda: config_utils.get_config_value(
                    os.environ, "DAPR_AGENTS_MAX_ITERATIONS"
                ),
                pre_validator=_validate_integral,
                validator=validate_max_iterations,
                raise_on_error=False,
            ),
            _EnvConfigKey.TOOL_CHOICE: config_utils.ConfigFieldDescriptor(
                target_type=str,
                setter=lambda obj, v: setattr(obj, "tool_choice", v),
                getter=lambda: config_utils.get_config_value(
                    os.environ, "DAPR_AGENTS_TOOL_CHOICE"
                ),
                validator=validate_tool_choice,
                raise_on_error=False,
            ),
            _EnvConfigKey.TOOL_EXECUTION_MODE: config_utils.ConfigFieldDescriptor(
                target_type=str,
                setter=lambda obj, v: setattr(obj, "tool_execution_mode", v),
                getter=lambda: config_utils.get_config_value(
                    os.environ, "DAPR_AGENTS_TOOL_EXECUTION_MODE"
                ),
                validator=_validate_tool_execution_mode,
                raise_on_error=False,
            ),
            _EnvConfigKey.MAX_GRPC_INBOUND_MESSAGE_SIZE_BYTES: config_utils.ConfigFieldDescriptor(
                target_type=Optional[int],
                setter=lambda obj, v: setattr(
                    obj, "max_grpc_inbound_message_size_bytes", v
                ),
                getter=lambda: config_utils.get_config_value(
                    os.environ, "DAPR_GRPC_MAX_INBOUND_MESSAGE_SIZE_BYTES"
                ),
                pre_validator=_validate_integral,
                validator=_validate_positive_int,
                raise_on_error=False,
            ),
            # TODO: support orchestration_mode from env
        }

        config = cls._template_config()
        config_utils.apply_config_map(config, config_field_map)

        return config

    @classmethod
    def _from_instantiation(
        cls, instantiated_config: Optional["AgentExecutionConfig"]
    ) -> "AgentExecutionConfig":
        """
        Validate and create execution configuration from direct instantiation.

        Args:
            instantiated_config: Optional instantiated configuration.

        Returns:
            AgentExecutionConfig instance created from the instantiated configuration.

        Raises:
            ValueError: If a resolvable field in the instantiated configuration is invalid
                or if a non-resolvable field is structurally invalid.
        """
        instantiated_config = instantiated_config or cls._template_config()
        config_field_map = {
            "max_iterations": config_utils.ConfigFieldDescriptor(
                target_type=Optional[int],
                setter=lambda obj, v: setattr(obj, "max_iterations", v),
                getter=lambda: instantiated_config.max_iterations,
                pre_validator=_validate_integral,
                validator=validate_max_iterations,
            ),
            "tool_choice": config_utils.ConfigFieldDescriptor(
                target_type=Optional[str],
                setter=lambda obj, v: setattr(obj, "tool_choice", v),
                getter=lambda: instantiated_config.tool_choice,
                validator=validate_tool_choice,
            ),
            "tool_execution_mode": config_utils.ConfigFieldDescriptor(
                target_type=Optional[str],
                setter=lambda obj, v: setattr(obj, "tool_execution_mode", v),
                getter=lambda: instantiated_config.tool_execution_mode,
                validator=_validate_tool_execution_mode,
            ),
            "max_grpc_inbound_message_size_bytes": config_utils.ConfigFieldDescriptor(
                target_type=Optional[int],
                setter=lambda obj, v: setattr(
                    obj, "max_grpc_inbound_message_size_bytes", v
                ),
                getter=lambda: instantiated_config.max_grpc_inbound_message_size_bytes,
                pre_validator=_validate_integral,
                validator=_validate_positive_int,
            ),
            # Non-resolvable instantiated execution fields are structurally validated
            "orchestration_mode": config_utils.ConfigFieldDescriptor(
                target_type=Optional[str],
                setter=lambda obj, v: setattr(obj, "orchestration_mode", v),
                getter=lambda: instantiated_config.orchestration_mode,
                validator=_validate_orchestration_mode,
            ),
            "approval": config_utils.ConfigFieldDescriptor(
                target_type=Optional[AgentApprovalConfig],
                setter=lambda obj, v: setattr(obj, "approval", v),
                getter=lambda: instantiated_config.approval,
            ),
            "max_approval_rounds": config_utils.ConfigFieldDescriptor(
                target_type=Optional[int],
                setter=lambda obj, v: setattr(obj, "max_approval_rounds", v),
                getter=lambda: instantiated_config.max_approval_rounds,
                pre_validator=_validate_integral,
                validator=_validate_positive_int,
            ),
            "streaming": config_utils.ConfigFieldDescriptor(
                target_type=bool,
                setter=lambda obj, v: setattr(obj, "streaming", v),
                getter=lambda: instantiated_config.streaming,
            ),
            "stream_listener": config_utils.ConfigFieldDescriptor(
                target_type=Optional[Dict[str, Any]],
                setter=lambda obj, v: setattr(obj, "stream_listener", v),
                getter=lambda: instantiated_config.stream_listener,
            ),
            "builtin_tools": config_utils.ConfigFieldDescriptor(
                target_type=List[str],
                setter=lambda obj, v: setattr(obj, "builtin_tools", v),
                getter=lambda: instantiated_config.builtin_tools,
            ),
            "max_tool_result_chars": config_utils.ConfigFieldDescriptor(
                target_type=Optional[int],
                setter=lambda obj, v: setattr(obj, "max_tool_result_chars", v),
                getter=lambda: instantiated_config.max_tool_result_chars,
                pre_validator=_validate_integral,
                validator=_validate_max_tool_result_chars,
            ),
        }

        # Copy first so apply_config_map doesn't mutate the caller's config.
        resolved_config = copy.deepcopy(instantiated_config)
        # Omitted fields must not let constructor defaults overwrite values from
        # environment configuration. Remove both the copied default and its getter
        # so the original default is not re-applied during validation.
        for field_name in _AGENT_EXECUTION_CONFIG_INSTANTIATION_TRACKED_FIELDS:
            if field_name not in instantiated_config._explicitly_set_fields:
                setattr(resolved_config, field_name, None)
                config_field_map.pop(field_name)

        config_utils.apply_config_map(resolved_config, config_field_map)

        return resolved_config

    @classmethod
    def _from_statestore(
        cls, runtime_config: Optional[Dict[str, Any]]
    ) -> "AgentExecutionConfig":
        """
        Validate and create execution configuration from state store runtime configuration.
        Only resolvable fields are validated; invalid values are ignored and left unset.

        Args:
            runtime_config: Optional state store runtime configuration.

        Returns:
            AgentExecutionConfig instance created from state store runtime configuration.
        """
        runtime_config = runtime_config or {}
        config_field_map = {
            RuntimeConfigKey.MAX_ITERATIONS: config_utils.ConfigFieldDescriptor(
                target_type=Optional[int],
                setter=lambda obj, v: setattr(obj, "max_iterations", v),
                getter=lambda: config_utils.get_config_value(
                    runtime_config, "max_iterations"
                ),
                pre_validator=_validate_integral,
                validator=validate_max_iterations,
                raise_on_error=False,
            ),
            RuntimeConfigKey.TOOL_CHOICE: config_utils.ConfigFieldDescriptor(
                target_type=str,
                setter=lambda obj, v: setattr(obj, "tool_choice", v),
                getter=lambda: config_utils.get_config_value(
                    runtime_config, "tool_choice"
                ),
                validator=validate_tool_choice,
                raise_on_error=False,
            ),
            # TODO: support tool execution mode and orchestration mode from runtime config
        }

        config = cls._template_config()
        config_utils.apply_config_map(config, config_field_map)

        return config

    @classmethod
    def _resolve_config(
        cls,
        *,
        config: Optional["AgentExecutionConfig"] = None,
        runtime_config: Optional[Dict[str, Any]] = None,
    ) -> "AgentExecutionConfig":
        """
        Resolve the execution configuration for the agent in the following order:
        1. State store runtime configuration (highest priority)
        2. Passed through instantiation
        3. Environment variables (lowest priority)

        Only resolvable fields are fully validated; other fields may only be structurally validated — varies by source.
        Instantiation validation is fail-fast; env and state store validation ignore invalid values.

        Args:
            config: Optional instantiated configuration.
            runtime_config: Optional state store runtime configuration.

        Returns:
            Resolved AgentExecutionConfig instance.

        Raises:
            ValueError: If a resolvable field in the instantiated configuration is invalid.
        """

        env_config = AgentExecutionConfig._from_env()
        logger.debug(f"Environment variable execution config: {env_config}")

        instantiated_config = AgentExecutionConfig._from_instantiation(config)
        logger.debug(f"Instantiated execution config: {instantiated_config}")

        statestore_config = AgentExecutionConfig._from_statestore(runtime_config)
        logger.debug(f"State store runtime execution config: {statestore_config}")

        resolved_config = functools.reduce(
            _merge_models,
            [cls._base_config(), env_config, instantiated_config, statestore_config],
        )

        logger.debug(f"Final execution config: {resolved_config}")
        return resolved_config

    @classmethod
    def _template_config(cls) -> "AgentExecutionConfig":
        """
        Create an execution configuration with defaults cleared.
        Used by environment variable and state store resolution, and as a fallback for instantiated configuration
        so that unset fields with default values do not bleed into the merged configuration.
        """
        return cls(
            max_iterations=None,
            tool_choice=None,
            tool_execution_mode=None,
            orchestration_mode=None,
            approval=None,
            max_grpc_inbound_message_size_bytes=None,
            streaming=None,
            stream_listener=None,
            builtin_tools=None,
        )

    @classmethod
    def _base_config(cls) -> "AgentExecutionConfig":
        """Create a base execution configuration with defaults."""
        return cls(
            max_iterations=AGENT_DEFAULT_MAX_ITERATIONS,
            tool_choice=AGENT_DEFAULT_TOOL_CHOICE,
            tool_execution_mode=AGENT_DEFAULT_TOOL_EXECUTION_MODE,
            orchestration_mode=None,
            approval=AgentApprovalConfig(),
            max_grpc_inbound_message_size_bytes=None,
            streaming=False,
            stream_listener=None,
            builtin_tools=[],
        )


@dataclass
class WorkflowRetryPolicy:
    """
    Configuration for durable retry policies in workflows.

    Attributes:
        max_attempts: Maximum number of retry attempts.
        initial_backoff_seconds: Initial backoff interval in seconds.
        max_backoff_seconds: Maximum backoff interval in seconds.
        backoff_multiplier: Multiplier for exponential backoff.
        retry_timeout: Optional total timeout for all retries in seconds.
    """

    max_attempts: Optional[int] = 3
    initial_backoff_seconds: Optional[int] = 5
    max_backoff_seconds: Optional[int] = 30
    backoff_multiplier: Optional[float] = 1.5
    retry_timeout: Optional[Union[int, None]] = None


class _EnvConfigKey(StrEnum):
    """Supported keys for environment variable configuration resolution."""

    # Execution fields
    MAX_ITERATIONS = "max_iterations"
    TOOL_CHOICE = "tool_choice"
    TOOL_EXECUTION_MODE = "tool_execution_mode"
    ORCHESTRATION_MODE = "orchestration_mode"
    MAX_GRPC_INBOUND_MESSAGE_SIZE_BYTES = "max_grpc_inbound_message_size_bytes"

    # OTel fields — match standard env var names used throughout
    OTEL_SDK_DISABLED = "otel_sdk_disabled"
    OTEL_EXPORTER_OTLP_ENDPOINT = "otel_exporter_otlp_endpoint"
    OTEL_EXPORTER_OTLP_HEADERS = "otel_exporter_otlp_headers"
    OTEL_SERVICE_NAME = "otel_service_name"
    OTEL_TRACING_ENABLED = "otel_tracing_enabled"
    OTEL_TRACES_EXPORTER = "otel_traces_exporter"
    OTEL_LOGGING_ENABLED = "otel_logging_enabled"
    OTEL_LOGS_EXPORTER = "otel_logs_exporter"


class RuntimeConfigKey(StrEnum):
    """Supported keys for runtime configuration resolution and runtime configuration hot-reload.

    All profile keys use the ``agent_`` prefix to avoid ambiguity.
    Execution, LLM, and component keys are unprefixed.
    """

    # Profile fields
    AGENT_ROLE = "agent_role"
    AGENT_GOAL = "agent_goal"
    AGENT_INSTRUCTIONS = "agent_instructions"
    AGENT_SYSTEM_PROMPT = "agent_system_prompt"
    AGENT_STYLE_GUIDELINES = "agent_style_guidelines"

    # Execution fields
    MAX_ITERATIONS = "max_iterations"
    TOOL_CHOICE = "tool_choice"

    # LLM fields
    LLM_API_KEY = "llm_api_key"
    LLM_PROVIDER = "llm_provider"
    LLM_MODEL = "llm_model"

    # Component references
    AGENT_WORKFLOW = "agent_workflow"
    AGENT_REGISTRY = "agent_registry"
    AGENT_MEMORY = "agent_memory"

    # OTel fields — match standard env var names used throughout
    OTEL_SDK_DISABLED = "otel_sdk_disabled"
    OTEL_EXPORTER_OTLP_ENDPOINT = "otel_exporter_otlp_endpoint"
    OTEL_EXPORTER_OTLP_HEADERS = "otel_exporter_otlp_headers"
    OTEL_SERVICE_NAME = "otel_service_name"
    OTEL_TRACING_ENABLED = "otel_tracing_enabled"
    OTEL_TRACES_EXPORTER = "otel_traces_exporter"
    OTEL_LOGGING_ENABLED = "otel_logging_enabled"
    OTEL_LOGS_EXPORTER = "otel_logs_exporter"


class AgentTracingExporter(StrEnum):
    """
    Supported tracing exporters for Dapr Agents observability.
    """

    OTLP_GRPC = "otlp_grpc"
    OTLP_HTTP = "otlp_http"
    # TODO: deprecate Zipkin exporter https://opentelemetry.io/blog/2025/deprecating-zipkin-exporters/
    ZIPKIN = "zipkin"
    CONSOLE = "console"


class AgentLoggingExporter(StrEnum):
    """
    Supported logging exporters for Dapr Agents observability.
    """

    CONSOLE = "console"
    OTLP_GRPC = "otlp_grpc"
    OTLP_HTTP = "otlp_http"


@dataclass
class AgentObservabilityConfig:
    """
    Configuration settings for Dapr Agents observability features.

    Attributes:
        enabled: Enable/Disable observability.
        headers: Optional headers for observability exporters.
        auth_token: Optional authentication token for exporters.
        endpoint: Optional endpoint URL for observability exporters.
        service_name: Optional service name for observability data.
        logging_enabled: Enable/disable logging observability.
        logging_exporter: Logging exporter type.
        tracing_enabled: Enable/disable tracing observability.
        tracing_exporter: Tracing exporter type.
    """

    enabled: Optional[bool] = None
    headers: Dict[str, str] = field(default_factory=_empty_headers, repr=False)
    auth_token: Optional[str] = field(default=None, repr=False)
    endpoint: Optional[str] = None
    service_name: Optional[str] = None
    logging_enabled: Optional[bool] = None
    logging_exporter: Optional[AgentLoggingExporter] = None
    tracing_enabled: Optional[bool] = None
    tracing_exporter: Optional[AgentTracingExporter] = None

    @classmethod
    def from_env(cls, *args, **kwargs):
        warnings.warn(
            "AgentObservabilityConfig.from_env() is deprecated and will be removed in a future release.",
            DeprecationWarning,
            stacklevel=2,
        )
        return cls._from_env(*args, **kwargs)

    @classmethod
    def _from_env(cls) -> "AgentObservabilityConfig":
        """
        Validate and create observability config from standard OTEL environment variables.
        Only resolvable fields are validated; invalid values are ignored and left unset.

        Uses standard OpenTelemetry env var names where available:
        - OTEL_SDK_DISABLED (inverted: disabled != "true" means enabled)
        - OTEL_EXPORTER_OTLP_HEADERS (parses "Authorization=<token>" format)
        - OTEL_EXPORTER_OTLP_ENDPOINT
        - OTEL_SERVICE_NAME
        - OTEL_LOGGING_ENABLED (custom, no standard equivalent)
        - OTEL_LOGS_EXPORTER
        - OTEL_TRACING_ENABLED (custom, no standard equivalent)
        - OTEL_TRACES_EXPORTER

        Returns:
            AgentObservabilityConfig instance created from environment variables.
        """
        config_field_map = {
            _EnvConfigKey.OTEL_SDK_DISABLED: config_utils.ConfigFieldDescriptor(
                target_type=Optional[bool],
                setter=lambda obj, v: setattr(obj, "enabled", v),
                getter=lambda: config_utils.get_config_value(
                    os.environ, "OTEL_SDK_DISABLED"
                ),
                pre_validator=config_utils.validate_case_insensitive_boolean,
                validator=lambda v: (
                    v if v is None else not v
                ),  # Invert the disabled flag to set enabled
                raise_on_error=False,
            ),
            _EnvConfigKey.OTEL_EXPORTER_OTLP_HEADERS: config_utils.ConfigFieldDescriptor(
                target_type=Optional[str],
                setter=lambda obj, v: setattr(obj, "headers", v or {}),
                getter=lambda: config_utils.get_config_value(
                    os.environ, "OTEL_EXPORTER_OTLP_HEADERS"
                ),
                validator=parse_header_string,
                raise_on_error=False,
                sensitive=True,
            ),
            _EnvConfigKey.OTEL_EXPORTER_OTLP_ENDPOINT: config_utils.ConfigFieldDescriptor(
                target_type=Optional[str],
                setter=lambda obj, v: setattr(obj, "endpoint", v),
                getter=lambda: config_utils.get_config_value(
                    os.environ, "OTEL_EXPORTER_OTLP_ENDPOINT"
                ),
                validator=validate_non_empty_string,
                raise_on_error=False,
            ),
            _EnvConfigKey.OTEL_SERVICE_NAME: config_utils.ConfigFieldDescriptor(
                target_type=Optional[str],
                setter=lambda obj, v: setattr(obj, "service_name", v),
                getter=lambda: config_utils.get_config_value(
                    os.environ, "OTEL_SERVICE_NAME"
                ),
                validator=validate_non_empty_string,
                raise_on_error=False,
            ),
            _EnvConfigKey.OTEL_LOGGING_ENABLED: config_utils.ConfigFieldDescriptor(
                target_type=Optional[bool],
                setter=lambda obj, v: setattr(obj, "logging_enabled", v),
                getter=lambda: config_utils.get_config_value(
                    os.environ, "OTEL_LOGGING_ENABLED"
                ),
                pre_validator=config_utils.validate_case_insensitive_boolean,
                raise_on_error=False,
            ),
            _EnvConfigKey.OTEL_LOGS_EXPORTER: config_utils.ConfigFieldDescriptor(
                target_type=str,
                setter=lambda obj, v: setattr(obj, "logging_exporter", v),
                getter=lambda: config_utils.get_config_value(
                    os.environ, "OTEL_LOGS_EXPORTER"
                ),
                validator=validate_otel_exporter_logging,
                raise_on_error=False,
                fallback=AgentLoggingExporter.CONSOLE,
            ),
            _EnvConfigKey.OTEL_TRACING_ENABLED: config_utils.ConfigFieldDescriptor(
                target_type=Optional[bool],
                setter=lambda obj, v: setattr(obj, "tracing_enabled", v),
                getter=lambda: config_utils.get_config_value(
                    os.environ, "OTEL_TRACING_ENABLED"
                ),
                pre_validator=config_utils.validate_case_insensitive_boolean,
                raise_on_error=False,
            ),
            _EnvConfigKey.OTEL_TRACES_EXPORTER: config_utils.ConfigFieldDescriptor(
                target_type=str,
                setter=lambda obj, v: setattr(obj, "tracing_exporter", v),
                getter=lambda: config_utils.get_config_value(
                    os.environ, "OTEL_TRACES_EXPORTER"
                ),
                validator=validate_otel_exporter_tracing,
                raise_on_error=False,
                fallback=AgentTracingExporter.CONSOLE,
            ),
        }

        config = cls._template_config()
        config_utils.apply_config_map(config, config_field_map)

        return config

    @classmethod
    def _from_instantiation(
        cls, instantiated_config: Optional["AgentObservabilityConfig"]
    ) -> "AgentObservabilityConfig":
        """
        Validate and create observability configuration from direct instantiation.

        Args:
            instantiated_config: Optional instantiated configuration.

        Returns:
            AgentObservabilityConfig instance created from the instantiated configuration.

        Raises:
            ValueError: If a resolvable field in the instantiated configuration is invalid.
        """
        instantiated_config = instantiated_config or cls._template_config()
        config_field_map = {
            "enabled": config_utils.ConfigFieldDescriptor(
                target_type=Optional[bool],
                setter=lambda obj, v: setattr(obj, "enabled", v),
                getter=lambda: instantiated_config.enabled,
                pre_validator=config_utils.validate_case_insensitive_boolean,
            ),
            "headers": config_utils.ConfigFieldDescriptor(
                target_type=dict[str, str],
                setter=lambda obj, v: setattr(obj, "headers", v),
                getter=lambda: instantiated_config.headers,
                sensitive=True,
            ),
            # Empty strings for ``auth_token``, ``headers`` and ``endpoint``
            # are treated as unset for backwards compatibility;
            # whitespace-only strings are also treated as unset to match
            "auth_token": config_utils.ConfigFieldDescriptor(
                target_type=Optional[str],
                setter=lambda obj, v: setattr(obj, "auth_token", v),
                getter=lambda: instantiated_config.auth_token,
                validator=lambda v: (v and v.strip()) or None,
                sensitive=True,
            ),
            "endpoint": config_utils.ConfigFieldDescriptor(
                target_type=Optional[str],
                setter=lambda obj, v: setattr(obj, "endpoint", v),
                getter=lambda: instantiated_config.endpoint,
                validator=lambda v: (v and v.strip()) or None,
            ),
            "service_name": config_utils.ConfigFieldDescriptor(
                target_type=Optional[str],
                setter=lambda obj, v: setattr(obj, "service_name", v),
                getter=lambda: instantiated_config.service_name,
                validator=lambda v: (v and v.strip()) or None,
            ),
            "logging_enabled": config_utils.ConfigFieldDescriptor(
                target_type=Optional[bool],
                setter=lambda obj, v: setattr(obj, "logging_enabled", v),
                getter=lambda: instantiated_config.logging_enabled,
                pre_validator=config_utils.validate_case_insensitive_boolean,
            ),
            "logging_exporter": config_utils.ConfigFieldDescriptor(
                target_type=Optional[str],
                setter=lambda obj, v: setattr(obj, "logging_exporter", v),
                getter=lambda: instantiated_config.logging_exporter,
                validator=validate_otel_exporter_logging,
            ),
            "tracing_enabled": config_utils.ConfigFieldDescriptor(
                target_type=Optional[bool],
                setter=lambda obj, v: setattr(obj, "tracing_enabled", v),
                getter=lambda: instantiated_config.tracing_enabled,
                pre_validator=config_utils.validate_case_insensitive_boolean,
            ),
            "tracing_exporter": config_utils.ConfigFieldDescriptor(
                target_type=Optional[str],
                setter=lambda obj, v: setattr(obj, "tracing_exporter", v),
                getter=lambda: instantiated_config.tracing_exporter,
                validator=validate_otel_exporter_tracing,
            ),
        }

        # Copy first so apply_config_map doesn't mutate the caller's config
        resolved_config = copy.deepcopy(instantiated_config)
        config_utils.apply_config_map(resolved_config, config_field_map)

        return resolved_config

    @classmethod
    def _from_statestore(
        cls, runtime_config: Optional[Dict[str, Any]]
    ) -> "AgentObservabilityConfig":
        """
        Validate and create observability configuration from state store runtime configuration.
        Only resolvable fields are validated; invalid values are ignored and left unset.

        Args:
            runtime_config: Optional state store runtime configuration.

        Returns:
            AgentObservabilityConfig instance created from state store runtime configuration.
        """
        runtime_config = runtime_config or {}
        config_field_map = {
            RuntimeConfigKey.OTEL_SDK_DISABLED: config_utils.ConfigFieldDescriptor(
                target_type=Optional[bool],
                setter=lambda obj, v: setattr(obj, "enabled", v),
                getter=lambda: config_utils.get_config_value(
                    runtime_config, "OTEL_SDK_DISABLED"
                ),
                pre_validator=config_utils.validate_case_insensitive_boolean,
                validator=lambda v: (
                    v if v is None else not v
                ),  # Invert the disabled flag to set enabled
                raise_on_error=False,
            ),
            RuntimeConfigKey.OTEL_EXPORTER_OTLP_HEADERS: config_utils.ConfigFieldDescriptor(
                target_type=Optional[str],
                # Target the auth_token field as runtime secrets may contain an access token
                setter=lambda obj, v: setattr(obj, "auth_token", v),
                getter=lambda: config_utils.get_config_value(
                    runtime_config, "OTEL_EXPORTER_OTLP_HEADERS"
                ),
                validator=validate_non_empty_string,
                raise_on_error=False,
                sensitive=True,
            ),
            RuntimeConfigKey.OTEL_EXPORTER_OTLP_ENDPOINT: config_utils.ConfigFieldDescriptor(
                target_type=Optional[str],
                setter=lambda obj, v: setattr(obj, "endpoint", v),
                getter=lambda: config_utils.get_config_value(
                    runtime_config, "OTEL_EXPORTER_OTLP_ENDPOINT"
                ),
                validator=validate_non_empty_string,
                raise_on_error=False,
            ),
            RuntimeConfigKey.OTEL_SERVICE_NAME: config_utils.ConfigFieldDescriptor(
                target_type=Optional[str],
                setter=lambda obj, v: setattr(obj, "service_name", v),
                getter=lambda: config_utils.get_config_value(
                    runtime_config, "OTEL_SERVICE_NAME"
                ),
                validator=validate_non_empty_string,
                raise_on_error=False,
            ),
            RuntimeConfigKey.OTEL_LOGGING_ENABLED: config_utils.ConfigFieldDescriptor(
                target_type=Optional[bool],
                setter=lambda obj, v: setattr(obj, "logging_enabled", v),
                getter=lambda: config_utils.get_config_value(
                    runtime_config, "OTEL_LOGGING_ENABLED"
                ),
                pre_validator=config_utils.validate_case_insensitive_boolean,
                raise_on_error=False,
            ),
            RuntimeConfigKey.OTEL_LOGS_EXPORTER: config_utils.ConfigFieldDescriptor(
                target_type=str,
                setter=lambda obj, v: setattr(obj, "logging_exporter", v),
                getter=lambda: config_utils.get_config_value(
                    runtime_config, "OTEL_LOGS_EXPORTER"
                ),
                validator=validate_otel_exporter_logging,
                raise_on_error=False,
                fallback=AgentLoggingExporter.CONSOLE,
            ),
            RuntimeConfigKey.OTEL_TRACING_ENABLED: config_utils.ConfigFieldDescriptor(
                target_type=Optional[bool],
                setter=lambda obj, v: setattr(obj, "tracing_enabled", v),
                getter=lambda: config_utils.get_config_value(
                    runtime_config, "OTEL_TRACING_ENABLED"
                ),
                pre_validator=config_utils.validate_case_insensitive_boolean,
                raise_on_error=False,
            ),
            RuntimeConfigKey.OTEL_TRACES_EXPORTER: config_utils.ConfigFieldDescriptor(
                target_type=str,
                setter=lambda obj, v: setattr(obj, "tracing_exporter", v),
                getter=lambda: config_utils.get_config_value(
                    runtime_config, "OTEL_TRACES_EXPORTER"
                ),
                validator=validate_otel_exporter_tracing,
                raise_on_error=False,
                fallback=AgentTracingExporter.CONSOLE,
            ),
        }

        config = cls._template_config()
        config_utils.apply_config_map(config, config_field_map)

        return config

    @classmethod
    def _resolve_config(
        cls,
        *,
        config: Optional["AgentObservabilityConfig"] = None,
        runtime_config: Optional[Dict[str, Any]] = None,
    ) -> "AgentObservabilityConfig":
        """
        Resolve the observability configuration for the agent in the following order:
        1. Passed through instantiation (highest priority)
        2. Environment variables
        3. State store runtime configuration (lowest priority)

        Only resolvable fields are fully validated; other fields may only be structurally validated — varies by source.
        Instantiation validation is fail-fast; env and state store validation ignore invalid values.

        Args:
            config: Optional instantiated configuration.
            runtime_config: Optional state store runtime configuration.

        Returns:
            Resolved AgentObservabilityConfig instance.

        Raises:
            ValueError: If a resolvable field in the instantiated configuration is invalid.
        """
        statestore_config = AgentObservabilityConfig._from_statestore(runtime_config)
        logger.debug(f"State store runtime observability config: {statestore_config}")

        env_config = AgentObservabilityConfig._from_env()
        logger.debug(f"Environment variable observability config: {env_config}")

        instantiated_config = AgentObservabilityConfig._from_instantiation(config)
        logger.debug(f"Instantiated observability config: {instantiated_config}")

        resolved_config = functools.reduce(
            _merge_models,
            [cls._base_config(), statestore_config, env_config, instantiated_config],
        )

        logger.debug(f"Final observability config: {resolved_config}")
        return resolved_config

    @classmethod
    def _template_config(cls) -> "AgentObservabilityConfig":
        """
        Create an observability configuration with defaults cleared.
        Used by environment variable and state store resolution, and as a fallback for instantiated configuration
        so that unset fields with default values do not bleed into the merged configuration.
        """
        return cls(
            enabled=None,
            headers={},
            auth_token=None,
            endpoint=None,
            service_name=None,
            logging_enabled=None,
            logging_exporter=None,
            tracing_enabled=None,
            tracing_exporter=None,
        )

    @classmethod
    def _base_config(cls) -> "AgentObservabilityConfig":
        """Create a base observability configuration with defaults."""
        return cls(
            enabled=False,
            headers={},
            auth_token=None,
            endpoint=None,
            service_name=None,
            logging_enabled=False,
            logging_exporter=AgentLoggingExporter.CONSOLE,
            tracing_enabled=False,
            tracing_exporter=AgentTracingExporter.CONSOLE,
        )


class AgentMetadata(BaseModel):
    """Metadata about an agent's configuration and capabilities."""

    appid: str = Field(
        ...,
        description="Dapr application ID (APP_ID) of the sidecar; may differ from the agent name",
    )
    type: str = Field(..., description="Type of the agent (e.g., standalone, durable)")
    orchestrator: bool = Field(
        False, description="Indicates if the agent is an orchestrator"
    )
    role: Optional[str] = Field(default=None, description="Role of the agent")
    goal: Optional[str] = Field(
        default=None, description="High-level objective of the agent"
    )
    instructions: Optional[List[str]] = Field(
        default=None, description="Instructions for the agent"
    )
    system_prompt: Optional[str] = Field(
        default=None, description="System prompt guiding the agent's behavior"
    )
    framework: Optional[str] = Field(
        default=None, description="Framework or library the agent is built with"
    )
    max_iterations: Optional[int] = Field(
        default=None, description="Maximum iterations for agent execution"
    )
    tool_choice: Optional[str] = Field(default=None, description="Tool choice strategy")
    metadata: Optional[Dict[str, Any]] = Field(
        default=None, description="Additional user-supplied metadata about the agent"
    )


class PubSubMetadata(BaseModel):
    """Pub/Sub configuration information."""

    resource_name: str = Field(..., description="Pub/Sub component name")
    broadcast_topic: Optional[str] = Field(
        default=None, description="Pub/Sub topic for broadcasting messages"
    )
    agent_topic: Optional[str] = Field(
        default=None, description="Pub/Sub topic for direct agent messages"
    )


class MemoryStoreMetadata(BaseModel):
    """Metadata about a single memory backing store."""

    type: str = Field(..., description="Implementation class name")
    resource_name: Optional[str] = Field(
        default=None, description="Dapr resource name for this store"
    )


class MemoryMetadata(BaseModel):
    """Memory configuration information."""

    short_term: Optional[MemoryStoreMetadata] = Field(
        default=None, description="Short-term workflow state store"
    )
    long_term: Optional[MemoryStoreMetadata] = Field(
        default=None, description="Long-term conversation memory store"
    )


class LLMMetadata(BaseModel):
    """LLM configuration information."""

    client: str = Field(..., description="LLM client used by the agent")
    provider: str = Field(..., description="LLM provider used by the agent")
    api: str = Field(default="unknown", description="API type used by the LLM client")
    model: str = Field(default="unknown", description="Model name or identifier")
    resource_name: Optional[str] = Field(
        default=None, description="Dapr resource name for the LLM client"
    )
    base_url: Optional[str] = Field(
        default=None, description="Base URL for the LLM API if applicable"
    )
    azure_endpoint: Optional[str] = Field(
        default=None, description="Azure endpoint if using Azure OpenAI"
    )
    azure_deployment: Optional[str] = Field(
        default=None, description="Azure deployment name if using Azure OpenAI"
    )
    prompt_template: Optional[str] = Field(
        default=None, description="Prompt template used by the agent"
    )


class ToolMetadata(BaseModel):
    """Metadata about a tool available to the agent."""

    name: str = Field(..., description="Name of the tool")
    description: str = Field(..., description="Description of the tool's functionality")
    args: str = Field(..., description="Arguments for the tool")


class RegistryMetadata(BaseModel):
    """Registry configuration information."""

    resource_name: Optional[str] = Field(
        None,
        description="Dapr resource name backing the registry (e.g. state store component)",
    )
    name: Optional[str] = Field(
        default=None, description="Logical team name the agent is registered under"
    )


class AgentMetadataSchema(BaseModel):
    """Schema for agent metadata including schema version."""

    version: str = Field(
        ...,
        description="Version of the schema used for the agent metadata.",
    )
    agent: AgentMetadata = Field(
        ..., description="Agent configuration and capabilities"
    )
    name: str = Field(
        ...,
        description="Logical agent name used as the registry key; distinct from agent.appid",
    )
    registered_at: str = Field(..., description="ISO 8601 timestamp of registration")
    pubsub: Optional[PubSubMetadata] = Field(
        None, description="Pub/sub configuration if enabled"
    )
    memory: Optional[MemoryMetadata] = Field(
        None, description="Memory configuration if enabled"
    )
    llm: Optional[LLMMetadata] = Field(None, description="LLM configuration")
    registry: Optional[RegistryMetadata] = Field(
        None, description="Registry configuration"
    )
    tools: Optional[List[ToolMetadata]] = Field(None, description="Available tools")

    @classmethod
    def export_json_schema(cls, version: str) -> Dict[str, Any]:
        """
        Export the JSON schema with version information.

        Args:
            version: The dapr-agents version for this schema

        Returns:
            JSON schema dictionary with metadata
        """
        schema = cls.model_json_schema()
        schema[_JSON_SCHEMA_KEY] = _JSON_SCHEMA_DRAFT_URL
        schema[_JSON_SCHEMA_VERSION_KEY] = version
        return schema


def __getattr__(name: str) -> Any:
    """Resolve the legacy ``ConfigFieldDescriptor``."""
    if name == "ConfigFieldDescriptor":
        warnings.warn(
            "dapr_agents.agents.configs.ConfigFieldDescriptor is deprecated "
            "and will be removed in a future release.",
            DeprecationWarning,
            stacklevel=2,
        )
        return _LegacyConfigFieldDescriptor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
