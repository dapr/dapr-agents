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

from enum import Enum
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, List, Mapping, Optional, Type

if TYPE_CHECKING:
    from dapr.ext.workflow import WorkflowActivityContext

    from dapr_agents.workflow.utils.subscription import MessageContext


class DaprWorkflowStatus(str, Enum):
    """Enumeration of possible workflow statuses for standardized tracking."""

    UNKNOWN = "unknown"  # Workflow is in an undefined state
    RUNNING = "running"  # Workflow is actively running
    COMPLETED = "completed"  # Workflow has completed
    FAILED = "failed"  # Workflow encountered an error
    TERMINATED = "terminated"  # Workflow was canceled or forcefully terminated
    SUSPENDED = "suspended"  # Workflow was temporarily paused
    PENDING = "pending"  # Workflow is waiting to start


@dataclass(frozen=True)
class WorkflowRunStart:
    """
    What a workflow run's start event records, as seen from one of its activities.

    The activity sees it only when the run scheduled the activity with history
    propagation that includes the start event
    (``propagation=PropagationScope.START_EVENT_ONLY``, ``OWN_HISTORY`` or
    ``LINEAGE``).

    Attributes:
        instance_id: The workflow instance ID.
        execution_id: The ID of this execution of the instance; empty when
            the start event does not carry one.
        tags: The tags the run was started with.
    """

    instance_id: str
    execution_id: str
    tags: Mapping[str, str]

    @classmethod
    def from_activity(cls, ctx: WorkflowActivityContext) -> Optional[WorkflowRunStart]:
        """
        Read the start event of the run that scheduled this activity.

        Args:
            ctx: The activity's context.

        Returns:
            The run's start, or ``None`` when the run propagated no history to
            this activity or the history holds no start event for the run.
        """
        history = ctx.get_propagated_history()
        if history is None:
            return None
        for event in history.get_events_by_instance_id(ctx.workflow_id):
            if not event.HasField("executionStarted"):
                continue
            started = event.executionStarted
            return cls(
                instance_id=ctx.workflow_id,
                execution_id=started.workflowInstance.executionId.value,
                tags=dict(started.tags),
            )
        return None


@dataclass
class PubSubRouteSpec:
    """
    Pub/sub subscription that schedules a workflow when a message arrives.

    Attributes:
        pubsub_name: Dapr pub/sub component name.
        topic: Topic to subscribe to.
        handler_fn: Bound workflow callable to run (method or function).
        message_model: Optional schema (Pydantic/dataclass/dict). If omitted and
            `handler_fn` is decorated with `@message_router`, the decorator's
            first schema is used; otherwise `dict`.
        dead_letter_topic: Optional DLQ topic name.
        payload_filter: Optional sync callable `(payload, MessageContext) -> bool`
            run before schema validation. If omitted, falls back to the value on
            `handler_fn`'s `@message_router` decorator (if any).
        model_filter: Optional sync callable `(model, MessageContext) -> bool` run
            after schema validation. If omitted, falls back to the value on
            `handler_fn`'s `@message_router` decorator (if any).
        mapper: Optional sync callable `(model, MessageContext) -> Any` run
            after schema validation and filters. If omitted, falls back to the value on
            `handler_fn`'s `@message_router` decorator (if any).
    """

    pubsub_name: str
    topic: str
    handler_fn: Callable[..., Any]
    message_model: type[Any] | None = None
    dead_letter_topic: str | None = None
    payload_filter: Callable[[Any, MessageContext], bool] | None = None
    model_filter: Callable[[Any, MessageContext], bool] | None = None
    mapper: Callable[[Any, MessageContext], Any] | None = None


@dataclass
class HttpRouteSpec:
    """
    HTTP endpoint that schedules a workflow when a request arrives.

    Attributes:
        path: FastAPI path to mount (e.g., "/blog/start").
        handler_fn: Bound workflow callable to run (method or function).
        method: HTTP method (default: POST).
        request_model: Optional schema for request validation. If omitted and
            `handler_fn` is decorated with `@http_router`, the decorator's first
            schema is used; otherwise `dict`.
        summary: Optional OpenAPI summary.
        tags: Optional OpenAPI tags.
        response_model: Optional Pydantic response model for docs.
    """

    path: str
    handler_fn: Callable[..., Any]
    method: str = "POST"
    request_model: Optional[Type[Any]] = None
    summary: Optional[str] = None
    tags: Optional[List[str]] = None
    response_model: Optional[Type[Any]] = None
