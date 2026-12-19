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

import logging
from typing import Any, Union

from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import (
    add_a2a_routes_to_fastapi,
    create_agent_card_routes,
    create_jsonrpc_routes,
)
from a2a.server.tasks import InMemoryTaskStore, TaskStore
from fastapi import FastAPI

from dapr_agents.a2a.card import build_agent_card
from dapr_agents.a2a.config import A2AServerConfig
from dapr_agents.a2a.executor import DurableAgentExecutor
from dapr_agents.a2a.task_store import DaprStateTaskStore

logger = logging.getLogger(__name__)


def mount_a2a_routes(
    *,
    fastapi_app: FastAPI,
    runner: Any,
    agent: Any,
    config: Union[bool, A2AServerConfig] = True,
) -> None:
    """
    Mount an Agent Card and an A2A JSON-RPC endpoint for a durable agent.

    Args:
        fastapi_app: The application that ``AgentRunner.serve`` builds.
        runner: The ``AgentRunner`` that hosts the agent.
        agent: The durable agent to expose.
        config: ``True`` for the defaults, or an ``A2AServerConfig``.
    """
    settings = config if isinstance(config, A2AServerConfig) else A2AServerConfig()
    card = settings.card or build_agent_card(agent, settings)

    executor = DurableAgentExecutor(
        runner=runner,
        agent=agent,
        poll_interval_seconds=settings.poll_interval_seconds,
        streaming=settings.streaming,
        stream_drain_seconds=settings.stream_drain_seconds,
    )

    state_store = getattr(agent, "state_store", None)
    task_store: TaskStore
    if state_store is None:
        logger.warning(
            f"Agent '{card.name}' has no state store; A2A tasks are kept in "
            "memory and are lost on restart."
        )
        task_store = InMemoryTaskStore()
    else:
        task_store = DaprStateTaskStore(
            store=state_store,
            workflow_client=runner.workflow_client(),
            is_active=executor.is_active,
            key_prefix=settings.task_key_prefix,
        )

    handler = DefaultRequestHandler(
        agent_executor=executor,
        task_store=task_store,
        agent_card=card,
    )
    add_a2a_routes_to_fastapi(
        fastapi_app,
        agent_card_routes=create_agent_card_routes(card),
        jsonrpc_routes=create_jsonrpc_routes(handler, rpc_url=settings.rpc_path),
    )
    logger.info(f"Mounted A2A endpoint at {settings.rpc_path} for '{card.name}'")
