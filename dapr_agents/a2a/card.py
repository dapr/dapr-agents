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

from typing import Any

from a2a.types.a2a_pb2 import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
)

from dapr_agents.a2a.config import A2AServerConfig

_TEXT_MODES = ["text/plain"]


def build_agent_card(agent: Any, config: A2AServerConfig) -> AgentCard:
    """
    Build an Agent Card from the agent's ``name``, ``role`` and ``goal``.

    Args:
        agent: The durable agent that is served.
        config: A2A server settings (base URL, RPC path, version).

    Returns:
        A card with one skill, text in and text out. The card says that the
        agent streams when ``config.streaming`` is set.
    """
    name = str(getattr(agent, "name", "") or "dapr-agent")
    profile = getattr(agent, "profile", None)
    role = str(getattr(profile, "role", "") or "Assistant")
    goal = str(getattr(profile, "goal", "") or "")
    description = goal or role

    return AgentCard(
        name=name,
        description=description,
        version=config.version,
        supported_interfaces=[
            AgentInterface(
                url=config.url.rstrip("/") + config.rpc_path,
                protocol_binding="JSONRPC",
                protocol_version="1.0",
            )
        ],
        capabilities=AgentCapabilities(
            streaming=config.streaming, push_notifications=False
        ),
        default_input_modes=_TEXT_MODES,
        default_output_modes=_TEXT_MODES,
        skills=[
            AgentSkill(
                id=name.replace(" ", "-").lower(),
                name=role,
                description=description,
                tags=["dapr-agents"],
            )
        ],
    )
