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
Opt-in A2A (Agent2Agent) server for a ``DurableAgent``.

Needs the ``a2a`` extra: ``pip install "dapr-agents[a2a]"``.
"""

from dapr_agents.a2a.card import build_agent_card
from dapr_agents.a2a.config import A2AServerConfig
from dapr_agents.a2a.executor import DurableAgentExecutor
from dapr_agents.a2a.server import mount_a2a_routes
from dapr_agents.a2a.task_store import DaprStateTaskStore

__all__ = [
    "A2AServerConfig",
    "DaprStateTaskStore",
    "DurableAgentExecutor",
    "build_agent_card",
    "mount_a2a_routes",
]
