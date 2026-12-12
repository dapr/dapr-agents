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

from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


class A2AServerConfig(BaseModel):
    """Settings for the A2A server that ``AgentRunner.serve(a2a=...)`` mounts."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    card: Optional[Any] = Field(
        default=None,
        description=(
            "An ``a2a.types.AgentCard`` to serve as is. When omitted, a card is "
            "generated from the agent's name, role and goal."
        ),
    )
    url: str = Field(
        default="http://localhost:8001",
        description=(
            "Public base URL of this service. The generated card advertises "
            "``url + rpc_path`` as the JSON-RPC endpoint."
        ),
    )
    rpc_path: str = Field(
        default="/a2a",
        description="HTTP path of the A2A JSON-RPC endpoint.",
    )
    version: str = Field(
        default="1.0.0",
        description="Agent version written on the generated card.",
    )
    streaming: bool = Field(
        default=False,
        description=(
            "Run each task through ``AgentRunner.run_stream`` and send the "
            "agent's text to the A2A client while it is produced. The agent "
            "streaming that this uses is alpha."
        ),
    )
    stream_drain_seconds: float = Field(
        default=5.0,
        ge=0,
        description=(
            "With ``streaming``: how long to wait for the last chunks after "
            "the workflow is finished."
        ),
    )
    poll_interval_seconds: float = Field(
        default=1.0,
        gt=0,
        description="How often the workflow state is read while a task runs.",
    )
    task_key_prefix: str = Field(
        default="a2a:task:",
        description="Key prefix for A2A tasks in the agent's state store.",
    )
