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

from pydantic import BaseModel, ConfigDict, Field, StrictStr

from dapr_agents.skills._constants import (
    LOAD_SKILL_TOOL_NAME,
    READ_SKILL_RESOURCE_TOOL_NAME,
)
from dapr_agents.skills.errors import SkillAccessError
from dapr_agents.tool.base import AgentTool


class LoadSkillArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: StrictStr


class ReadSkillResourceArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: StrictStr
    path: StrictStr


class LoadSkillResult(BaseModel):
    """Structured model-facing result returned by ``load_skill``."""

    model_config = ConfigDict(extra="forbid")

    name: StrictStr = Field(description="Name of the skill.")
    instructions: StrictStr = Field(description="Instructions for the skill.")
    available_resources: list[StrictStr] = Field(
        default_factory=list,
        description="Relative paths of resources that can be read for the skill.",
    )


class ReadSkillResourceResult(BaseModel):
    """Structured model-facing result returned by ``read_skill_resource``."""

    model_config = ConfigDict(extra="forbid")

    name: StrictStr = Field(description="Name of the skill containing the resource.")
    path: StrictStr = Field(
        description="Relative path of the resource within the skill."
    )
    media_type: StrictStr = Field(description="Media type of the resource content.")
    encoding: StrictStr = Field(
        default="utf-8",
        description="Character encoding of the content; defaults to UTF-8.",
    )
    content: StrictStr = Field(description="Text content of the resource.")


def _skill_tool_placeholder(**_: Any) -> None:
    raise SkillAccessError()


def build_skill_tools() -> tuple[AgentTool, AgentTool]:
    """Build the model-facing tools routed by the durable skill runtime."""
    return (
        AgentTool(
            name=LOAD_SKILL_TOOL_NAME,
            description="Activate a skill and return its instructions and resources.",
            args_model=LoadSkillArguments,
            func=_skill_tool_placeholder,
        ),
        AgentTool(
            name=READ_SKILL_RESOURCE_TOOL_NAME,
            description="Read a UTF-8 text resource from an activated skill.",
            args_model=ReadSkillResourceArguments,
            func=_skill_tool_placeholder,
        ),
    )
