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

from typing import Any, Sequence

from pydantic import BaseModel, ConfigDict, Field, StrictStr

from dapr_agents.skills._constants import (
    LOAD_SKILL_TOOL_NAME,
    READ_SKILL_RESOURCE_TOOL_NAME,
    SKILL_TOOL_NAMES,
)
from dapr_agents.skills.errors import SkillAccessError
from dapr_agents.tool.base import AgentTool


def _normalize_tool_name(name: str) -> str:
    """Normalize a name the same way ``AgentToolExecutor`` does."""
    return name.lower().replace(" ", "").replace("_", "")


def _validate_skill_tool_conflicts(tools: Sequence[Any]) -> None:
    """Reject user tools that normalize to reserved skill tool names."""
    reserved_names = {_normalize_tool_name(name) for name in SKILL_TOOL_NAMES}
    for tool in tools:
        tool_name = getattr(tool, "name", None)
        if not isinstance(tool_name, str):
            tool_name = getattr(tool, "__name__", None)
        if (
            isinstance(tool_name, str)
            and _normalize_tool_name(tool_name) in reserved_names
        ):
            raise ValueError(
                f"Tool '{tool_name}' conflicts with reserved skill tool names."
            )


class LoadSkillArguments(BaseModel):
    """Arguments accepted by the model-facing load_skill tool."""

    model_config = ConfigDict(extra="forbid")

    name: StrictStr = Field(description="Name of the available skill to activate.")


class ReadSkillResourceArguments(BaseModel):
    """Arguments accepted by the model-facing read_skill_resource tool."""

    model_config = ConfigDict(extra="forbid")

    name: StrictStr = Field(description="Name of the activated skill.")
    path: StrictStr = Field(
        description=(
            "Relative resource path listed in the activated skill's "
            "`available_resources` list."
        )
    )


class LoadSkillResult(BaseModel):
    """Structured result returned by the model-facing load_skill tool."""

    model_config = ConfigDict(extra="forbid")

    name: StrictStr = Field(description="Name of the skill.")
    instructions: StrictStr = Field(description="Instructions for the skill.")
    available_resources: list[StrictStr] = Field(
        default_factory=list,
        description="Relative paths of resources that can be read for the skill.",
    )


class ReadSkillResourceResult(BaseModel):
    """Structured result returned by the model-facing read_skill_resource tool."""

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
    """Placeholder callable; the skill runtime performs dispatch."""
    raise SkillAccessError()


def build_skill_tools() -> tuple[AgentTool, AgentTool]:
    """Build the model-facing tools routed by the skill runtime."""
    return (
        AgentTool(
            name=LOAD_SKILL_TOOL_NAME,
            description=(
                "Activate an available skill and return its instructions and "
                "available resource paths."
            ),
            args_model=LoadSkillArguments,
            func=_skill_tool_placeholder,
        ),
        AgentTool(
            name=READ_SKILL_RESOURCE_TOOL_NAME,
            description="Read the UTF-8 text content of a resource from an activated skill.",
            args_model=ReadSkillResourceArguments,
            func=_skill_tool_placeholder,
        ),
    )
