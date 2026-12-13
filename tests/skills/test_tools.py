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

import pytest

from dapr_agents.skills import SkillAccessError
from dapr_agents.skills._tools import _skill_tool_placeholder, build_skill_tools


def test_skill_tools_have_stable_names_and_argument_schemas() -> None:
    """Model-facing skill tool names and input fields are part of the stable contract."""
    load_tool, read_tool = build_skill_tools()

    load_schema = load_tool.args_model.model_json_schema()
    read_schema = read_tool.args_model.model_json_schema()

    assert load_tool.name == "load_skill"
    assert read_tool.name == "read_skill_resource"
    assert load_schema["description"] == (
        "Arguments accepted by the model-facing load_skill tool."
    )
    assert load_schema["properties"]["name"]["description"] == (
        "Name of the available skill to activate."
    )
    assert set(load_schema["properties"]) == {"name"}
    assert read_schema["description"] == (
        "Arguments accepted by the model-facing read_skill_resource tool."
    )
    assert read_schema["properties"]["name"]["description"] == (
        "Name of the activated skill."
    )
    assert read_schema["properties"]["path"]["description"] == (
        "Relative resource path listed in the activated skill's `available_resources` "
        "list."
    )
    assert set(read_schema["properties"]) == {"name", "path"}


def test_skill_tool_placeholder_fails_closed() -> None:
    with pytest.raises(SkillAccessError):
        _skill_tool_placeholder()
