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

"""Tests for StructureHandler.enforce_strict_json_schema with discriminated unions."""

import json
from typing import Annotated, List, Literal, Optional, Union

import pytest
from pydantic import BaseModel, Field

from dapr_agents.llm.utils.structure import StructureHandler


class _Search(BaseModel):
    action: Literal["search"]
    query: str


class _Answer(BaseModel):
    action: Literal["answer"] = "answer"
    text: str


_Action = Annotated[Union[_Search, _Answer], Field(discriminator="action")]


class _Step(BaseModel):
    step: _Action


class _Plan(BaseModel):
    steps: List[_Action]
    fallback: Optional[_Action] = None


def _assert_strict_variants(variants):
    assert [v["title"] for v in variants] == ["_Search", "_Answer"]
    for variant in variants:
        assert variant["type"] == "object"
        assert variant["additionalProperties"] is False
        assert set(variant["required"]) == set(variant["properties"])
        assert all("default" not in p for p in variant["properties"].values())


class TestEnforceStrictJsonSchemaDiscriminatedUnion:
    def test_discriminated_union_field_is_inlined_as_any_of(self):
        schema = StructureHandler.enforce_strict_json_schema(_Step.model_json_schema())

        step = schema["properties"]["step"]
        assert "oneOf" not in step
        assert "discriminator" not in step
        _assert_strict_variants(step["anyOf"])
        assert "$defs" not in schema
        assert "$ref" not in json.dumps(schema)

    def test_discriminated_union_inside_list_and_optional(self):
        schema = StructureHandler.enforce_strict_json_schema(_Plan.model_json_schema())

        _assert_strict_variants(schema["properties"]["steps"]["items"]["anyOf"])

        fallback = schema["properties"]["fallback"]
        assert "default" not in fallback
        assert fallback["anyOf"][1] == {"type": "null"}
        _assert_strict_variants(fallback["anyOf"][0]["anyOf"])

        assert set(schema["required"]) == {"steps", "fallback"}
        assert "$ref" not in json.dumps(schema)

    def test_generate_request_json_mode_emits_resolvable_schema(self):
        params = StructureHandler.generate_request(
            _Step, "openai", structured_mode="json"
        )
        schema = params["response_format"]["json_schema"]["schema"]

        assert "$ref" not in json.dumps(schema)
        assert "oneOf" not in json.dumps(schema)
        _assert_strict_variants(schema["properties"]["step"]["anyOf"])

    def test_plain_union_is_unchanged(self):
        class _Plain(BaseModel):
            value: Union[_Search, _Answer]

        schema = StructureHandler.enforce_strict_json_schema(_Plain.model_json_schema())

        _assert_strict_variants(schema["properties"]["value"]["anyOf"])

    def test_one_of_next_to_any_of_raises(self):
        schema = {
            "oneOf": [{"type": "string"}, {"type": "integer"}],
            "anyOf": [{"type": "integer"}, {"type": "null"}],
        }

        with pytest.raises(ValueError, match="'oneOf' and 'anyOf'"):
            StructureHandler.enforce_strict_json_schema(schema)
