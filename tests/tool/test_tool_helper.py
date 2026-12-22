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

"""Tests for ToolHelper.infer_func_schema."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, List, Literal, TypedDict, Unpack

import pytest
from pydantic import Field, ValidationError

from dapr_agents import tool
from dapr_agents.tool.utils.tool import ToolHelper
from dapr_agents.types import ToolError


@dataclass
class SearchFilter:
    tag: str


def sample_func(a: int, b: str = "x"):
    """A sample function with parameters."""
    return a


def future_annotated_func(
    tags: List[str],
    order: Literal["asc", "desc"] = "asc",
    search_filter: SearchFilter | None = None,
) -> str:
    """A function using PEP 563 postponed annotations and module-scoped types."""
    return f"{tags}:{order}:{search_filter}"


def annotated_func(
    city: Annotated[str, Field(description="City name")],
    count: Annotated[int, Field(ge=1)] = 1,
) -> str:
    """A function whose parameters carry Annotated Field metadata."""
    return f"{city}:{count}"


def test_infer_func_schema_uses_provided_name():
    model = ToolHelper.infer_func_schema(sample_func, name="MyCustomModel")
    assert model.__name__ == "MyCustomModel"


def test_infer_func_schema_default_name_not_last_param():
    model = ToolHelper.infer_func_schema(sample_func)
    assert model.__name__ == "sample_funcModel"


def test_infer_func_schema_fields_still_correct():
    model = ToolHelper.infer_func_schema(sample_func)
    assert set(model.model_fields) == {"a", "b"}


def test_infer_func_schema_resolves_postponed_annotations():
    model = ToolHelper.infer_func_schema(future_annotated_func)
    assert set(model.model_fields) == {"tags", "order", "search_filter"}
    instance = model(tags=["a", "b"], order="desc", search_filter={"tag": "release"})
    assert instance.tags == ["a", "b"]
    assert instance.order == "desc"
    assert instance.search_filter == SearchFilter(tag="release")

    wrapped = tool(future_annotated_func)
    schema = wrapped.to_function_call()
    props = schema["function"]["parameters"]["properties"]
    assert set(props) == {"tags", "order", "search_filter"}


def test_infer_func_schema_keeps_annotated_metadata():
    model = ToolHelper.infer_func_schema(annotated_func)
    props = model.model_json_schema()["properties"]
    assert props["city"]["description"] == "City name"
    assert props["count"]["minimum"] == 1
    assert props["count"]["default"] == 1

    assert model(city="Oslo").count == 1
    with pytest.raises(ValidationError):
        model(city="Oslo", count=0)

    wrapped = tool(annotated_func)
    schema = wrapped.to_function_call()
    wrapped_props = schema["function"]["parameters"]["properties"]
    assert wrapped_props["city"]["description"] == "City name"


def var_args_func(query: str, limit: int = 5, *args, **kwargs):
    """Search with pass-through options."""
    return query, limit, args, kwargs


def test_infer_func_schema_skips_var_positional_and_var_keyword():
    # `*args`/`**kwargs` used to become required string fields, so a model
    # could never call a tool declared as `def f(query, **kwargs)`
    model = ToolHelper.infer_func_schema(var_args_func)
    schema = model.model_json_schema()
    assert list(schema["properties"]) == ["query", "limit"]
    assert schema["required"] == ["query"]

    wrapped = tool(var_args_func)
    assert wrapped.run(query="oslo") == ("oslo", 5, (), {})


def test_var_keyword_extras_reach_the_function():
    wrapped = tool(var_args_func)
    assert wrapped.run(query="oslo", region="eu", tag=None) == (
        "oslo",
        5,
        (),
        {"region": "eu", "tag": None},
    )


def only_kwargs(**kwargs):
    """Return whatever was passed."""
    return kwargs


def test_kwargs_only_function_has_no_properties_and_forwards_extras():
    schema = ToolHelper.infer_func_schema(only_kwargs).model_json_schema()
    assert schema["properties"] == {}
    assert "required" not in schema

    wrapped = tool(only_kwargs)
    assert wrapped.run(a=1) == {"a": 1}
    assert wrapped.run() == {}


def test_extra_keys_are_still_ignored_without_var_keyword():
    assert tool(sample_func).run(a=1, unknown=2) == 1


def typed_kwargs(name: str, **counts: int):
    """Return the counts."""
    return counts


def test_annotated_var_keyword_validates_the_extra_values():
    wrapped = tool(typed_kwargs)
    assert wrapped.run(name="a", x=1, y="2") == {"x": 1, "y": 2}
    with pytest.raises(ToolError):
        wrapped.run(name="a", x="many")


class SearchOptions(TypedDict, total=False):
    region: str
    limit: int


def unpacked_kwargs(**options: Unpack[SearchOptions]):
    """Return the options."""
    return options


def test_unpacked_typed_dict_is_not_used_as_the_value_type():
    assert tool(unpacked_kwargs).run(region="eu", limit=3) == {
        "region": "eu",
        "limit": 3,
    }


@pytest.mark.parametrize("tool_format", ["openai", "dapr", "claude"])
@pytest.mark.parametrize(
    ("func", "expected"),
    [(var_args_func, True), (typed_kwargs, {"type": "integer"})],
)
def test_formatted_tool_allows_the_extra_keys(func, expected, tool_format):
    formatted = ToolHelper.format_tool(func, tool_format=tool_format)
    if tool_format == "claude":
        parameters = formatted["input_schema"]
    else:
        # `additionalProperties` other than False is only valid without strict mode
        assert not formatted["function"].get("strict")
        parameters = formatted["function"]["parameters"]
    assert parameters["additionalProperties"] == expected


@pytest.mark.parametrize("tool_format", ["openai", "dapr"])
def test_formatted_tool_has_no_additional_properties_without_var_keyword(tool_format):
    formatted = ToolHelper.format_tool(sample_func, tool_format=tool_format)
    assert "additionalProperties" not in formatted["function"]["parameters"]
