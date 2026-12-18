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

"""Tests for StructureHandler error enrichment, JSON repair, and validate_response.

The enriched error messages and JSON repair heuristics protect against the
class of orchestration failure where the LLM emits structured output that
needs minor cleanup (markdown fences, prose wrap) or where the failure
needs to surface enough context to diagnose without unwrapping multiple
nested workflow activity errors.
"""

from typing import Annotated, Any, List, Optional, Union
from unittest.mock import MagicMock

import inspect
import json
import pytest
from pydantic import BaseModel, ConfigDict, Field

from dapr_agents.llm.utils.structure import StructureHandler, _repair_json_content
from dapr_agents.types.exceptions import StructureError
from dapr_agents.workflow.utils.activities import (
    build_llm_params,
    convert_result,
    validate_result,
)


def _message(content=None, tool_calls=None, refusal=None):
    msg = MagicMock()
    msg.content = content
    msg.tool_calls = tool_calls
    msg.refusal = refusal
    return msg


class _SingleField(BaseModel):
    summary: str = Field(...)


class TestRepairJsonContent:
    def test_returns_empty_string_for_empty_input(self):
        assert _repair_json_content("") == ""
        assert _repair_json_content("   \n  ") == ""

    def test_returns_empty_string_when_no_json_braces_present(self):
        assert _repair_json_content("hello world") == ""

    def test_strips_markdown_code_fences_with_language_tag(self):
        text = '```json\n{"summary": "ok"}\n```'
        repaired = _repair_json_content(text)
        assert repaired == '{"summary": "ok"}'

    def test_strips_markdown_code_fences_without_language_tag(self):
        text = '```\n{"summary": "ok"}\n```'
        repaired = _repair_json_content(text)
        assert repaired == '{"summary": "ok"}'

    def test_strips_leading_prose_before_json_object(self):
        text = 'Here is your response: {"summary": "ok"} hope this helps!'
        repaired = _repair_json_content(text)
        assert repaired == '{"summary": "ok"}'

    def test_handles_array_payload(self):
        text = "Some prose [1, 2, 3] trailing text"
        repaired = _repair_json_content(text)
        assert repaired == "[1, 2, 3]"

    def test_picks_object_when_object_appears_before_array(self):
        text = '{"k": [1]} extra'
        repaired = _repair_json_content(text)
        assert repaired == '{"k": [1]}'

    def test_ignores_braces_inside_string_literals(self):
        text = '{"note": "} fake closer"} trailing'
        repaired = _repair_json_content(text)
        assert repaired == '{"note": "} fake closer"}'

    def test_returns_truncated_content_when_unbalanced(self):
        text = 'prose {"a": 1, "b":'  # unbalanced
        repaired = _repair_json_content(text)
        assert repaired
        assert repaired.startswith("{")

    def test_returns_empty_string_when_repair_yields_input_unchanged(self):
        # Already-clean braces with no fences/prose: no repair needed.
        text = '{"summary": "ok"}'
        assert _repair_json_content(text) == ""


class TestExtractStructuredResponseErrors:
    def test_json_mode_empty_content_names_provider_and_tool_call_state(self):
        msg = _message(content=None, tool_calls=None)
        with pytest.raises(StructureError) as exc_info:
            StructureHandler.extract_structured_response(msg, "openai", "json")
        text = str(exc_info.value)
        assert "No content found for structured_mode='json'" in text
        assert "provider='openai'" in text
        assert "tool_calls_present=False" in text

    def test_json_mode_empty_content_with_tool_calls_hints_at_root_cause(self):
        tool_calls = [MagicMock()]
        msg = _message(content=None, tool_calls=tool_calls)
        with pytest.raises(StructureError) as exc_info:
            StructureHandler.extract_structured_response(msg, "openai", "json")
        text = str(exc_info.value)
        assert "tool_calls_present=True" in text
        # Should suggest the symmetric mode or removing tools.
        assert "function_call" in text or "tools" in text

    def test_json_mode_refusal_includes_refusal_text(self):
        msg = _message(content=None, refusal="I cannot comply.")
        with pytest.raises(StructureError) as exc_info:
            StructureHandler.extract_structured_response(msg, "openai", "json")
        assert "I cannot comply" in str(exc_info.value)

    def test_function_call_mode_no_tool_calls_names_provider(self):
        msg = _message(content=None, tool_calls=None)
        with pytest.raises(StructureError) as exc_info:
            StructureHandler.extract_structured_response(msg, "openai", "function_call")
        text = str(exc_info.value)
        assert "No tool_calls found for structured_mode='function_call'" in text
        assert "provider='openai'" in text
        assert "content_present=False" in text

    def test_json_mode_repairs_fenced_content(self):
        msg = _message(content='```json\n{"summary": "hi"}\n```')
        result = StructureHandler.extract_structured_response(msg, "openai", "json")
        assert result == {"summary": "hi"}

    def test_json_mode_repairs_prose_wrapped_content(self):
        msg = _message(content='Here you go: {"summary": "hi"} cheers')
        result = StructureHandler.extract_structured_response(msg, "openai", "json")
        assert result == {"summary": "hi"}

    def test_json_mode_clean_content_parses_without_repair(self):
        msg = _message(content='{"summary": "hi"}')
        result = StructureHandler.extract_structured_response(msg, "openai", "json")
        assert result == {"summary": "hi"}


class TestValidateResponse:
    def test_validates_clean_json_string(self):
        result = StructureHandler.validate_response('{"summary": "ok"}', _SingleField)
        assert result.summary == "ok"

    def test_validates_dict(self):
        result = StructureHandler.validate_response({"summary": "ok"}, _SingleField)
        assert result.summary == "ok"

    def test_repairs_fenced_json_string_before_validating(self):
        result = StructureHandler.validate_response(
            '```json\n{"summary": "ok"}\n```', _SingleField
        )
        assert result.summary == "ok"

    def test_raises_structure_error_for_list_input(self):
        with pytest.raises(StructureError) as exc_info:
            StructureHandler.validate_response([], _SingleField)
        text = str(exc_info.value)
        assert "_SingleField" in text
        assert "list" in text

    def test_raises_structure_error_for_none_input(self):
        with pytest.raises(StructureError) as exc_info:
            StructureHandler.validate_response(None, _SingleField)
        assert "NoneType" in str(exc_info.value)

    def test_raises_structure_error_for_unparseable_string(self):
        with pytest.raises(StructureError) as exc_info:
            StructureHandler.validate_response("not json", _SingleField)
        text = str(exc_info.value)
        assert "_SingleField" in text
        assert "not parseable as JSON" in text


class _Alpha(BaseModel):
    alpha: int = Field(...)


class _StrictAlpha(BaseModel):
    model_config = ConfigDict(extra="forbid")
    alpha: int = Field(...)


class _Beta(BaseModel):
    beta: str = Field(...)


class _DefaultedBase(BaseModel):
    x: int = 0


class _DefaultedExtended(BaseModel):
    x: int = 0
    extra: str = "yes"


class TestResolvePydanticModels:
    def test_resolves_typing_and_pep604_unions(self):
        assert StructureHandler.resolve_all_pydantic_models(Union[_Alpha, _Beta]) == [
            _Alpha,
            _Beta,
        ]
        assert StructureHandler.resolve_all_pydantic_models(_Alpha | _Beta) == [
            _Alpha,
            _Beta,
        ]
        assert StructureHandler.resolve_response_model(_Alpha | _Beta) is None

    def test_resolves_optional_and_pep604_none_unions(self):
        assert StructureHandler.resolve_all_pydantic_models(Optional[_Alpha]) == [
            _Alpha
        ]
        assert StructureHandler.resolve_all_pydantic_models(_Alpha | None) == [_Alpha]
        assert StructureHandler.resolve_response_model(_Alpha | None) is _Alpha

    def test_resolves_annotated_and_nested_container_models(self):
        assert (
            StructureHandler.resolve_response_model(Annotated[_Alpha, "meta"] | None)
            is _Alpha
        )
        assert (
            StructureHandler.resolve_response_model(list[Annotated[_Alpha, "meta"]])
            is _Alpha
        )
        # Union-wrapped containers are not flattened to a bare element model so
        # callers like resolve_response_model do not lose list container info.
        assert StructureHandler.resolve_all_pydantic_models(list[_Alpha] | None) == []
        assert StructureHandler.resolve_response_model(Optional[list[_Alpha]]) is None

    def test_generate_request_wraps_optional_list_of_models_as_iterable_schema(self):
        for annotation in (Optional[list[_Alpha]], list[_Alpha] | None):
            fc_params = StructureHandler.generate_request(
                annotation, "openai", structured_mode="function_call"
            )
            fn = fc_params["tools"][0]["function"]
            assert fn["name"] == "Iterable_Alpha"
            assert fn["parameters"]["properties"]["objects"]["type"] == "array"

            json_params = StructureHandler.generate_request(
                annotation, "openai", structured_mode="json"
            )
            schema = json_params["response_format"]["json_schema"]["schema"]
            assert schema["properties"]["objects"]["type"] == "array"

        with pytest.raises(TypeError):
            StructureHandler.generate_request(
                list[_Alpha] | str, "openai", structured_mode="function_call"
            )


class TestValidateAgainstSignature:
    def test_union_falls_through_to_matching_second_model(self):
        for expected in (Union[_Alpha, _Beta], _Alpha | _Beta):
            assert StructureHandler.validate_against_signature(
                {"beta": "hello"}, expected
            ) == {"beta": "hello"}
            assert StructureHandler.validate_against_signature(
                '{"beta": "world"}', expected
            ) == {"beta": "world"}

    def test_union_prefers_exact_model_instance_match(self):
        instance = _DefaultedExtended(x=5, extra="kept")
        assert StructureHandler.validate_against_signature(
            instance, _DefaultedBase | _DefaultedExtended
        ) == {"x": 5, "extra": "kept"}

    def test_single_model_accepts_model_instance_and_raises_type_error_on_invalid(self):
        assert StructureHandler.validate_against_signature(_Alpha(alpha=7), _Alpha) == {
            "alpha": 7
        }
        with pytest.raises(TypeError):
            StructureHandler.validate_against_signature({"wrong": 1}, _Alpha)

    def test_union_raises_type_error_when_all_models_fail(self):
        with pytest.raises(TypeError):
            StructureHandler.validate_against_signature(
                {"neither": True}, Union[_Alpha, _Beta]
            )

    def test_union_error_preserves_distinct_generic_variant_keys(self):
        with pytest.raises(TypeError) as exc_info:
            StructureHandler.validate_against_signature(
                "not a list", list[_Alpha] | list[_Beta]
            )
        message = str(exc_info.value)
        assert "_Alpha" in message
        assert "_Beta" in message

    def test_union_model_precedence_over_str_and_dict_regardless_of_order(self):
        # Models are tried before str/dict so JSON strings and dumped dicts from
        # convert_result() still validate into Pydantic models regardless of order.
        assert StructureHandler.validate_against_signature(
            '{"alpha": 9}', str | _Alpha
        ) == {"alpha": 9}
        assert (
            StructureHandler.validate_against_signature("plain text", str | _Alpha)
            == "plain text"
        )
        assert StructureHandler.validate_against_signature(
            {"alpha": 1, "other": 2}, dict[str, Any] | _Alpha
        ) == {"alpha": 1}
        assert StructureHandler.validate_against_signature(
            {"alpha": 1, "other": 2}, dict[str, Any] | _StrictAlpha
        ) == {"alpha": 1, "other": 2}

    def test_optional_and_mixed_model_unions_accept_non_model_variants(self):
        assert (
            StructureHandler.validate_against_signature(None, Optional[_Alpha]) is None
        )
        assert StructureHandler.validate_against_signature(None, _Alpha | None) is None
        assert StructureHandler.validate_against_signature(
            {"alpha": 3}, _Alpha | None
        ) == {"alpha": 3}
        assert (
            StructureHandler.validate_against_signature("plain text", _Alpha | str)
            == "plain text"
        )
        assert StructureHandler.validate_against_signature(
            '{"alpha": 9}', _Alpha | str
        ) == {"alpha": 9}
        with pytest.raises(TypeError):
            StructureHandler.validate_against_signature(123, _Alpha | None)

    def test_list_and_tuple_of_models_validate_each_item(self):
        expected_list = [{"alpha": 1}, {"alpha": 2}]
        assert (
            StructureHandler.validate_against_signature(
                [{"alpha": 1}, {"alpha": 2}], List[_Alpha]
            )
            == expected_list
        )
        assert (
            StructureHandler.validate_against_signature(
                [_Alpha(alpha=1), _Alpha(alpha=2)], list[_Alpha]
            )
            == expected_list
        )
        assert (
            StructureHandler.validate_against_signature(
                '```json\n[{"alpha": 1}, {"alpha": 2}]\n```', list[_Alpha]
            )
            == expected_list
        )
        tuple_homog = StructureHandler.validate_against_signature(
            [{"alpha": 1}], tuple[_Alpha, ...]
        )
        assert tuple_homog == ({"alpha": 1},)
        assert isinstance(tuple_homog, tuple)
        assert StructureHandler.validate_against_signature([], list[_Alpha]) == []
        assert (
            StructureHandler.validate_against_signature(None, list[_Alpha] | None)
            is None
        )
        assert StructureHandler.validate_against_signature(
            [{"alpha": 4}], list[_Alpha] | None
        ) == [{"alpha": 4}]
        with pytest.raises(TypeError):
            StructureHandler.validate_against_signature([{"wrong": 1}], list[_Alpha])
        with pytest.raises(TypeError):
            StructureHandler.validate_against_signature(123, list[_Alpha])

    def test_fixed_length_model_tuples_return_dumped_dicts(self):
        # Heterogeneous model tuples validate element-wise and dump models to JSON-serializable dicts.
        hetero = StructureHandler.validate_against_signature(
            (_Alpha(alpha=1), _Beta(beta="two")), tuple[_Alpha, _Beta]
        )
        assert hetero == ({"alpha": 1}, {"beta": "two"})
        assert json.loads(json.dumps(hetero)) == [{"alpha": 1}, {"beta": "two"}]

        assert StructureHandler.validate_against_signature(
            '[{"alpha": 3}, {"beta": "four"}]', tuple[_Alpha, _Beta]
        ) == ({"alpha": 3}, {"beta": "four"})

        # Mixed model + primitive and single-element fixed tuples also dump model elements.
        assert StructureHandler.validate_against_signature(
            (_Alpha(alpha=5), "label"), tuple[_Alpha, str]
        ) == ({"alpha": 5}, "label")
        assert StructureHandler.validate_against_signature(
            (_Alpha(alpha=6),), tuple[_Alpha]
        ) == ({"alpha": 6},)

        # Wrong length or invalid element raises TypeError.
        with pytest.raises(TypeError, match="2-item tuple"):
            StructureHandler.validate_against_signature(
                [{"alpha": 1}], tuple[_Alpha, _Beta]
            )
        with pytest.raises(TypeError, match="tuple item 1"):
            StructureHandler.validate_against_signature(
                [{"alpha": 1}, {"wrong": 2}], tuple[_Alpha, _Beta]
            )

    def test_sequences_of_union_optional_and_tuple_models_return_dumped_dicts(self):
        union_list = StructureHandler.validate_against_signature(
            [_Alpha(alpha=1), _Beta(beta="two")], list[_Alpha | _Beta]
        )
        assert union_list == [{"alpha": 1}, {"beta": "two"}]
        assert json.loads(json.dumps(union_list)) == [{"alpha": 1}, {"beta": "two"}]

        assert StructureHandler.validate_against_signature(
            '[{"alpha": 3}, {"beta": "four"}]', list[Union[_Alpha, _Beta]]
        ) == [{"alpha": 3}, {"beta": "four"}]

        optional_list = StructureHandler.validate_against_signature(
            [_Alpha(alpha=5), None], list[Optional[_Alpha]]
        )
        assert optional_list == [{"alpha": 5}, None]
        assert json.loads(json.dumps(optional_list)) == [{"alpha": 5}, None]

        tuple_list = StructureHandler.validate_against_signature(
            [(_Alpha(alpha=6), "tag")], list[tuple[_Alpha, str]]
        )
        assert tuple_list == [({"alpha": 6}, "tag")]
        assert json.loads(json.dumps(tuple_list)) == [[{"alpha": 6}, "tag"]]

        union_tuple = StructureHandler.validate_against_signature(
            [_Alpha(alpha=7), _Beta(beta="eight")], tuple[_Alpha | _Beta, ...]
        )
        assert union_tuple == ({"alpha": 7}, {"beta": "eight"})
        assert isinstance(union_tuple, tuple)

        with pytest.raises(TypeError, match="item 1"):
            StructureHandler.validate_against_signature(
                [{"alpha": 1}, {"neither": True}], list[_Alpha | _Beta]
            )

    def test_pep604_primitive_union(self):
        assert StructureHandler.validate_against_signature("hi", str | int) == "hi"
        assert StructureHandler.validate_against_signature("42", int | str) == "42"
        assert StructureHandler.validate_against_signature(42, str | int) == 42
        with pytest.raises(TypeError):
            StructureHandler.validate_against_signature(["bad"], str | int)

    @pytest.mark.asyncio
    async def test_activity_validate_result_with_union_optional_and_list_models(self):
        def fn_union() -> _Alpha | _Beta: ...
        def fn_opt() -> _Alpha | None: ...
        def fn_list() -> list[_Alpha]: ...
        def fn_tuple() -> tuple[_Alpha, _Beta]: ...
        def fn_union_list() -> list[_Alpha | _Beta]: ...

        assert await validate_result({"beta": "ok"}, inspect.signature(fn_union)) == {
            "beta": "ok"
        }
        assert await validate_result(None, inspect.signature(fn_opt)) is None
        assert await validate_result(
            [_Alpha(alpha=10)], inspect.signature(fn_list)
        ) == [{"alpha": 10}]
        assert await validate_result(
            (_Alpha(alpha=11), _Beta(beta="pair")), inspect.signature(fn_tuple)
        ) == ({"alpha": 11}, {"beta": "pair"})
        assert await validate_result(
            [_Alpha(alpha=12), _Beta(beta="mix")], inspect.signature(fn_union_list)
        ) == [{"alpha": 12}, {"beta": "mix"}]

    @pytest.mark.asyncio
    async def test_activity_build_llm_params_and_convert_result_for_model_sequences(
        self,
    ):
        def fn_single() -> _Alpha: ...
        def fn_list() -> list[_Alpha]: ...
        def fn_tuple() -> tuple[_Alpha, ...]: ...
        def fn_opt_list() -> Optional[list[_Alpha]]: ...

        # Single-model activity keeps the model directly.
        single_params = build_llm_params(inspect.signature(fn_single), "hi", "json")
        assert single_params["response_format"] is _Alpha

        # Sequence-of-model activities wrap into IterableModel so the LLM returns a
        # collection, convert_result unwraps it to list[dict], and validate_result
        # preserves list vs tuple semantics.
        for fn, expected in [
            (fn_list, [{"alpha": 1}, {"alpha": 2}]),
            (fn_tuple, ({"alpha": 1}, {"alpha": 2})),
            (fn_opt_list, [{"alpha": 1}, {"alpha": 2}]),
        ]:
            sig = inspect.signature(fn)
            params = build_llm_params(sig, "list items", "json")
            fmt = params["response_format"]
            assert issubclass(fmt, BaseModel)
            assert fmt is not _Alpha
            assert "objects" in fmt.model_fields

            req = StructureHandler.generate_request(
                fmt, "openai", structured_mode="json"
            )
            assert (
                "objects"
                in req["response_format"]["json_schema"]["schema"]["properties"]
            )

            iterable_instance = fmt(objects=[_Alpha(alpha=1), _Alpha(alpha=2)])
            converted = convert_result(iterable_instance)
            assert converted == [{"alpha": 1}, {"alpha": 2}]
            validated = await validate_result(converted, sig)
            assert validated == expected
            assert type(validated) is type(expected)

            # Passing the IterableModel instance directly to validate_result also works.
            direct_validated = await validate_result(iterable_instance, sig)
            assert direct_validated == expected
            assert type(direct_validated) is type(expected)

        # Non-sequence single object dict is still rejected for list[Model].
        with pytest.raises(TypeError, match="Expected a sequence"):
            await validate_result({"alpha": 1}, inspect.signature(fn_list))
