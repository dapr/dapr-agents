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

import json
import logging
import types
from collections.abc import Iterable
from typing import (
    Annotated,
    Any,
    Dict,
    List,
    Literal,
    Optional,
    Type,
    TypeVar,
    Union,
    get_args,
    get_origin,
)

from pydantic import BaseModel, Field, TypeAdapter, ValidationError, create_model

from dapr_agents.tool.utils.function_calling import to_function_call_definition
from dapr_agents.types import (
    AssistantMessage,
    OAIJSONSchema,
    OAIResponseFormatSchema,
    StructureError,
)

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)
UNION_ORIGINS = (Union, types.UnionType)


class _IterableModelBase(BaseModel):
    """Internal marker base for Pydantic wrapper models created by create_iterable_model."""


def _repair_json_content(text: str) -> str:
    """Best-effort repair of LLM JSON content with common formatting flaws.

    Handles markdown code fences (```json ... ``` or ``` ... ```) and
    leading/trailing prose around a JSON object/array. Returns the
    repaired JSON-like string, or ``""`` if no useful repair could be
    applied (empty/whitespace input, no JSON brackets present, or the
    candidate is byte-identical to the input). Repairs are
    deterministic; callers must still attempt parsing on the result
    and surface the original failure if it still doesn't parse.
    """
    if not text:
        return ""
    stripped = text.strip()
    if not stripped:
        return ""

    # Strip markdown code fences (``` or ```json prefixes).
    if stripped.startswith("```"):
        first_newline = stripped.find("\n")
        after_open = (
            stripped[first_newline + 1 :] if first_newline >= 0 else stripped[3:]
        )
        end_fence = after_open.rfind("```")
        stripped = (after_open[:end_fence] if end_fence >= 0 else after_open).strip()

    # Find first { or [ and walk to its balanced closer, ignoring brace
    # characters inside string literals.
    first_obj = stripped.find("{")
    first_arr = stripped.find("[")
    if first_obj < 0 and first_arr < 0:
        return ""
    if first_obj >= 0 and (first_arr < 0 or first_obj < first_arr):
        open_char, close_char, start = "{", "}", first_obj
    else:
        open_char, close_char, start = "[", "]", first_arr

    depth = 0
    in_string = False
    escape = False
    end = -1
    for i in range(start, len(stripped)):
        ch = stripped[i]
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == open_char:
            depth += 1
        elif ch == close_char:
            depth -= 1
            if depth == 0:
                end = i + 1
                break

    candidate = stripped[start:end] if end >= 0 else stripped[start:]
    return candidate if candidate != text else ""


class StructureHandler:
    @staticmethod
    def is_json_string(input_string: str) -> bool:
        """
        Check if the given input is a valid JSON string.

        Args:
            input_string (str): The string to check.

        Returns:
            bool: True if the input is a valid JSON string, False otherwise.
        """
        try:
            json.loads(input_string)
            return True
        except json.JSONDecodeError:
            return False

    @staticmethod
    def normalize_iterable_format(tp: Any) -> Any:
        tp = StructureHandler.unwrap_annotated_type(tp)
        origin = get_origin(tp)
        args = get_args(tp)

        # Unwrap Optional[Iterable[BaseModel]] / Iterable[BaseModel] | None so
        # request generation wraps the inner iterable instead of losing container info.
        if origin in UNION_ORIGINS:
            non_none = [
                StructureHandler.unwrap_annotated_type(arg)
                for arg in args
                if StructureHandler.unwrap_annotated_type(arg) is not type(None)
            ]
            if len(non_none) == 1:
                normalized = StructureHandler.normalize_iterable_format(non_none[0])
                if normalized is not non_none[0]:
                    return normalized
                return tp

        if origin in (list, List, tuple, Iterable) and args:
            if origin is tuple and len(args) > 1 and args[1] is not Ellipsis:
                return tp
            item_type = StructureHandler.unwrap_annotated_type(args[0])
            if isinstance(item_type, type) and issubclass(item_type, BaseModel):
                logger.debug(
                    "Detected iterable of BaseModel. Wrapping in generated Pydantic model."
                )
                return StructureHandler.create_iterable_model(item_type)

        return tp

    @staticmethod
    def generate_request(
        response_format: Union[Type[T], Dict[str, Any], Iterable[Type[T]]],
        llm_provider: str,
        structured_mode: Literal["json", "function_call"] = "json",
        **params,
    ) -> Dict[str, Any]:
        """
        Generates a structured request that conforms to a specified API format using the given Pydantic model.
        This function prepares a request configuration that includes the model as a tool specification and
        sets the necessary parameters for the API call.

        Args:
            response_format (Union[Type[T], Dict[str, Any], Iterable[Type[T]]]): Defines the response structure.
                - If `structured_mode="json"`: Can be a Pydantic model (converted to JSON schema) or a JSON schema dictionary.
                - If `structured_mode="function_call"`: Must be a Pydantic model or an iterable of models.
                - If an iterable of models is provided in either mode, it is treated as a list schema.
            llm_provider (str): The LLM provider (e.g., "openai", "claude").
            structured_mode (Literal["json", "function_call"]): Determines the response structure.
                - "json": Generates and enforces a strict JSON schema.
                - "function_call": Converts a Pydantic model to a function-call definition.
            **params: Additional request parameters.

        Returns:
            Dict[str, Any]: Updated request parameters, including tools or response format.

        Raises:
            ValueError: If an unsupported `structured_mode` is provided.
            TypeError: If `response_format` is invalid for the selected mode.
        """
        logger.debug(f"Structured response mode: {structured_mode}")

        response_format = StructureHandler.normalize_iterable_format(response_format)

        # Handle iterable models in both modes
        if structured_mode == "function_call":
            model_cls = StructureHandler.resolve_response_model(response_format)
            if not model_cls:
                raise TypeError(
                    "function_call mode requires a single, unambiguous Pydantic model."
                )

            name = model_cls.__name__
            description = model_cls.__doc__ or ""
            model_tool_format = to_function_call_definition(
                name, description, model_cls, llm_provider
            )

            params["tools"] = [model_tool_format]
            params["tool_choice"] = {
                "type": "function",
                "function": {"name": model_tool_format["function"]["name"]},
            }
            return params

        elif structured_mode == "json":
            try:
                logger.debug(
                    f"generate_request called with type={type(response_format)}, mode={structured_mode}, provider={llm_provider}"
                )
                # If it's a dict, assume it's already a JSON schema; otherwise, try to create from model
                if isinstance(response_format, dict):
                    raw_schema = response_format
                    name = response_format.get("name", "custom_schema")
                    description = response_format.get("description")
                elif isinstance(response_format, type) and issubclass(
                    response_format, BaseModel
                ):
                    raw_schema = response_format.model_json_schema()
                    name = response_format.__name__
                    description = response_format.__doc__
                else:
                    raise TypeError("json mode requires a dict or a Pydantic model.")

                # Enforce strict JSON schema (process $refs, $defs, etc.)
                logger.debug(f"Raw Schema: {raw_schema}")
                strict_schema = StructureHandler.enforce_strict_json_schema(raw_schema)

                # Construct the JSON schema object using OAIJSONSchema
                json_schema_obj = OAIJSONSchema(
                    name=name,
                    description=description,
                    schema_=strict_schema,
                    strict=True,
                )

                # Wrap it in the top-level response format object
                response_format_obj = OAIResponseFormatSchema(
                    json_schema=json_schema_obj
                )

                logger.debug(
                    f"Generated JSON schema: {response_format_obj.model_dump()}"
                )

                # Use model_dump() to serialize the response format into a dictionary
                params["response_format"] = response_format_obj.model_dump(
                    by_alias=True
                )

            except ValidationError as e:
                logger.error(f"Validation error in JSON schema: {e}")
                raise ValueError(f"Invalid response_format provided: {e}")

            return params

        else:
            raise ValueError(
                f"Unsupported structured_mode: {structured_mode}. Must be 'json' or 'function_call'."
            )

    @staticmethod
    def create_iterable_model(
        model: Type[BaseModel],
        model_name: Optional[str] = None,
        model_description: Optional[str] = None,
    ) -> Type[BaseModel]:
        """
        Constructs an iterable Pydantic model for a given Pydantic model.

        Args:
            model (Type[BaseModel]): The original Pydantic model to capture a list of objects of the original model type.
            model_name (Optional[str]): The name of the new iterable model. Defaults to None.
            model_description (Optional[str]): The description of the new iterable model. Defaults to None.

        Returns:
            Type[BaseModel]: A new Pydantic model class representing a list of the original Pydantic model.
        """
        model_name = model.__name__ if model_name is None else model_name
        iterable_model_name = f"Iterable{model_name}"

        objects_field = (
            List[model],
            Field(..., description=f"A list of `{model_name}` objects"),
        )

        iterable_model = create_model(
            iterable_model_name, objects=objects_field, __base__=(_IterableModelBase,)
        )

        iterable_model.__doc__ = (
            f"A Pydantic model to capture `{iterable_model_name}` objects"
            if model_description is None
            else model_description
        )

        return iterable_model

    @staticmethod
    def is_iterable_model_instance(value: Any) -> bool:
        """Return True if `value` is an instance of a wrapper model built by `create_iterable_model`."""
        return isinstance(value, _IterableModelBase)

    @staticmethod
    def extract_structured_response(
        message: AssistantMessage,
        llm_provider: str,
        structured_mode: Literal["json", "function_call"] = "json",
    ) -> Union[str, Dict[str, Any]]:
        """
        Extracts the structured JSON string or content from the response.

        Args:
            message (AssistantMessage): The API response data to extract.
            llm_provider (str): The LLM provider (e.g., 'openai').
            structured_mode (Literal["json", "function_call"]): The structured response mode.

        Returns:
            Union[str, Dict[str, Any]]: The extracted structured response.

        Raises:
            StructureError: If the structured response is not found or extraction fails.
        """
        try:
            logger.debug(f"Processing structured response for mode: {structured_mode}")
            if llm_provider in (
                "openai",
                "nvidia",
                "huggingface",
                "dapr",
                "litellm",
                "iflytek",
                "atlascloud",
                "anthropic",
                "claude",
            ):
                if structured_mode == "function_call":
                    tool_calls = getattr(message, "tool_calls", None)
                    if tool_calls:
                        function = getattr(tool_calls[0], "function", None)
                        if function and hasattr(function, "arguments"):
                            extracted_response = function.arguments
                            logger.debug(
                                f"Extracted function-call response: {extracted_response}"
                            )
                            return extracted_response
                    # Fallback: LLM ignored tool_choice and returned plain JSON text
                    content = getattr(message, "content", None)
                    if content and isinstance(content, str):
                        try:
                            json.loads(content)
                            logger.warning(
                                "function_call mode: no tool_calls in response; "
                                "falling back to content as JSON."
                            )
                            return content
                        except json.JSONDecodeError:
                            pass
                    raise StructureError(
                        f"No tool_calls found for structured_mode={structured_mode!r} "
                        f"(provider={llm_provider!r}). "
                        f"content_present={bool(content)}. "
                        "The model may have emitted plain content instead of a "
                        "tool call; try an alternative structured_mode supported "
                        "by your provider (e.g., 'json')."
                    )

                elif structured_mode == "json":
                    content = getattr(message, "content", None)
                    refusal = getattr(message, "refusal", None)
                    tool_calls = getattr(message, "tool_calls", None)

                    if refusal:
                        logger.warning(
                            f"Model refused to fulfill the request: {refusal}"
                        )
                        raise StructureError(f"Request refused by the model: {refusal}")

                    if not content:
                        raise StructureError(
                            f"No content found for structured_mode={structured_mode!r} "
                            f"(provider={llm_provider!r}). "
                            f"tool_calls_present={bool(tool_calls)}. "
                            "The model may have emitted tool calls instead of "
                            "structured content; try an alternative structured_mode "
                            "supported by your provider (e.g., 'function_call'), "
                            "or remove tools from the request."
                        )

                    # Try to parse content as JSON first, with a defensive repair
                    # pass when the model wraps JSON in markdown fences or prose.
                    if isinstance(content, str):
                        try:
                            parsed = json.loads(content)
                            logger.debug(f"Successfully parsed JSON content: {parsed}")
                            return parsed
                        except json.JSONDecodeError:
                            repaired = _repair_json_content(content)
                            if repaired:
                                try:
                                    parsed = json.loads(repaired)
                                    logger.warning(
                                        "JSON content required repair before parsing "
                                        "(provider=%r); model emitted fenced or "
                                        "prose-wrapped JSON.",
                                        llm_provider,
                                    )
                                    return parsed
                                except json.JSONDecodeError:
                                    pass

                    # If parsing fails or content is not a string, return as is
                    logger.debug(f"Returning raw content: {content}")
                    return content

                else:
                    raise ValueError(
                        f"Unsupported structured_mode: {structured_mode}. Must be 'json' or 'function_call'."
                    )
            else:
                raise StructureError(f"Unsupported LLM provider: {llm_provider}")
        except Exception as e:
            logger.error(f"Error while extracting structured response: {e}")
            raise StructureError(f"Extraction failed: {e}")

    @staticmethod
    def validate_response(response: Union[str, dict], model: Type[T]) -> T:
        """
        Validates a JSON string or a dictionary using a specified Pydantic model.

        This method checks whether the response is a JSON string or a dictionary.
        If the response is a JSON string, it validates it using the `model_validate_json` method.
        If the response is a dictionary, it validates it using the `model_validate` method.

        Args:
            response (Union[str, dict]): The JSON string or dictionary to validate.
            model (Type[T]): The Pydantic model that defines the expected structure of the response.

        Returns:
            T: An instance of the Pydantic model populated with the validated data.

        Raises:
            StructureError: If the validation fails.
        """
        model_name = getattr(model, "__name__", str(model))
        try:
            if isinstance(response, str):
                if not StructureHandler.is_json_string(response):
                    # Try repair (fenced JSON, prose wrap) before failing.
                    repaired = _repair_json_content(response)
                    if repaired and StructureHandler.is_json_string(repaired):
                        logger.warning(
                            "validate_response: input required JSON repair before "
                            "validation against %s.",
                            model_name,
                        )
                        response = repaired
                    else:
                        raise StructureError(
                            "Response is a string but not parseable as JSON "
                            f"for {model_name} (length={len(response)})."
                        )
                return model.model_validate_json(response)
            if isinstance(response, dict):
                return model.model_validate(response)
            raise StructureError(
                f"Response must be a JSON string or a dictionary for {model_name}, "
                f"got {type(response).__name__}."
            )
        except ValidationError as e:
            logger.error(f"Validation error while parsing structured response: {e}")
            raise StructureError(f"Validation failed for structured response: {e}")

    @staticmethod
    def expand_local_refs(part: Dict[str, Any], root: Dict[str, Any]) -> Dict[str, Any]:
        """
        Recursively expand all local $refs in the schema, including nested references.

        Args:
            part (Dict[str, Any]): The schema part to process.
            root (Dict[str, Any]): The root schema for resolving $refs.

        Returns:
            Dict[str, Any]: The schema part with all $refs expanded.
        """
        ref = part.pop("$ref", None)
        if ref:
            logger.debug(f"Found $ref: {ref}")
            if not ref.startswith("#/$defs/"):
                raise ValueError(f"Unexpected $ref format: {ref}")

            ref_name = ref.split("/")[-1]
            defs_section = root.get("$defs", {})
            if ref_name not in defs_section:
                raise ValueError(f"Reference '{ref_name}' not found in $defs.")

            # Merge the referenced schema with the current part, resolving nested $refs
            merged = {
                **defs_section[ref_name],
                **{k: v for k, v in part.items() if k != "$ref"},
            }
            return StructureHandler.expand_local_refs(merged, root)

        # Process objects and their properties
        if part.get("type") == "object" and "properties" in part:
            for key, value in part["properties"].items():
                part["properties"][key] = StructureHandler.expand_local_refs(
                    value, root
                )

        # Process arrays and their items
        if part.get("type") == "array" and "items" in part:
            part["items"] = StructureHandler.expand_local_refs(part["items"], root)

        # Process anyOf and allOf schemas
        for key in ("anyOf", "allOf"):
            if key in part and isinstance(part[key], list):
                part[key] = [
                    StructureHandler.expand_local_refs(subschema, root)
                    for subschema in part[key]
                ]

        return part

    @staticmethod
    def enforce_strict_json_schema(schema: Dict[str, Any]) -> Dict[str, Any]:
        """
        Enforces strict JSON schema constraints while making it OpenAI-compatible.

        - Expands all local $refs by resolving them from the $defs section.
        - Ensures "additionalProperties": false for object schemas.
        - Removes default values and replaces optional fields with `anyOf: [{"type": T}, {"type": "null"}]`.
        - Converts optional arrays to `anyOf: [{"type": "array", "items": T}, {"type": "null"}]`.
        - Ensures all `array` schemas define `items`.
        - Converts optional integers and floats to `anyOf: [{"type": T}, {"type": "null"}]`.
        - Prevents the use of `anyOf` at the root level of an array.

        Args:
            schema (Dict[str, Any]): The JSON schema dictionary to process.

        Returns:
            Dict[str, Any]: The updated schema with strict constraints applied.
        """
        # Expand all $refs (resolves and removes them)
        schema = StructureHandler.expand_local_refs(schema, schema)

        # Ensure "additionalProperties": false for all objects
        if schema.get("type") == "object":
            schema.setdefault("additionalProperties", False)

            required_fields = set(schema.get("required", []))

            for key, value in schema.get("properties", {}).items():
                schema["properties"][key] = StructureHandler.enforce_strict_json_schema(
                    value
                )

                # Remove default values (not allowed by OpenAI)
                schema["properties"][key].pop("default", None)

                # Convert optional fields (string, number, integer) to `anyOf`
                if key not in required_fields:
                    field_type = schema["properties"][key].get("type")

                    if field_type and not isinstance(
                        field_type, list
                    ):  # Ensure it's not already `anyOf`
                        if field_type in ["string", "integer", "number"]:
                            schema["properties"][key]["anyOf"] = [
                                {"type": field_type},
                                {"type": "null"},
                            ]
                            schema["properties"][key].pop(
                                "type", None
                            )  # Remove direct "type" field

                    # Ensure field is included in "required" (even if it allows null)
                    required_fields.add(key)

                # Handle optional arrays inside object properties
                if schema["properties"][key].get("anyOf") and isinstance(
                    schema["properties"][key]["anyOf"], list
                ):
                    for subschema in schema["properties"][key]["anyOf"]:
                        if subschema.get("type") == "array":
                            schema["properties"][key] = {
                                "anyOf": [
                                    {
                                        "type": "array",
                                        "items": subschema.get("items", {}),
                                    },
                                    {"type": "null"},
                                ]
                            }

            # Ensure all required fields are explicitly listed
            schema["required"] = list(required_fields)

        # Process arrays and enforce strictness
        if schema.get("type") == "array":
            # Ensure `items` is always present in arrays
            if "items" not in schema:
                raise ValueError(f"Array schema missing 'items': {schema}")

            schema["items"] = StructureHandler.enforce_strict_json_schema(
                schema["items"]
            )

            # Convert optional arrays from `anyOf` to `anyOf: [{"type": "array", "items": T}, {"type": "null"}]`
            if "anyOf" in schema and isinstance(schema["anyOf"], list):
                if any(
                    subschema.get("type") == "array" for subschema in schema["anyOf"]
                ):
                    schema["anyOf"] = [
                        {"type": "array", "items": schema["items"]},
                        {"type": "null"},
                    ]
                    schema.pop("type", None)  # Remove direct "type" field
                    schema.pop(
                        "minItems", None
                    )  # Remove `minItems`, not needed with null

        # Process $defs and remove after expansion
        if "$defs" in schema:
            for def_name, def_schema in schema["$defs"].items():
                schema["$defs"][def_name] = StructureHandler.enforce_strict_json_schema(
                    def_schema
                )
            schema.pop("$defs", None)

        # Process anyOf and allOf schemas recursively
        for key in ("anyOf", "allOf"):
            if key in schema and isinstance(schema[key], list):
                schema[key] = [
                    StructureHandler.enforce_strict_json_schema(subschema)
                    for subschema in schema[key]
                ]

        return schema

    @staticmethod
    def unwrap_annotated_type(tp: Any) -> Any:
        origin = get_origin(tp)
        if origin is Annotated:
            args = get_args(tp)
            return StructureHandler.unwrap_annotated_type(args[0])
        if hasattr(tp, "__supertype__"):  # for NewType
            return StructureHandler.unwrap_annotated_type(tp.__supertype__)
        return tp

    @staticmethod
    def resolve_all_pydantic_models(tp: Any) -> List[Type[BaseModel]]:
        models: List[Type[BaseModel]] = []

        tp = StructureHandler.unwrap_annotated_type(tp)
        origin = get_origin(tp)
        args = get_args(tp)

        if isinstance(tp, type):
            try:
                if issubclass(tp, BaseModel):
                    return [tp]
            except TypeError:
                pass

        if origin in (list, List, tuple, Iterable) and args:
            inner_args = (
                (args[0],)
                if origin is tuple and len(args) == 2 and args[1] is Ellipsis
                else args
            )
            for inner in inner_args:
                unwrapped = StructureHandler.unwrap_annotated_type(inner)
                if isinstance(unwrapped, type):
                    try:
                        if issubclass(unwrapped, BaseModel):
                            models.append(unwrapped)
                    except TypeError:
                        continue
                else:
                    logger.debug(
                        f"[resolve] Skipping non-class inner: {inner} ({type(inner)})"
                    )
            return list(dict.fromkeys(models))

        if origin in UNION_ORIGINS:
            for arg in args:
                unwrapped = StructureHandler.unwrap_annotated_type(arg)
                if isinstance(unwrapped, type):
                    try:
                        if issubclass(unwrapped, BaseModel):
                            models.append(unwrapped)
                    except TypeError:
                        continue
                elif get_origin(unwrapped) in UNION_ORIGINS:
                    models.extend(
                        StructureHandler.resolve_all_pydantic_models(unwrapped)
                    )

        return list(dict.fromkeys(models))

    @staticmethod
    def resolve_response_model(tp: Any) -> Optional[Type[BaseModel]]:
        """
        Resolves a single Pydantic model from a type annotation if available.

        This method attempts to extract exactly one BaseModel from the given type. It is used
        to determine if structured output formatting (e.g., JSON schema or function call) should be applied.

        - If the annotation is a BaseModel or a container of one (e.g., List[BaseModel]), it returns the model.
        - If no Pydantic models are found (e.g., str, int), it returns None without logging.
        - If multiple Pydantic models are found (e.g., Union[ModelA, ModelB]), it logs a warning and returns None.

        Args:
            tp (Any): The return type annotation to analyze.

        Returns:
            Optional[Type[BaseModel]]: The resolved model class, or None if not applicable or ambiguous.
        """
        tp = StructureHandler.unwrap_annotated_type(tp)
        models = StructureHandler.resolve_all_pydantic_models(tp)

        if len(models) == 1:
            return models[0]
        elif len(models) == 0:
            return None  # No model = primitive or unsupported type → silently skip
        else:
            logger.warning(
                f"Ambiguous model resolution: found multiple models in {tp}. Returning None."
            )
            return None

    @staticmethod
    def _validate_single_model(
        result: Any, model_cls: Type[BaseModel]
    ) -> Dict[str, Any]:
        if isinstance(result, model_cls):
            return result.model_dump()
        validated = StructureHandler.validate_response(result, model_cls)
        return validated.model_dump()

    @staticmethod
    def _parse_sequence_input(
        result: Any, label: str
    ) -> Union[List[Any], tuple[Any, ...]]:
        items: Any = result
        if StructureHandler.is_iterable_model_instance(items):
            items = items.objects
        if isinstance(items, str):
            raw = items
            try:
                items = json.loads(raw)
            except json.JSONDecodeError:
                repaired = _repair_json_content(raw)
                if not repaired:
                    raise TypeError(
                        f"Validation failed for {label}: "
                        "string result is not valid JSON."
                    )
                try:
                    items = json.loads(repaired)
                except json.JSONDecodeError as e:
                    raise TypeError(f"Validation failed for {label}: {e}") from e

        if not isinstance(items, (list, tuple)):
            raise TypeError(
                f"Expected a sequence for {label}, got {type(items).__name__}."
            )
        return items

    @staticmethod
    def _validate_model_sequence(
        result: Any, item_cls: Type[BaseModel]
    ) -> List[Dict[str, Any]]:
        items = StructureHandler._parse_sequence_input(
            result, f"list of {item_cls.__name__}"
        )

        validated_items: List[Dict[str, Any]] = []
        for idx, item in enumerate(items):
            try:
                validated_items.append(
                    StructureHandler._validate_single_model(item, item_cls)
                )
            except (ValidationError, StructureError) as e:
                raise TypeError(
                    f"Validation failed for item {idx} of {item_cls.__name__}: {e}"
                ) from e
        return validated_items

    @staticmethod
    def _contains_pydantic_model(tp: Any) -> bool:
        tp = StructureHandler.unwrap_annotated_type(tp)
        if isinstance(tp, type):
            try:
                return issubclass(tp, BaseModel)
            except TypeError:
                return False

        origin = get_origin(tp)
        args = get_args(tp)
        if origin in UNION_ORIGINS:
            return any(StructureHandler._contains_pydantic_model(arg) for arg in args)
        if origin in (list, List, tuple, Iterable) and args:
            inner_args = (
                (args[0],)
                if origin is tuple and len(args) == 2 and args[1] is Ellipsis
                else args
            )
            return any(
                StructureHandler._contains_pydantic_model(inner) for inner in inner_args
            )
        return False

    @staticmethod
    def _validate_typed_sequence(
        result: Any, item_type: Any, expected_type: Any
    ) -> List[Any]:
        items = StructureHandler._parse_sequence_input(result, str(expected_type))
        validated_items: List[Any] = []
        for idx, item in enumerate(items):
            try:
                validated_items.append(
                    StructureHandler.validate_against_signature(item, item_type)
                )
            except (ValidationError, StructureError, TypeError) as e:
                raise TypeError(
                    f"Validation failed for item {idx} of {expected_type}: {e}"
                ) from e
        return validated_items

    @staticmethod
    def _validate_fixed_model_tuple(
        result: Any, elem_types: tuple[Any, ...], expected_type: Any
    ) -> tuple[Any, ...]:
        items = StructureHandler._parse_sequence_input(result, str(expected_type))
        if len(items) != len(elem_types):
            raise TypeError(
                f"Expected a {len(elem_types)}-item tuple for {expected_type}, "
                f"got {len(items)}."
            )

        validated_items: List[Any] = []
        for idx, (item, elem_type) in enumerate(zip(items, elem_types)):
            try:
                validated_items.append(
                    StructureHandler.validate_against_signature(item, elem_type)
                )
            except (ValidationError, StructureError, TypeError) as e:
                raise TypeError(
                    f"Validation failed for tuple item {idx} "
                    f"({StructureHandler._variant_label(elem_type)}): {e}"
                ) from e
        return tuple(validated_items)

    @staticmethod
    def _variant_label(variant: Any) -> str:
        if isinstance(variant, type) and get_origin(variant) is None:
            return variant.__name__
        return str(variant)

    @staticmethod
    def _flatten_union_variants(args: tuple[Any, ...]) -> List[Any]:
        flattened: List[Any] = []
        for arg in args:
            unwrapped = StructureHandler.unwrap_annotated_type(arg)
            if get_origin(unwrapped) in UNION_ORIGINS:
                flattened.extend(
                    StructureHandler._flatten_union_variants(get_args(unwrapped))
                )
            else:
                flattened.append(unwrapped)
        return flattened

    @staticmethod
    def validate_against_signature(result: Any, expected_type: Any) -> Any:
        """
        Validates a result against an expected return annotation type.

        Supports:
        - Single BaseModel
        - List[BaseModel] / tuple[BaseModel, ...]
        - Fixed-length tuples containing BaseModels (e.g. tuple[ModelA, ModelB], tuple[ModelA, str])
        - Union[BaseModel, ...] / Optional[BaseModel] / PEP 604 `A | B`
        - Primitives (int, str, bool, etc.)
        - Dict[str, Any], List[Dict[str, Any]]

        Union precedence:
        1. Exact `BaseModel` instance match, then subclass `BaseModel` match.
        2. `None` when `None` is a member of the union.
        3. Pydantic model / model-sequence variants (regardless of declaration
           order, since upstream `convert_result()` passes LLM outputs as JSON
           strings or dumped dicts that still need model validation; configure
           `ConfigDict(extra="forbid")` on a model if extra keys should fall
           through to a `dict` variant).
        4. Direct runtime `isinstance` matches on non-model variants, then
           `TypeAdapter` coercion.

        Returns:
            Any: The validated and possibly transformed result (e.g., model_dump()).

        Raises:
            TypeError: If validation fails or types mismatch.
        """
        expected_type = StructureHandler.unwrap_annotated_type(expected_type)

        origin = get_origin(expected_type)
        args = get_args(expected_type)

        # Handle typing.Union, Optional, and PEP 604 `A | B`
        if origin in UNION_ORIGINS:
            unwrapped_args = StructureHandler._flatten_union_variants(args)

            # Prefer an exact BaseModel instance match before structural coercion
            # so a sibling/subclass with extra fields is not narrowed by an earlier variant.
            if isinstance(result, BaseModel):
                for variant in unwrapped_args:
                    if (
                        isinstance(variant, type)
                        and issubclass(variant, BaseModel)
                        and type(result) is variant
                    ):
                        return result.model_dump()
                for variant in unwrapped_args:
                    if (
                        isinstance(variant, type)
                        and issubclass(variant, BaseModel)
                        and isinstance(result, variant)
                    ):
                        return result.model_dump()

            if result is None and type(None) in unwrapped_args:
                return None

            model_variants: List[Any] = []
            other_variants: List[Any] = []
            for variant in unwrapped_args:
                if StructureHandler._contains_pydantic_model(variant):
                    model_variants.append(variant)
                else:
                    other_variants.append(variant)

            # Try Pydantic model variants before non-model runtime checks because
            # LLM outputs arrive from convert_result() as JSON strings or dicts
            # and must still coerce into model variants regardless of union order.
            errors: Dict[str, Exception] = {}
            for variant in model_variants:
                try:
                    return StructureHandler.validate_against_signature(result, variant)
                except (ValidationError, StructureError, TypeError) as e:
                    errors[StructureHandler._variant_label(variant)] = e

            # Check direct runtime type matches before TypeAdapter coercion
            # so e.g. "42" matches `str` in `int | str` instead of coercing to int.
            for variant in other_variants:
                if variant is type(None):
                    continue
                if isinstance(variant, type) and isinstance(result, variant):
                    return result

            for variant in other_variants:
                if variant is type(None):
                    continue
                try:
                    return StructureHandler.validate_against_signature(result, variant)
                except (ValidationError, StructureError, TypeError) as e:
                    errors[StructureHandler._variant_label(variant)] = e

            error_details = "\n".join(
                f"{variant}: {error}" for variant, error in errors.items()
            )
            raise TypeError(
                f"Validation failed for all possible variants of {expected_type}:\n{error_details}"
            )

        # Handle direct BaseModel
        if isinstance(expected_type, type) and issubclass(expected_type, BaseModel):
            try:
                return StructureHandler._validate_single_model(result, expected_type)
            except (ValidationError, StructureError) as e:
                raise TypeError(
                    f"Validation failed for {expected_type.__name__}: {e}"
                ) from e

        # Handle homogeneous sequences containing BaseModels (e.g. list[Model],
        # tuple[Model, ...], list[ModelA | ModelB], list[Optional[Model]],
        # list[tuple[Model, str]]) and fixed-length tuples containing BaseModels.
        if origin in (list, List, tuple, Iterable) and args:
            is_homogeneous = origin is not tuple or (
                len(args) == 2 and args[1] is Ellipsis
            )
            if is_homogeneous:
                item_type = StructureHandler.unwrap_annotated_type(args[0])
                if isinstance(item_type, type) and issubclass(item_type, BaseModel):
                    validated_seq = StructureHandler._validate_model_sequence(
                        result, item_type
                    )
                    return tuple(validated_seq) if origin is tuple else validated_seq
                if StructureHandler._contains_pydantic_model(item_type):
                    validated_seq = StructureHandler._validate_typed_sequence(
                        result, item_type, expected_type
                    )
                    return tuple(validated_seq) if origin is tuple else validated_seq
            elif any(StructureHandler._contains_pydantic_model(arg) for arg in args):
                return StructureHandler._validate_fixed_model_tuple(
                    result, args, expected_type
                )

        # Handle Dict[str, Any]
        if origin is dict and isinstance(result, dict):
            return result

        # Handle List[Dict[str, Any]]
        if origin is list and args and args[0] is dict and isinstance(result, list):
            return result

        # Fallback for primitives via TypeAdapter
        try:
            logger.debug(f"Falling back to TypeAdapter for type: {expected_type}")
            adapter = TypeAdapter(expected_type)
            return adapter.validate_python(result)
        except ValidationError as e:
            raise TypeError(f"Validation failed for type {expected_type}: {e}") from e

    @staticmethod
    def ensure_json_only_system_prompt(params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Dapr's chat client (today) does NOT forward OpenAI-style `response_format`
        (e.g., {"type":"json_schema", ...}). That means the model won't be hard-constrained
        to your schema. As a fallback, we prepend a system message that instructs the
        model to return strict JSON so downstream parsing doesn't break.

        Note:
        - Dapr uses "inputs" (not "messages") for the message array.
        - If "inputs" isn't present (future providers), we fall back to "messages".
        """
        collection_key = "inputs" if "inputs" in params else "messages"
        msgs = list(params.get(collection_key, []))
        msgs.insert(
            0,
            {
                "role": "system",
                "content": (
                    "Return ONLY a valid JSON object that matches the provided schema. "
                    "No markdown, no code fences, no explanations—JSON object only."
                ),
            },
        )
        params[collection_key] = msgs
        return params
