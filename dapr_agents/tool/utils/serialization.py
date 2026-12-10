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

"""Utility functions for serializing tool execution results."""

from collections.abc import Iterator
from contextlib import contextmanager
import dataclasses
from datetime import date, datetime, time
from decimal import Decimal
from enum import Enum
from functools import lru_cache
import inspect
import json
import logging
from pathlib import Path
import types
from typing import Any
from uuid import UUID

from pydantic import BaseModel

logger = logging.getLogger(__name__)

_MAX_SERIALIZATION_DEPTH = 256


def _extract_text_from_content_block(item: Any) -> str:
    """Extract text from a single MCP content block.

    Dapr workflow output uses the flat MCP-spec content shape
    (``{"type": "text", "text": "..."}``).
    """
    if isinstance(item, dict):
        text = item.get("text")
        return text if isinstance(text, str) else ""
    return ""


def _unwrap_mcp_call_tool_result(result: Any) -> Any:
    """Unwrap an MCP CallToolResult into a plain text string.

    The Dapr ``CallTool`` workflow returns a JSON-encoded MCP
    `CallToolResult <https://modelcontextprotocol.io/specification/2024-11-05/server/tools#tool-result>`_::

        {"isError": false, "content": [{"type": "text", "text": "..."}]}

    Input may be a pre-parsed dict, a JSON string, or even double-JSON-encoded
    (string within a string). Returns *result* unchanged when it doesn't
    match the CallToolResult shape.

    The presence of ``isError`` is the distinguishing marker for an MCP
    envelope — a plain ``{"content": [...]}`` dict is too ambiguous, since
    legitimate CallTool workflow results can have that exact shape.
    """
    # Try to parse JSON strings (possibly double-encoded).
    parsed = result
    for _ in range(2):  # at most 2 levels of JSON decoding
        if isinstance(parsed, str):
            try:
                decoded = json.loads(parsed)
                if isinstance(decoded, (dict, str)):
                    parsed = decoded
                else:
                    break
            except (json.JSONDecodeError, TypeError):
                break
        else:
            break

    if not isinstance(parsed, dict) or "isError" not in parsed:
        return result

    is_error = parsed["isError"]
    content = parsed.get("content")
    if not isinstance(content, list):
        return "MCP tool call failed: no content blocks" if is_error else result

    parts = [
        text for item in content if (text := _extract_text_from_content_block(item))
    ]

    if is_error:
        return (
            "Error: " + " ".join(parts)
            if parts
            else "MCP tool call failed: no extractable text in content blocks"
        )
    if parts:
        return "\n".join(parts)
    # Content blocks exist but no text extracted — return raw JSON
    return json.dumps(content)


@contextmanager
def _guard(value: Any, seen: set[int]) -> Iterator[None]:
    """Guard recursive conversion against reference cycles while allowing DAG reuse."""
    obj_id = id(value)
    if obj_id in seen:
        raise ValueError("Circular reference detected")
    seen.add(obj_id)
    try:
        yield
    finally:
        seen.remove(obj_id)


def _inspect_supports_mode_kwarg(
    func: Any, *, skip_first_positional: bool = False
) -> bool:
    """Inspect *func*'s signature to determine whether it accepts a ``mode`` kwarg."""
    try:
        params = list(inspect.signature(func).parameters.values())
    except (TypeError, ValueError):
        return False
    if (
        skip_first_positional
        and params
        and params[0].kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ):
        params = params[1:]
    return any(
        (
            param.name == "mode"
            and param.kind
            in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        )
        or param.kind == inspect.Parameter.VAR_KEYWORD
        for param in params
    )


@lru_cache(maxsize=256)
def _cached_supports_mode_kwarg(func: Any, skip_first_positional: bool) -> bool:
    """Cache ``mode``-kwarg signature inspection per underlying function object."""
    return _inspect_supports_mode_kwarg(
        func, skip_first_positional=skip_first_positional
    )


def _supports_mode_kwarg(func: Any) -> bool:
    """Return True when *func* accepts a ``mode`` keyword argument."""
    if isinstance(func, types.MethodType):
        raw_func = func.__func__
        if raw_func is BaseModel.model_dump:
            return True
        try:
            return _cached_supports_mode_kwarg(raw_func, True)
        except TypeError:
            return _inspect_supports_mode_kwarg(func)
    if isinstance(func, types.FunctionType):
        return _cached_supports_mode_kwarg(func, False)
    return _inspect_supports_mode_kwarg(func)


def _dump_pydantic_v2(value: Any) -> Any:
    """Dump a Pydantic v2 model in JSON mode, falling back when ``mode`` is unsupported."""
    model_dump = value.model_dump
    if _supports_mode_kwarg(model_dump):
        return model_dump(mode="json")
    return model_dump()


def _to_jsonable_key(key: Any) -> Any:
    """Normalize JSON-compatible dict keys to their final JSON string form."""
    if isinstance(key, Enum):
        return _to_jsonable_key(key.value)
    if isinstance(key, str):
        return key
    if key is None:
        return "null"
    if isinstance(key, bool):
        return "true" if key else "false"
    if isinstance(key, int):
        return str(key)
    if isinstance(key, float):
        return json.dumps(key)
    if isinstance(key, (datetime, date, time)):
        return key.isoformat()
    if isinstance(key, (UUID, Path, Decimal)):
        return str(key)
    return key


def _to_jsonable(
    value: Any,
    _seen: set[int],
    *,
    _depth: int = 0,
    _allow_dunder_dict: bool = True,
) -> Any:
    """Recursively convert tool results into JSON-serializable structures."""
    if _depth > _MAX_SERIALIZATION_DEPTH:
        raise ValueError("Maximum serialization depth exceeded")
    if isinstance(value, Enum):
        return _to_jsonable(
            value.value,
            _seen,
            _depth=_depth + 1,
            _allow_dunder_dict=False,
        )
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, (UUID, Path, Decimal)):
        return str(value)

    if isinstance(value, (list, tuple)):
        # Preserve legacy __dict__ fallback for direct elements of a top-level list
        # without expanding arbitrary nested objects deeper in containers.
        item_allow_dunder_dict = _depth == 0 and isinstance(value, list)
        with _guard(value, _seen):
            return [
                _to_jsonable(
                    item,
                    _seen,
                    _depth=_depth + 1,
                    _allow_dunder_dict=item_allow_dunder_dict,
                )
                for item in value
            ]

    if isinstance(value, dict):
        with _guard(value, _seen):
            normalized: dict[Any, Any] = {}
            for k, v in value.items():
                nk = _to_jsonable_key(k)
                if nk in normalized:
                    raise ValueError("Duplicate key after JSON key normalization")
                normalized[nk] = _to_jsonable(
                    v,
                    _seen,
                    _depth=_depth + 1,
                    _allow_dunder_dict=False,
                )
            return normalized

    if not isinstance(value, (type, types.ModuleType)):
        if hasattr(value, "model_dump") and callable(value.model_dump):
            with _guard(value, _seen):
                return _to_jsonable(
                    _dump_pydantic_v2(value),
                    _seen,
                    _depth=_depth + 1,
                    _allow_dunder_dict=False,
                )

        if hasattr(value, "dict") and callable(value.dict):
            with _guard(value, _seen):
                return _to_jsonable(
                    value.dict(),
                    _seen,
                    _depth=_depth + 1,
                    _allow_dunder_dict=False,
                )

        if dataclasses.is_dataclass(value):
            with _guard(value, _seen):
                return {
                    f.name: _to_jsonable(
                        getattr(value, f.name),
                        _seen,
                        _depth=_depth + 1,
                        _allow_dunder_dict=False,
                    )
                    for f in dataclasses.fields(value)
                }

        if _allow_dunder_dict and not callable(value) and hasattr(value, "__dict__"):
            with _guard(value, _seen):
                return _to_jsonable(
                    value.__dict__,
                    _seen,
                    _depth=_depth + 1,
                    _allow_dunder_dict=False,
                )

    return value


def serialize_tool_result(result: Any) -> str:
    """
    Serialize a tool execution result to a JSON string.

    Handles various data types including:
    - MCP CallToolResult envelopes (unwrapped to text, including double-encoded JSON)
    - Strings (returned as-is)
    - Pydantic models (via model_dump(mode="json") / dict()), including nested in containers
    - Dataclasses (including slotted dataclasses) and common stdlib types
      (datetime, date, time, UUID, Path, Decimal, Enum), including as dict keys
    - Plain objects with __dict__ (top-level or direct elements of a top-level list;
      nested plain objects, callables, and modules fall back to str())
    - JSON-serializable primitives

    Args:
        result: The tool execution result to serialize.

    Returns:
        str: JSON-serialized string representation of the result.

    Examples:
        >>> from pydantic import BaseModel
        >>> class Flight(BaseModel):
        ...     airline: str
        ...     price: float
        >>>
        >>> flights = [Flight(airline="SkyHigh", price=450.0)]
        >>> serialize_tool_result(flights)
        '[{"airline": "SkyHigh", "price": 450.0}]'
    """
    # Unwrap MCP CallToolResult envelope if present.
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            "serialize_tool_result input: type=%s, repr=%.500s",
            type(result).__name__,
            repr(result),
        )
    result = _unwrap_mcp_call_tool_result(result)
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            "serialize_tool_result after unwrap: type=%s, repr=%.500s",
            type(result).__name__,
            repr(result),
        )

    # String results are already serialized
    if isinstance(result, str):
        return result

    try:
        return json.dumps(_to_jsonable(result, set()))
    except (TypeError, ValueError, RecursionError):
        # Final fallback: convert to string
        # This handles non-JSON-serializable objects gracefully
        return str(result)
