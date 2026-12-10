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

"""Tests for tool result serialization utilities."""

from dataclasses import dataclass
from datetime import date, datetime, time, timezone
from decimal import Decimal
from enum import Enum
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import UUID

import pytest
from pydantic import BaseModel, field_serializer

from dapr_agents.tool.utils import serialization as serialization_mod
from dapr_agents.tool.utils.serialization import (
    _MAX_SERIALIZATION_DEPTH,
    serialize_tool_result,
)


class MockPydanticV2Model(BaseModel):
    """Mock Pydantic v2 model for testing."""

    name: str
    value: int


class MockPydanticV1Model:
    """Mock Pydantic v1-style model for testing."""

    def __init__(self, name: str, value: int):
        self.name = name
        self.value = value

    def dict(self):
        """Pydantic v1-style dict method."""
        return {"name": self.name, "value": self.value}


class MockObjectWithDict:
    """Mock object with __dict__ attribute."""

    def __init__(self, name: str, value: int):
        self.name = name
        self.value = value


class MockNonSerializableObject:
    """Mock object that can't be JSON serialized."""

    def __init__(self, data):
        self._data = data

    def __str__(self):
        return f"MockObject({self._data})"


class TrulyNonSerializableObject:
    """Object that truly cannot be JSON serialized (no __dict__, contains non-serializable data)."""

    __slots__ = ["data"]  # Prevents __dict__ creation

    def __init__(self, data):
        self.data = data

    def __str__(self):
        return f"NonSerializable({self.data})"


class TestSerializeToolResult:
    """Test suite for serialize_tool_result function."""

    def test_serialize_string_returns_as_is(self):
        """Test that string results are returned unchanged."""
        result = "Hello, World!"
        assert serialize_tool_result(result) == "Hello, World!"

    def test_serialize_empty_string(self):
        """Test that empty strings are returned unchanged."""
        result = ""
        assert serialize_tool_result(result) == ""

    def test_serialize_integer(self):
        """Test serialization of integer primitive."""
        result = 42
        assert serialize_tool_result(result) == "42"

    def test_serialize_float(self):
        """Test serialization of float primitive."""
        result = 3.14159
        assert serialize_tool_result(result) == "3.14159"

    def test_serialize_boolean(self):
        """Test serialization of boolean values."""
        assert serialize_tool_result(True) == "true"
        assert serialize_tool_result(False) == "false"

    def test_serialize_none(self):
        """Test serialization of None value."""
        result = None
        assert serialize_tool_result(result) == "null"

    def test_serialize_dict(self):
        """Test serialization of dictionary."""
        result = {"key": "value", "number": 123}
        serialized = serialize_tool_result(result)
        assert json.loads(serialized) == {"key": "value", "number": 123}

    def test_serialize_list_of_primitives(self):
        """Test serialization of list with primitive types."""
        result = [1, 2, 3, "four", 5.0]
        serialized = serialize_tool_result(result)
        assert json.loads(serialized) == [1, 2, 3, "four", 5.0]

    def test_serialize_empty_list(self):
        """Test serialization of empty list."""
        result = []
        assert serialize_tool_result(result) == "[]"

    def test_serialize_nested_dict(self):
        """Test serialization of nested dictionary structures."""
        result = {
            "user": {"name": "John", "age": 30},
            "items": [{"id": 1}, {"id": 2}],
        }
        serialized = serialize_tool_result(result)
        assert json.loads(serialized) == result

    def test_serialize_pydantic_v2_model(self):
        """Test serialization of Pydantic v2 model."""
        model = MockPydanticV2Model(name="test", value=100)
        serialized = serialize_tool_result(model)
        assert json.loads(serialized) == {"name": "test", "value": 100}

    def test_serialize_list_of_pydantic_v2_models(self):
        """Test serialization of list containing Pydantic v2 models."""
        models = [
            MockPydanticV2Model(name="first", value=1),
            MockPydanticV2Model(name="second", value=2),
            MockPydanticV2Model(name="third", value=3),
        ]
        serialized = serialize_tool_result(models)
        expected = [
            {"name": "first", "value": 1},
            {"name": "second", "value": 2},
            {"name": "third", "value": 3},
        ]
        assert json.loads(serialized) == expected

    def test_serialize_pydantic_v1_model(self):
        """Test serialization of Pydantic v1-style model with dict() method."""
        model = MockPydanticV1Model(name="legacy", value=42)
        serialized = serialize_tool_result(model)
        assert json.loads(serialized) == {"name": "legacy", "value": 42}

    def test_serialize_list_of_pydantic_v1_models(self):
        """Test serialization of list containing Pydantic v1-style models."""
        models = [
            MockPydanticV1Model(name="old1", value=10),
            MockPydanticV1Model(name="old2", value=20),
        ]
        serialized = serialize_tool_result(models)
        expected = [
            {"name": "old1", "value": 10},
            {"name": "old2", "value": 20},
        ]
        assert json.loads(serialized) == expected

    def test_serialize_object_with_dict(self):
        """Test serialization of object with __dict__ attribute."""
        obj = MockObjectWithDict(name="custom", value=999)
        serialized = serialize_tool_result(obj)
        assert json.loads(serialized) == {"name": "custom", "value": 999}

    def test_serialize_list_of_objects_with_dict(self):
        """Test serialization of list containing objects with __dict__."""
        objects = [
            MockObjectWithDict(name="obj1", value=1),
            MockObjectWithDict(name="obj2", value=2),
        ]
        serialized = serialize_tool_result(objects)
        expected = [
            {"name": "obj1", "value": 1},
            {"name": "obj2", "value": 2},
        ]
        assert json.loads(serialized) == expected

    def test_serialize_mixed_list(self):
        """Test serialization of list with mixed types."""
        models = [
            MockPydanticV2Model(name="pydantic", value=1),
            MockObjectWithDict(name="custom", value=2),
            {"dict": "item"},
            "string_item",
            123,
        ]
        serialized = serialize_tool_result(models)
        expected = [
            {"name": "pydantic", "value": 1},
            {"name": "custom", "value": 2},
            {"dict": "item"},
            "string_item",
            123,
        ]
        assert json.loads(serialized) == expected

    def test_serialize_object_with_dict_attribute(self):
        """Test that objects with __dict__ are serialized via their attributes."""
        obj = MockNonSerializableObject("special_data")
        serialized = serialize_tool_result(obj)
        # Objects with __dict__ are serialized via their attributes
        assert json.loads(serialized) == {"_data": "special_data"}

    def test_serialize_truly_non_serializable_object_fallback(self):
        """Test that truly non-serializable objects fall back to string representation."""
        obj = TrulyNonSerializableObject("test_data")
        serialized = serialize_tool_result(obj)
        # Should fall back to str() representation
        assert serialized == "NonSerializable(test_data)"

    def test_serialize_complex_nested_structure(self):
        """Test serialization of complex nested data structure."""
        result = {
            "status": "success",
            "data": {
                "users": [
                    {"id": 1, "name": "Alice"},
                    {"id": 2, "name": "Bob"},
                ],
                "metadata": {"count": 2, "page": 1},
            },
        }
        serialized = serialize_tool_result(result)
        assert json.loads(serialized) == result

    def test_serialize_list_preserves_order(self):
        """Test that list order is preserved during serialization."""
        models = [MockPydanticV2Model(name=f"item_{i}", value=i) for i in range(10)]
        serialized = serialize_tool_result(models)
        deserialized = json.loads(serialized)
        for i, item in enumerate(deserialized):
            assert item == {"name": f"item_{i}", "value": i}

    def test_serialize_unicode_strings(self):
        """Test serialization of unicode strings."""
        result = "Hello 世界 🌍"
        assert serialize_tool_result(result) == "Hello 世界 🌍"

    def test_serialize_special_characters(self):
        """Test serialization of strings with special characters."""
        result = {"message": 'He said, "Hello!"'}
        serialized = serialize_tool_result(result)
        assert json.loads(serialized) == result

    def test_serialize_numeric_edge_cases(self):
        """Test serialization of numeric edge cases."""
        result = {"zero": 0, "negative": -42, "large": 1e10}
        serialized = serialize_tool_result(result)
        deserialized = json.loads(serialized)
        assert deserialized["zero"] == 0
        assert deserialized["negative"] == -42
        assert deserialized["large"] == 1e10

    def test_serialize_empty_dict(self):
        """Test serialization of empty dictionary."""
        result = {}
        assert serialize_tool_result(result) == "{}"

    def test_serialize_flight_example_from_docstring(self):
        """Test the exact example from the function's docstring."""

        class Flight(BaseModel):
            airline: str
            price: float

        flights = [Flight(airline="SkyHigh", price=450.0)]
        serialized = serialize_tool_result(flights)
        assert json.loads(serialized) == [{"airline": "SkyHigh", "price": 450.0}]

    def test_serialize_pydantic_v2_with_stdlib_types(self):
        """Pydantic v2 models with datetime/UUID/Decimal/Path/Enum serialize as JSON."""

        class Status(Enum):
            READY = "ready"

        class Order(BaseModel):
            id: UUID
            created_at: datetime
            delivery_date: date
            cutoff: time
            total: Decimal
            receipt: Path
            status: Status

        order = Order(
            id=UUID("12345678-1234-5678-1234-567812345678"),
            created_at=datetime(2026, 12, 9, 8, 0, tzinfo=timezone.utc),
            delivery_date=date(2026, 12, 10),
            cutoff=time(17, 30),
            total=Decimal("19.95"),
            receipt=Path("/tmp/receipt.pdf"),
            status=Status.READY,
        )
        parsed = json.loads(serialize_tool_result(order))
        assert parsed == {
            "id": "12345678-1234-5678-1234-567812345678",
            "created_at": "2026-12-09T08:00:00Z",
            "delivery_date": "2026-12-10",
            "cutoff": "17:30:00",
            "total": "19.95",
            "receipt": "/tmp/receipt.pdf",
            "status": "ready",
        }

    def test_serialize_nested_models_and_slotted_dataclasses_in_containers(self):
        """Models, slotted dataclasses, tuples, and stdlib values inside dicts/lists serialize to JSON."""

        @dataclass(slots=True)
        class SlotItem:
            label: str
            when: date
            amount: Decimal

        payload = {
            "primary": MockPydanticV2Model(name="alpha", value=1),
            "items": [
                SlotItem(label="slot", when=date(2026, 12, 9), amount=Decimal("4.50")),
                MockPydanticV1Model(name="v1", value=2),
            ],
            "pair": (MockPydanticV2Model(name="left", value=4), UUID(int=1)),
        }
        parsed = json.loads(serialize_tool_result(payload))
        assert parsed == {
            "primary": {"name": "alpha", "value": 1},
            "items": [
                {"label": "slot", "when": "2026-12-09", "amount": "4.50"},
                {"name": "v1", "value": 2},
            ],
            "pair": [
                {"name": "left", "value": 4},
                "00000000-0000-0000-0000-000000000001",
            ],
        }

    def test_serialize_nested_plain_objects_callables_and_modules_fall_back_to_str(
        self,
    ):
        """Nested plain objects, callables, and modules are not expanded via __dict__."""

        class SyntheticHandle:
            def __init__(self) -> None:
                self.label = "synthetic"
                self._internal = "private-placeholder"

            def __str__(self) -> str:
                return "SyntheticHandle()"

        class OuterRecord:
            def __init__(self, handle: SyntheticHandle) -> None:
                self.handle = handle

            def __str__(self) -> str:
                return "OuterRecord()"

        def synthetic_callable() -> None:
            return None

        nested_payload = {"handle": SyntheticHandle()}
        assert serialize_tool_result(nested_payload) == str(nested_payload)

        nested_list_payload = [[SyntheticHandle()]]
        assert serialize_tool_result(nested_list_payload) == str(nested_list_payload)

        outer = OuterRecord(SyntheticHandle())
        assert serialize_tool_result(outer) == "OuterRecord()"

        assert serialize_tool_result(synthetic_callable) == str(synthetic_callable)
        assert serialize_tool_result([synthetic_callable]) == str([synthetic_callable])
        assert serialize_tool_result({"fn": synthetic_callable}) == str(
            {"fn": synthetic_callable}
        )
        assert serialize_tool_result(json) == str(json)
        assert serialize_tool_result([json]) == str([json])

    def test_serialize_dict_with_non_string_keys(self):
        """Dict keys of UUID, date/datetime/time, Decimal, Path, and Enum normalize to JSON keys."""

        class LabelKey(Enum):
            ALPHA = "alpha"

        class CodeKey(Enum):
            TWO = 2

        uid = UUID("12345678-1234-5678-1234-567812345678")
        payload = {
            uid: "by-uuid",
            date(2026, 12, 9): "by-date",
            datetime(2026, 12, 9, 8, 30, tzinfo=timezone.utc): "by-datetime",
            time(9, 15): "by-time",
            Decimal("12.34"): "by-decimal",
            Path("/tmp/item"): "by-path",
            LabelKey.ALPHA: "by-str-enum",
            CodeKey.TWO: "by-int-enum",
            10: "by-int",
            True: "by-bool",
            None: "by-none",
        }
        parsed = json.loads(serialize_tool_result(payload))
        assert parsed == {
            "12345678-1234-5678-1234-567812345678": "by-uuid",
            "2026-12-09": "by-date",
            "2026-12-09T08:30:00+00:00": "by-datetime",
            "09:15:00": "by-time",
            "12.34": "by-decimal",
            "/tmp/item": "by-path",
            "alpha": "by-str-enum",
            "2": "by-int-enum",
            "10": "by-int",
            "true": "by-bool",
            "null": "by-none",
        }

        # Truly unsupported keys (e.g. tuples) still fall back to str().
        unsupported_key_dict = {("a", "b"): 1}
        assert serialize_tool_result(unsupported_key_dict) == str(unsupported_key_dict)

        # Distinct keys that collide in their final JSON key form fall back to str()
        # rather than silently dropping entries or emitting duplicate JSON keys.
        enum_collision = {LabelKey.ALPHA: "from-enum", "alpha": "from-str"}
        assert serialize_tool_result(enum_collision) == str(enum_collision)

        path_collision = {Path("a"): 1, "a": 2}
        assert serialize_tool_result(path_collision) == str(path_collision)

        int_str_collision = {10: 1, "10": 2}
        assert serialize_tool_result(int_str_collision) == str(int_str_collision)

        bool_str_collision = {True: 1, "true": 2}
        assert serialize_tool_result(bool_str_collision) == str(bool_str_collision)

        none_str_collision = {None: 1, "null": 2}
        assert serialize_tool_result(none_str_collision) == str(none_str_collision)

    def test_serialize_magic_mock_and_deep_nesting_fall_back_without_recursion_error(
        self,
    ):
        """Self-generating mocks (e.g. MagicMock) and structures past the depth cap fall back to str()."""
        mock = MagicMock()
        assert serialize_tool_result(mock) == str(mock)

        nested_mock = {"mock": MagicMock()}
        assert serialize_tool_result(nested_mock) == str(nested_mock)

        def make_nested_dict(depth: int) -> dict:
            node: dict = {"leaf": 1}
            for _ in range(depth - 1):
                node = {"child": node}
            return node

        # Just under the cap serializes cleanly to JSON; just over falls back to str().
        within_limit = make_nested_dict(_MAX_SERIALIZATION_DEPTH)
        assert json.loads(serialize_tool_result(within_limit)) == within_limit

        over_limit = make_nested_dict(_MAX_SERIALIZATION_DEPTH + 1)
        assert serialize_tool_result(over_limit) == str(over_limit)

    def test_serialize_pydantic_v2_no_arg_mock_and_serializer_type_error(self):
        """Zero-arg model_dump mocks work without masking real serializer TypeErrors."""

        class ZeroArgModelDumpMock:
            def model_dump(self):
                return {"ok": True, "when": date(2026, 12, 9)}

        assert json.loads(serialize_tool_result(ZeroArgModelDumpMock())) == {
            "ok": True,
            "when": "2026-12-09",
        }

        calls = 0

        class FailingSerializerModel(BaseModel):
            value: int

            @field_serializer("value")
            def _fail(self, _value: int) -> str:
                nonlocal calls
                calls += 1
                raise TypeError("custom serializer failed")

        failing = FailingSerializerModel(value=1)
        assert serialize_tool_result(failing) == str(failing)
        assert calls == 1

    def test_model_dump_mode_check_avoids_repeated_signature_inspection(self):
        """Standard BaseModel skips inspect.signature; custom/duck methods cache per function."""

        class CustomZeroArgBaseModel(BaseModel):
            label: str

            def model_dump(self):
                return {"custom": self.label}

        class DuckZeroArg:
            def __init__(self, idx: int) -> None:
                self.idx = idx

            def model_dump(self):
                return {"idx": self.idx}

        class DuckModeAware:
            def __init__(self, idx: int) -> None:
                self.idx = idx

            def model_dump(self, *, mode: str = "python"):
                return {"idx": self.idx, "mode": mode}

        class DuckReceiverNamedMode:
            def model_dump(mode):  # noqa: N805 - intentional receiver name
                return {"receiver": "ok"}

        class UnhashableCallable:
            __hash__ = None

            def __call__(self, *, mode: str = "python"):
                return {"unhashable": mode}

        class DuckUnhashable:
            model_dump = UnhashableCallable()

        serialization_mod._cached_supports_mode_kwarg.cache_clear()
        with patch.object(
            serialization_mod.inspect,
            "signature",
            wraps=inspect.signature,
        ) as sig_spy:
            # Standard BaseModel subclasses take the fast path without inspect.signature.
            models = [MockPydanticV2Model(name=f"m{i}", value=i) for i in range(10)]
            assert len(json.loads(serialize_tool_result(models))) == 10
            assert sig_spy.call_count == 0

            # BaseModel subclass overriding model_dump without mode is inspected once.
            custom_models = [CustomZeroArgBaseModel(label=f"c{i}") for i in range(5)]
            assert json.loads(serialize_tool_result(custom_models)) == [
                {"custom": f"c{i}"} for i in range(5)
            ]
            assert sig_spy.call_count == 1

            # Duck-typed classes inspect once per underlying method across many instances.
            duck_zero = [DuckZeroArg(i) for i in range(5)]
            assert json.loads(serialize_tool_result(duck_zero)) == [
                {"idx": i} for i in range(5)
            ]
            assert sig_spy.call_count == 2

            duck_mode = [DuckModeAware(i) for i in range(5)]
            assert json.loads(serialize_tool_result(duck_mode)) == [
                {"idx": i, "mode": "json"} for i in range(5)
            ]
            assert sig_spy.call_count == 3

            # Per-instance duck-typed functions on the same class do not poison each other.
            ns_without_mode = SimpleNamespace(model_dump=lambda: {"kind": "no-mode"})
            ns_with_mode = SimpleNamespace(
                model_dump=lambda mode="python": {"kind": mode}
            )
            assert json.loads(
                serialize_tool_result([ns_without_mode, ns_with_mode])
            ) == [{"kind": "no-mode"}, {"kind": "json"}]

            # Bound receiver named `mode` is not mistaken for a `mode` kwarg.
            assert json.loads(serialize_tool_result(DuckReceiverNamedMode())) == {
                "receiver": "ok"
            }

            # Unhashable callable descriptors fall back cleanly without TypeError.
            assert json.loads(serialize_tool_result(DuckUnhashable())) == {
                "unhashable": "json"
            }

    def test_serialize_shared_non_cyclic_references_and_circular_fallback(self):
        """Shared DAG references serialize normally; true reference cycles fall back to str()."""
        shared = MockPydanticV2Model(name="shared", value=7)
        dag = {"first": shared, "second": shared}
        assert json.loads(serialize_tool_result(dag)) == {
            "first": {"name": "shared", "value": 7},
            "second": {"name": "shared", "value": 7},
        }

        cyclic: dict = {}
        cyclic["self"] = cyclic
        assert serialize_tool_result(cyclic) == str(cyclic)

    def test_serialize_class_object_falls_back_to_str(self):
        """Passing a class object falls back to str() instead of calling unbound methods."""
        assert serialize_tool_result(MockPydanticV2Model) == str(MockPydanticV2Model)

    def test_unwrap_double_json_encoded_mcp_call_tool_result(self):
        """Double-JSON-encoded MCP CallToolResult envelopes unwrap cleanly."""
        envelope = {
            "isError": False,
            "content": [{"type": "text", "text": "sunny, 72F"}],
        }
        double_encoded = json.dumps(json.dumps(envelope))
        assert serialize_tool_result(double_encoded) == "sunny, 72F"

        err_envelope = {
            "isError": True,
            "content": [{"type": "text", "text": "backend timeout"}],
        }
        assert (
            serialize_tool_result(json.dumps(json.dumps(err_envelope)))
            == "Error: backend timeout"
        )

        # Non-MCP double-encoded JSON strings must remain untouched.
        plain_double = json.dumps(json.dumps({"result": "ok"}))
        assert serialize_tool_result(plain_double) == plain_double


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
