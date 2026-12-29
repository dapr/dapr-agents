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

from dapr_agents.llm.utils.request import RequestHandler
from dapr_agents.types.message import AssistantMessage, SystemMessage, UserMessage


class TestNormalizeChatMessages:
    def test_single_string(self) -> None:
        assert RequestHandler.normalize_chat_messages("hello") == [
            {"role": "user", "content": "hello"}
        ]

    def test_nested_lists_preserve_order(self) -> None:
        result = RequestHandler.normalize_chat_messages([["m1", "m2"], "m3"])
        assert [m["content"] for m in result] == ["m1", "m2", "m3"]

    def test_deeply_nested_mixed_iterables_preserve_order(self) -> None:
        nested = [
            SystemMessage(content="sys"),
            (
                UserMessage(content="u1"),
                (x for x in [{"role": "assistant", "content": "a1"}, "u2"]),
            ),
            [AssistantMessage(content="a2"), "u3"],
        ]
        result = RequestHandler.normalize_chat_messages(nested)
        assert [(m["role"], m["content"]) for m in result] == [
            ("system", "sys"),
            ("user", "u1"),
            ("assistant", "a1"),
            ("user", "u2"),
            ("assistant", "a2"),
            ("user", "u3"),
        ]

    def test_empty_and_nested_empty_iterables(self) -> None:
        assert RequestHandler.normalize_chat_messages([]) == []
        assert RequestHandler.normalize_chat_messages([[], ()]) == []

    @pytest.mark.parametrize(
        "payload",
        [b"hello", bytearray(b"hello"), memoryview(b"hello")],
        ids=["bytes", "bytearray", "memoryview"],
    )
    def test_rejects_bytes_like_objects_with_actual_type(self, payload: object) -> None:
        with pytest.raises(
            ValueError, match=f"Unsupported message format: {type(payload)}"
        ):
            RequestHandler.normalize_chat_messages(payload)  # type: ignore[arg-type]

    def test_rejects_invalid_role_and_unsupported_scalar(self) -> None:
        with pytest.raises(ValueError, match="Unrecognized role 'invalid'"):
            RequestHandler.normalize_chat_messages({"role": "invalid", "content": "x"})
        with pytest.raises(
            ValueError, match="Unsupported message format: <class 'int'>"
        ):
            RequestHandler.normalize_chat_messages(42)  # type: ignore[arg-type]

    def test_dict_preserves_extra_fields(self) -> None:
        msg = {"role": "tool", "content": "42", "tool_call_id": "call_1", "name": "add"}
        assert RequestHandler.normalize_chat_messages(msg) == [msg]
