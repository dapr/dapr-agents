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

"""Shortening the tool replies of one turn until a workflow step can carry them."""

import json
from typing import Any, Dict, List

import pytest

from dapr_agents.tool.results import SHORTENED_TURN_BYTES, shorten_replies

HUGE = "".join(f"row {i}, " for i in range(300_000))
#: Six JSON bytes per character, so it is shortened in more than one step.
HUGE_CHINESE = "".join(chr(0x4E00 + i % 20_000) for i in range(600_000))


def _reply(content: Any, call_id: str = "c1") -> Dict[str, Any]:
    return {"role": "tool", "name": "t", "tool_call_id": call_id, "content": content}


def _turn_bytes(replies: List[Dict[str, Any]]) -> int:
    return len(json.dumps(replies).encode())


def test_turn_of_almost_the_limit_is_left_alone():
    replies = [_reply("x" * 990_000, f"c{i}") for i in range(2)]
    assert shorten_replies(replies) == replies


@pytest.mark.parametrize("text", [HUGE, HUGE_CHINESE], ids=["ascii", "chinese"])
def test_marker_says_exactly_which_characters_are_missing(text):
    [reply] = shorten_replies([_reply(text)])
    head, rest = reply["content"].split("\n[... characters ")
    start, end = rest.split(f" of {len(text)} ")[0].split(" to ")
    tail = rest.split(" ...]\n")[1]
    assert head and head == text[: int(start)]
    assert tail and tail == text[int(end) :]


def test_small_results_survive_next_to_a_huge_one():
    small, huge = _reply("order 17 is paid", "c1"), _reply(HUGE, "c2")
    assert shorten_replies([small, huge])[0] == small


def test_replies_given_are_not_changed():
    reply = _reply(HUGE)
    shorten_replies([reply])
    assert reply == _reply(HUGE)


@pytest.mark.parametrize("content", [None, [{"type": "image"}]])
def test_only_text_is_shortened(content):
    assert shorten_replies([_reply(content), _reply(HUGE)])[0] == _reply(content)


@pytest.mark.parametrize("char", ["x", "漢", "😀", "\ud800", '"'])
def test_turn_fits_whatever_its_characters_cost_in_json(char):
    replies = [_reply(char * 600_000, f"c{i}") for i in range(4)]
    assert _turn_bytes(shorten_replies(replies)) <= SHORTENED_TURN_BYTES


def test_a_thousand_long_replies_fit_in_call_order():
    replies = [_reply("漢" * 5_000, f"c{i}") for i in range(1_000)]
    shortened = shorten_replies(replies)
    assert _turn_bytes(shortened) <= SHORTENED_TURN_BYTES
    assert [r["tool_call_id"] for r in shortened] == [f"c{i}" for i in range(1_000)]
