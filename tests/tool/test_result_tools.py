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

"""The tools that look up what was left out of a shortened result."""

from typing import Any, Callable

import pytest

from dapr_agents.tool.result_tools import ToolResultLookup, lookup_note, result_ref
from dapr_agents.tool.results import shorten_replies
from dapr_agents.tool.utils.serialization import serialize_tool_result
from dapr_agents.types import ToolError

LIMIT = 1_000
LETTERS = "abcdefghij" * 500  # 5,000 characters


def _tool(name: str, text: str) -> Callable[..., str]:
    """The tool ``name`` of an agent whose run has one result, ``text``."""

    def find_result(ref: str) -> str:
        if ref != result_ref(text):
            raise ToolError(f"no full result with ref {ref}")
        return text

    [tool] = [t for t in ToolResultLookup(find_result, LIMIT).tools() if t.name == name]
    return lambda **arguments: tool.run(**{"ref": result_ref(text), **arguments})


def _read(text: str, **arguments: Any) -> str:
    return _tool("read_tool_result", text)(**arguments)


def _search(text: str, *phrases: str, **arguments: Any) -> str:
    return _tool("search_tool_result", text)(phrases=list(phrases), **arguments)


def test_note_names_the_ref_the_tools_take():
    ref = lookup_note(LETTERS).split("under ref ")[1][:12]
    assert LETTERS[700:720] in _read(LETTERS, ref=ref, offset=700)


def test_unknown_ref_is_an_error():
    with pytest.raises(ToolError, match="no full result with ref 0000"):
        _read(LETTERS, ref="0000")


def test_lone_surrogates_have_a_ref():
    assert "characters 0 to 3 of 3" in _read("\ud800" * 3)


@pytest.mark.parametrize("phrase", ["a", "abcdefghij" * 10])
def test_answers_are_not_shortened_again(phrase):
    found = _search(LETTERS, phrase, max_matches=5_000, context=5_000)
    part = _read(LETTERS, limit=5_000)
    replies = [{"role": "tool", "content": answer} for answer in (part, found)]
    assert shorten_replies(replies, LIMIT, lookup_note) == replies


def test_reading_on_from_the_offset_each_part_names_gives_the_whole_text():
    heading, seen = _read(LETTERS).split("\n", 1)
    while "read on" in heading:
        offset = int(heading.split("from offset ")[1].rstrip("]"))
        heading, part = _read(LETTERS, offset=offset).split("\n", 1)
        seen += part
    assert seen == LETTERS


def test_limit_shortens_a_part():
    assert _read(LETTERS, offset=10, limit=5) == (
        "[characters 10 to 15 of 5000; read on from offset 15]\nabcde"
    )


def test_reading_past_the_end_says_where_the_end_is():
    assert _read("abc", offset=900) == "[characters 3 to 3 of 3]\n"


def test_search_gives_count_offset_and_surroundings():
    text = "." * 700 + "ERROR 42P07" + "." * 700
    assert _search(text, "error", context=3) == (
        "[1 matches in 1411 characters, 1 shown]\n--- offset 700\n...ERROR 42"
    )


def test_search_finds_any_of_the_phrases():
    found = _search("one two three", "three", "ONE", context=0)
    assert found.endswith("--- offset 0\none\n--- offset 8\nthree")


@pytest.mark.parametrize("phrase", ["a.c", r"\\server"])
def test_phrases_are_plain_text(phrase):
    assert _search(r"a.c abc \\server", phrase).startswith("[1 matches")


@pytest.mark.parametrize("max_matches", [0, 2])
def test_search_counts_the_matches_it_does_not_show(max_matches):
    found = _search(LETTERS, "a", max_matches=max_matches, context=0)
    assert found.startswith(f"[500 matches in 5000 characters, {max_matches} shown]")


def test_surroundings_of_neighbouring_matches_are_not_repeated():
    found = _search("0123a5b789", "a", "b", context=2)
    assert found.endswith("--- offset 4\n23a5b\n--- offset 6\nb78")


@pytest.mark.parametrize(
    "phrase",
    ['"city": "München"', "FÜR österreich", "漢字", '"paid"\nToday', r"C:\docs"],
)
def test_search_finds_text_that_json_spells_differently(phrase):
    rows = {
        "city": "München",
        "stamp": "für Österreich",
        "sign": "漢字",
        "note": 'Marked "paid"\ntoday',
        "path": r"C:\docs",
    }
    assert _search(serialize_tool_result(rows), phrase).startswith("[1 matches")


def test_search_tells_sharp_s_from_ss():
    assert _search("Masse: 3 kg, Maße: 5 cm", "MAße").startswith("[1 matches")


def test_search_for_a_phrase_that_almost_matches_is_quick():
    rows = {"text": "漢" * 99 + "字"}
    assert _search(serialize_tool_result(rows), "漢" * 100).startswith("[0 matches")


@pytest.mark.parametrize("context", [300, 100_000])
def test_search_shows_the_match_however_much_context_is_asked_for(context):
    needle = "NEEDLE" * 16
    found = _search("." * 5_000 + needle + "." * 5_000, needle, context=context)
    assert needle in found
