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

from dapr_agents.document.splitter import base
from dapr_agents.document.splitter.text import TextSplitter
from dapr_agents.types.document import Document


def test_merge_splits_does_not_drop_content_that_triggers_finalization():
    """A split that overflows the current chunk must still end up in the
    output somewhere, not be silently discarded when the in-progress chunk
    is finalized to make room for it."""
    splitter = TextSplitter(
        chunk_size=10150, chunk_overlap=0, separator=None, fallback_separators=[]
    )
    splits = ["A" * 100, "B" * 100, "C" * 3000]

    merged = splitter._merge_splits(splits, max_size=150)

    combined = "".join(merged)
    assert combined.count("A") == 100
    assert combined.count("B") == 100
    assert combined.count("C") == 3000


def test_merge_splits_respects_max_size_for_normal_splits():
    splitter = TextSplitter(
        chunk_size=10150, chunk_overlap=0, separator=None, fallback_separators=[]
    )
    splits = ["A" * 50, "B" * 50, "C" * 50, "D" * 50]

    merged = splitter._merge_splits(splits, max_size=100)

    assert merged == ["A" * 50 + "B" * 50, "C" * 50 + "D" * 50]


def test_merge_splits_with_overlap_carries_previous_content_forward():
    splitter = TextSplitter(
        chunk_size=10150, chunk_overlap=10, separator=None, fallback_separators=[]
    )
    splits = ["A" * 50, "B" * 50, "C" * 50]

    merged = splitter._merge_splits(splits, max_size=100)

    assert len(merged) >= 2
    # every split must appear in at least one chunk; none dropped
    combined = "".join(merged)
    assert combined.count("A") == 50
    assert combined.count("B") == 50
    assert combined.count("C") == 50


def test_split_short_text_returns_single_chunk():
    splitter = TextSplitter(chunk_size=100, chunk_overlap=0)
    text = "short text"

    assert splitter.split(text) == [text]


def test_split_long_text_preserves_all_content():
    splitter = TextSplitter(chunk_size=50, chunk_overlap=0, separator="\n\n")
    text = "\n\n".join(f"paragraph {i} " + "x" * 40 for i in range(10))

    chunks = splitter.split(text)

    for i in range(10):
        assert any(f"paragraph {i} " in chunk for chunk in chunks), (
            f"paragraph {i} missing from output chunks"
        )


def test_split_documents_preserves_source_offsets_with_overlap():
    source = "alpha beta gamma"
    splitter = TextSplitter(chunk_size=11, chunk_overlap=5)
    chunks = splitter.split_documents([Document(text=source)])

    assert len(chunks) == 2
    for chunk in chunks:
        start = chunk.metadata["start_index"]
        end = chunk.metadata["end_index"]
        assert source[start:end] == chunk.text

    assert chunks[0].text == "alpha beta "
    assert (chunks[0].metadata["start_index"], chunks[0].metadata["end_index"]) == (
        0,
        11,
    )
    assert chunks[1].text == "beta gamma"
    assert (chunks[1].metadata["start_index"], chunks[1].metadata["end_index"]) == (
        6,
        16,
    )


def test_split_documents_preserves_character_offsets_with_custom_sizing_function():
    source = "alpha beta gamma delta"
    splitter = TextSplitter(
        chunk_size=2,
        chunk_overlap=0,
        chunk_size_function=lambda s: len(s.split()),
    )
    chunks = splitter.split_documents([Document(text=source)])

    assert len(chunks) == 2
    for chunk in chunks:
        start = chunk.metadata["start_index"]
        end = chunk.metadata["end_index"]
        assert source[start:end] == chunk.text
        assert chunk.metadata["chunk_length"] == 2

    assert (chunks[0].metadata["start_index"], chunks[0].metadata["end_index"]) == (
        0,
        11,
    )
    assert (chunks[1].metadata["start_index"], chunks[1].metadata["end_index"]) == (
        11,
        22,
    )


def test_split_documents_preserves_offsets_with_repeated_phrases():
    source = "item item item item"
    splitter = TextSplitter(chunk_size=10, chunk_overlap=4, separator=" ")
    chunks = splitter.split_documents([Document(text=source)])

    assert len(chunks) > 1
    last_start = -1
    for chunk in chunks:
        start = chunk.metadata["start_index"]
        end = chunk.metadata["end_index"]
        assert start > last_start
        assert source[start:end] == chunk.text
        last_start = start


def test_split_documents_reports_none_offsets_when_chunk_not_in_source():
    source = "a  b  c  d  e  f  g  h  i  j  k  l"
    splitter = TextSplitter(chunk_size=8, chunk_overlap=3, separator=" ")
    chunks = splitter.split_documents([Document(text=source)])

    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.metadata["start_index"] is None
        assert chunk.metadata["end_index"] is None


def test_split_documents_does_not_jump_backwards_on_duplicate_phrases():
    # In repetitive text, if a chunk cannot be found past cursor, it must not jump backward
    # to an earlier occurrence at position 0.
    class CustomSplitter(TextSplitter):
        def split(self, text: str):
            # Emits first chunk matching position 0, then an unmatchable chunk that contains
            # the same prefix as earlier, then a third chunk that matches later.
            return ["hello world", "unmatched piece", "repeated text"]

    source = "hello world and some other content with repeated text"
    splitter = CustomSplitter(chunk_size=20)
    chunks = splitter.split_documents([Document(text=source)])

    assert len(chunks) == 3
    assert chunks[0].metadata["start_index"] == 0
    assert chunks[0].metadata["end_index"] == 11

    # Unmatched chunk must be None, not jumping backward
    assert chunks[1].metadata["start_index"] is None
    assert chunks[1].metadata["end_index"] is None

    # Third chunk still resolves correctly after the cursor
    assert chunks[2].metadata["start_index"] == source.find("repeated text")
    assert chunks[2].metadata["end_index"] == source.find("repeated text") + len(
        "repeated text"
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("abcdefg", ["abcdefg"]),
        ("首句。末尾没有标点", ["首句。", "末尾没有标点"]),
        ("首句。末句。", ["首句。", "末句。"]),
        ("。首句。末句。", ["。首句。", "末句。"]),
        ("首句。。末句。", ["首句。", "。末句。"]),
    ],
)
def test_split_regex_fallback_preserves_all_content(monkeypatch, text, expected):
    monkeypatch.setattr(base, "NLTK_AVAILABLE", False)
    splitter = TextSplitter(chunk_size=4, chunk_overlap=0)

    chunks = splitter.split(text)

    assert chunks == expected
    assert "".join(chunks) == text


@pytest.mark.parametrize(
    ("pattern", "expected"),
    [
        (r"\d+", ["prefix12", "middle34", "tail"]),
        (r"(\d+)", ["prefix12", "middle34", "tail"]),
        (r"(\d)(\d)", ["prefix12", "middle34", "tail"]),
        (r"(?=\d)", ["prefix", "1", "2middle", "3", "4tail"]),
    ],
)
def test_split_custom_regex_preserves_unmatched_content(monkeypatch, pattern, expected):
    monkeypatch.setattr(base, "NLTK_AVAILABLE", False)
    splitter = TextSplitter(chunk_size=4, chunk_overlap=0, fallback_regex=pattern)
    text = "prefix12middle34tail"

    chunks = splitter.split(text)

    assert chunks == expected
    assert "".join(chunks) == text


def _exact_chunks(splitter, source):
    source_document = Document(text=source, metadata={"source": "case"})
    chunks = splitter.split_documents([source_document])
    assert splitter.split(source) == [chunk.text for chunk in chunks]
    assert all(chunk.metadata["source"] == "case" for chunk in chunks)
    return [
        (chunk.text, chunk.metadata["start_index"], chunk.metadata["end_index"])
        for chunk in chunks
    ]


@pytest.mark.parametrize("start", ["。", "甲"])
@pytest.mark.parametrize("size,overlap", [(2, 0), (3, 1)])
def test_literal_tail_uses_actual_later_repetition(monkeypatch, start, size, overlap):
    monkeypatch.setattr(base, "NLTK_AVAILABLE", False)
    splitter = TextSplitter(
        chunk_size=size, chunk_overlap=overlap, fallback_regex=r"(\d+)"
    )
    result = _exact_chunks(splitter, f"{start}1。重。2。")
    assert result == [(f"{start}1", 0, 2), ("。重。2", 2, 6), ("。", 6, 7)]


def test_wholly_reused_previous_chunk_keeps_same_start(monkeypatch):
    monkeypatch.setattr(base, "NLTK_AVAILABLE", False)
    splitter = TextSplitter(chunk_size=4, chunk_overlap=2, fallback_regex=r"(\d+)")
    assert _exact_chunks(splitter, "。1。重。2尾") == [
        ("。1", 0, 2),
        ("。1。重。2", 0, 6),
        ("尾", 6, 7),
    ]


def test_primary_repetition_has_offsets_from_actual_parts():
    splitter = TextSplitter(chunk_size=3, chunk_overlap=0, separator="a")
    assert _exact_chunks(splitter, "aaaaaaaa") == [
        ("aaa", 0, 3),
        ("aaa", 3, 6),
        ("aa", 6, 8),
    ]


def test_word_sized_overlap_returns_character_extents():
    splitter = TextSplitter(
        chunk_size=3,
        chunk_overlap=1,
        chunk_size_function=lambda text: len(text.split()),
    )
    assert _exact_chunks(splitter, "one two three four five") == [
        ("one two three ", 0, 14),
        ("three four five", 8, 23),
    ]


def test_normalized_nltk_chunks_have_none_at_actual_nonliteral_location(monkeypatch):
    monkeypatch.setattr(base, "NLTK_AVAILABLE", True)
    monkeypatch.setattr(base, "sent_tokenize", lambda _: ["A.", "B.", "A.", "B."])
    splitter = TextSplitter(
        chunk_size=4, chunk_overlap=0, separator="|", fallback_separators=[]
    )
    assert _exact_chunks(splitter, "A. B.A.B.") == [
        ("A.B.", None, None),
        ("A.B.", 5, 9),
    ]


def test_existing_subclass_custom_split_retains_inference_for_noncontiguous_pieces():
    class Subclass(TextSplitter):
        def split(self, text):
            return ["sample long phrase", "long", "tail"]

    splitter = Subclass(chunk_size=3, chunk_overlap=0)
    assert _exact_chunks(splitter, "sample long phrase tail") == [
        ("sample long phrase", 0, 18),
        ("long", 7, 11),
        ("tail", 19, 23),
    ]


def test_normalized_fallback_chunk_does_not_take_a_later_literal_span():
    splitter = TextSplitter(chunk_size=4, chunk_overlap=0, separator="|")

    assert _exact_chunks(splitter, "a  b a b z") == [
        ("a b ", None, None),
        ("a b ", 5, 9),
        ("z", 9, 10),
    ]
