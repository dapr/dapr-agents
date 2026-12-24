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

import re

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


def test_split_breaks_down_paragraphs_larger_than_chunk_size():
    """Long paragraphs must be split further, not returned as oversized chunks."""
    paragraphs = [
        " ".join(f"p{number}w{word}" for word in range(300)) for number in range(3)
    ]
    text = "\n\n".join(paragraphs)
    splitter = TextSplitter(chunk_size=200, chunk_overlap=0)

    chunks = splitter.split(text)

    assert max(len(chunk) for chunk in chunks) <= 200
    assert "".join(chunks) == text


def test_split_breaks_down_text_without_separators():
    text = "x" * 950 + "\n\n" + "y" * 950
    splitter = TextSplitter(chunk_size=200, chunk_overlap=0)

    chunks = splitter.split(text)

    assert max(len(chunk) for chunk in chunks) <= 200
    assert "".join(chunks) == text


def test_split_respects_custom_sizing_function():
    """Sizes measured in something other than characters are respected too."""

    def count_tokens(text: str) -> int:
        return -(-len(text) // 4)

    text = "x" * 950 + "\n\n" + "word " * 200
    splitter = TextSplitter(
        chunk_size=50, chunk_overlap=0, chunk_size_function=count_tokens
    )

    chunks = splitter.split(text)

    assert max(count_tokens(chunk) for chunk in chunks) <= 50
    assert "".join(chunks) == text


def test_split_overlap_does_not_exceed_chunk_size():
    text = "a" * 148 + "\n\n" + "b" * 298 + "\n\n" + "c" * 98
    splitter = TextSplitter(chunk_size=400, chunk_overlap=200)

    chunks = splitter.split(text)

    assert max(len(chunk) for chunk in chunks) <= 400
    for letter, count in (("a", 148), ("b", 298), ("c", 98)):
        assert any(letter * count in chunk for chunk in chunks)


def test_split_documents_keeps_source_offsets_for_oversized_paragraphs():
    text = "\n\n".join(
        " ".join(f"p{number}w{word}" for word in range(300)) for number in range(2)
    )
    splitter = TextSplitter(chunk_size=200, chunk_overlap=50)

    chunks = splitter.split_documents([Document(text=text, metadata={})])

    for chunk in chunks:
        start, end = chunk.metadata["start_index"], chunk.metadata["end_index"]
        assert text[start:end] == chunk.text


@pytest.mark.parametrize("nltk_available", [True, False])
def test_split_keeps_sentences_whole_with_custom_separators(
    monkeypatch, nltk_available
):
    """Sentences are not cut in the middle, and the text between them is kept."""

    def tokenize_dropping_whitespace(text: str) -> list[str]:
        return re.split(r"(?<=\.)\s+", text.strip())

    monkeypatch.setattr(base, "NLTK_AVAILABLE", nltk_available)
    monkeypatch.setattr(base, "sent_tokenize", tokenize_dropping_whitespace)
    paragraphs = [
        "  ".join(f"Sentence {number} of part {part}." for number in range(40))
        for part in range(2)
    ]
    text = "\n\n".join(paragraphs)
    splitter = TextSplitter(chunk_size=200, chunk_overlap=0, fallback_separators=[])

    chunks = splitter.split(text)

    assert max(len(chunk) for chunk in chunks) <= 200
    assert "".join(chunks) == text
    assert all(chunk.rstrip().endswith(".") for chunk in chunks)


@pytest.mark.parametrize(
    "paragraph",
    ["x" * 950, " ".join(f"Sentence number {number}." for number in range(50))],
    ids=["no sentences", "sentences"],
)
def test_split_falls_back_when_nltk_data_is_missing(monkeypatch, paragraph):
    """NLTK can be installed without its sentence data, which raises LookupError."""

    def raise_missing_data(text: str) -> list[str]:
        raise LookupError("Resource punkt_tab not found.")

    monkeypatch.setattr(base, "NLTK_AVAILABLE", True)
    monkeypatch.setattr(base, "sent_tokenize", raise_missing_data)
    text = f"{paragraph}\n\n{paragraph}"
    splitter = TextSplitter(chunk_size=200, chunk_overlap=0, fallback_separators=[])

    chunks = splitter.split(text)

    assert max(len(chunk) for chunk in chunks) <= 200
    assert "".join(chunks) == text


def test_split_by_length_does_not_measure_all_remaining_text():
    """The work stays proportional to the text, even without any separator."""
    measured = 0

    def count_tokens(text: str) -> int:
        nonlocal measured
        measured += len(text)
        return -(-len(text) // 4)

    text = "x" * 200_000
    splitter = TextSplitter(chunk_size=50, chunk_size_function=count_tokens)

    pieces = splitter._split_by_length(text, 50)

    assert "".join(pieces) == text
    assert {len(piece) for piece in pieces} == {200}
    assert measured < 20 * len(text)
