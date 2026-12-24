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

from pydantic import BaseModel, ConfigDict, Field
from abc import ABC, abstractmethod
from typing import List, Optional, Callable
from dapr_agents.types.document import Document
import re
import logging

try:
    from nltk.tokenize import sent_tokenize

    NLTK_AVAILABLE = True
except ImportError:
    sent_tokenize = None
    NLTK_AVAILABLE = False

logger = logging.getLogger(__name__)


class SplitterBase(BaseModel, ABC):
    """
    Base class for defining text splitting strategies.
    Provides common utilities for breaking text into smaller chunks
    based on separators, regex patterns, or sentence-based splitting.
    """

    chunk_size: int = Field(
        default=4000,
        description="Maximum size of chunks (in characters or tokens).",
        gt=0,
    )
    chunk_overlap: int = Field(
        default=200,
        description="Overlap size between chunks for context continuity.",
        ge=0,
    )
    chunk_size_function: Callable[[str], int] = Field(
        default=len,
        description="Function to calculate chunk size (e.g., by characters or tokens).",
    )
    separator: Optional[str] = Field(
        default="\n\n", description="Primary separator for splitting text."
    )
    fallback_separators: List[str] = Field(
        default_factory=lambda: ["\n", " "],
        description="Fallback separators if the primary separator fails.",
    )
    fallback_regex: str = Field(
        default=r"[^,.;。？！]+[,.;。？！]",
        description="Improved regex pattern for fallback splitting.",
    )
    reserved_metadata_size: int = Field(
        default=0, description="Tokens reserved for metadata.", ge=0
    )

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @abstractmethod
    def split(self, text: str) -> List[str]:
        """
        Abstract method to be implemented by child classes for splitting text.

        Args:
            text (str): The text to be split.

        Returns:
            List[str]: List of text chunks.
        """
        pass

    def _get_chunk_size(self, text: str) -> int:
        """
        Calculate the size of a chunk based on the provided chunk_size_function.

        Args:
            text (str): The input text.

        Returns:
            int: The size of the text chunk.
        """
        return self.chunk_size_function(text)

    def _merge_splits(self, splits: List[str], max_size: int) -> List[str]:
        """
        Merge splits into chunks while ensuring size constraints and meaningful overlaps.

        Unlike other implementations, this method prioritizes sentence boundaries
        when creating overlaps, ensuring that each chunk remains contextually meaningful.

        Args:
            splits (List[str]): The text segments to be merged.
            max_size (int): Maximum allowed size for each chunk.

        Returns:
            List[str]: The resulting merged chunks.
        """
        if not splits:
            return []

        chunks = []  # Store finalized chunks
        current_chunk = []  # Collect splits for the current chunk
        current_size = 0  # Track the size of the current chunk

        for split in splits:
            split_size = self._get_chunk_size(split)

            # If adding the current split exceeds max_size, finalize the current
            # chunk first. If current_chunk is empty, there's nothing to finalize
            # and split is simply appended below, becoming its own chunk if it
            # alone exceeds max_size.
            if current_size + split_size > max_size and current_chunk:
                # Finalize the current chunk
                full_chunk = "".join(current_chunk)
                chunks.append(full_chunk)

                # Logging information for overlap and chunk size
                logger.debug(
                    f"Chunk {len(chunks)} finalized. Size: {current_size}. Overlap size: {self.chunk_overlap}"
                )

                # Create an overlap using sentences from the current chunk
                overlap = []
                overlap_size = 0
                for sentence in reversed(current_chunk):
                    sentence_size = self._get_chunk_size(sentence)
                    if overlap_size + sentence_size > self.chunk_overlap:
                        break
                    overlap.insert(0, sentence)
                    overlap_size += sentence_size

                # Drop the oldest overlap when it would push the new chunk over max_size
                while overlap and overlap_size + split_size > max_size:
                    overlap_size -= self._get_chunk_size(overlap.pop(0))

                # Logging information for overlap content
                logger.debug(f"Chunk {len(chunks)} overlap: {''.join(overlap)}")

                # Start the new chunk with the overlap
                current_chunk = overlap
                current_size = overlap_size

            # Add the current split to the ongoing chunk. This must happen
            # unconditionally (not just in the size-fits branch above), or the
            # split that triggered finalization above would be dropped entirely.
            current_chunk.append(split)
            current_size += split_size

        # Finalize the last chunk
        if current_chunk:
            chunks.append("".join(current_chunk))
            logger.debug(f"Chunk {len(chunks)} finalized. Size: {current_size}.")

        return chunks

    def _split_by_separators(self, text: str, separators: List[str]) -> List[str]:
        """
        Split text using a prioritized list of separators while keeping separators in chunks.

        For each separator in the provided list, attempt to split the text. The separator
        is appended to each split except the last one to preserve structure.

        Args:
            text (str): The input text to split.
            separators (List[str]): List of separators in order of priority.

        Returns:
            List[str]: A list of non-empty splits with separators retained.
        """
        for separator in separators:
            if separator in text:
                parts = text.split(separator)
                result = []
                for i, part in enumerate(parts):
                    # Add separator to all splits except the last one
                    if i < len(parts) - 1:
                        result.append(part + separator)
                    else:
                        result.append(part)
                # Return non-empty chunks only
                return [chunk for chunk in result if chunk.strip()]
        return [text.strip()]

    def _split_oversized(self, text: str, max_size: int) -> List[str]:
        """
        Break a split that is larger than max_size into pieces that fit.

        Tries each separator in order, then sentences, and cuts by length only when
        nothing else applies. Joining the pieces gives back the original text.

        Args:
            text (str): The split to break down.
            max_size (int): Maximum allowed size for each piece.

        Returns:
            List[str]: The pieces, or the unchanged text if it already fits.
        """
        if max_size <= 0 or self._get_chunk_size(text) <= max_size:
            return [text]

        for separator in filter(None, [self.separator, *self.fallback_separators]):
            *head, tail = text.split(separator)
            parts = [part + separator for part in head]
            if tail:
                parts.append(tail)
            if len(parts) > 1:
                break
        else:
            parts = self._slice_at_sentences(text)
            if len(parts) <= 1:
                return self._split_by_length(text, max_size)

        return [
            piece for part in parts for piece in self._split_oversized(part, max_size)
        ]

    def _slice_at_sentences(self, text: str) -> List[str]:
        """
        Cut text where each sentence starts, keeping everything between sentences.

        Args:
            text (str): The input text to split.

        Returns:
            List[str]: Slices that join back to the original text, or the whole text
                as one slice if a sentence cannot be found in it.
        """
        try:
            sentences = self._split_by_sentences(text)
        except LookupError:
            # NLTK is installed but its sentence data is not
            sentences = self._regex_split(text)

        starts = []
        cursor = 0
        for sentence in sentences:
            position = text.find(sentence, cursor)
            if position == -1:
                return [text]
            starts.append(position)
            cursor = position + len(sentence)

        bounds = [0, *starts[1:], len(text)]
        return [
            text[start:end] for start, end in zip(bounds, bounds[1:]) if start < end
        ]

    def _split_by_length(self, text: str, max_size: int) -> List[str]:
        """
        Cut text into the longest pieces that fit in max_size.

        Args:
            text (str): The input text to split.
            max_size (int): Maximum allowed size for each piece.

        Returns:
            List[str]: The pieces, each at least one character long.
        """
        if self.chunk_size_function is len:
            return [text[i : i + max_size] for i in range(0, len(text), max_size)]

        pieces = []
        start = 0
        while start < len(text):
            # Sizes may be in tokens, so search for the cut. Growing the window from
            # max_size avoids measuring all of the remaining text for every piece.
            remaining = len(text) - start
            low, high = 1, min(max_size, remaining)
            while self._get_chunk_size(text[start : start + high]) <= max_size:
                low = high
                if high == remaining:
                    break
                high = min(high * 2, remaining)
            while low < high:
                middle = (low + high + 1) // 2
                if self._get_chunk_size(text[start : start + middle]) <= max_size:
                    low = middle
                else:
                    high = middle - 1
            pieces.append(text[start : start + low])
            start += low
        return pieces

    def _split_by_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences using NLTK if available, or fallback to regex.

        Args:
            text (str): The input text to split.

        Returns:
            List[str]: List of sentences split from the text.
        """
        if NLTK_AVAILABLE:
            return sent_tokenize(text)
        return self._regex_split(text)

    def _regex_split(self, text: str) -> List[str]:
        """
        Split text using the fallback regex, retaining separators.

        Args:
            text (str): The input text to split.

        Returns:
            List[str]: List of text segments split using regex.
        """
        matches = re.findall(self.fallback_regex, text)
        return [match for match in matches if match.strip()]

    def _split_adaptively(self, text: str) -> List[str]:
        """
        Adaptively split text using separators, fallback methods, and regex.

        Args:
            text (str): The input text to split.

        Returns:
            List[str]: List of adaptively split text segments.
        """
        # Try primary separator first
        chunks = self._split_by_separators(text, [self.separator])

        # Use fallback separators if the primary separator fails
        if len(chunks) <= 1:
            chunks = self._split_by_separators(text, self.fallback_separators)

        # Finally, fallback to sentence-based or regex splitting
        if len(chunks) <= 1:
            chunks = self._split_by_sentences(text)

        return chunks

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents into smaller chunks while retaining metadata.

        Each emitted chunk includes the following metadata:
        - `chunk_number` (int): 1-based index of the chunk.
        - `total_chunks` (int): Total number of chunks produced from the document.
        - `start_index` (Optional[int]): 0-based character start offset in the source document
          such that `doc.text[start_index:end_index] == chunk.text`, or `None` if the chunk
          is not an exact literal substring of `doc.text` (e.g. when whitespace is normalized
          or dropped during splitting).
        - `end_index` (Optional[int]): 0-based character end offset in the source document,
          or `None` if the chunk is not an exact substring.
        - `chunk_length` (int): Length of the chunk according to `chunk_size_function`.

        Args:
            documents (List[Document]): List of documents to be split.

        Returns:
            List[Document]: List of chunked documents with updated metadata.
        """
        chunked_documents = []
        for doc in documents:
            text_chunks = self.split(doc.text)

            cursor = 0
            for chunk_num, chunk in enumerate(text_chunks):
                chunk_len = len(chunk)
                start_index = doc.text.find(chunk, cursor)

                if start_index != -1:
                    end_index = start_index + chunk_len
                    cursor = start_index + 1
                else:
                    start_index = None
                    end_index = None

                metadata = doc.metadata.copy() if doc.metadata else {}
                metadata.update(
                    {
                        "chunk_number": chunk_num + 1,
                        "total_chunks": len(text_chunks),
                        "start_index": start_index,
                        "end_index": end_index,
                        "chunk_length": self._get_chunk_size(chunk),
                    }
                )
                chunked_documents.append(Document(metadata=metadata, text=chunk))

        return chunked_documents
