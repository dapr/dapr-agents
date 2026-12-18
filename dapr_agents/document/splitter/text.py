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

from dapr_agents.document.splitter.base import SplitterBase
from typing import List, Optional
import logging

logger = logging.getLogger(__name__)


class TextSplitter(SplitterBase):
    """
    Concrete implementation of the SplitterBase class.
    Splits text using a primary separator, fallback strategies,
    and applies size limits and overlap logic.
    """

    def split(self, text: str) -> List[str]:
        """
        Splits input text into chunks using a hierarchical strategy.

        Steps:
        1. Adjusts the effective chunk size to account for metadata space.
        2. If the text is smaller than the adjusted chunk size, returns it as a single chunk.
        3. Splits text adaptively using primary and fallback methods.
        4. Merges smaller chunks into valid sizes while maintaining overlap.

        For the regex fallback, the effective chunk size is a merge target,
        not a hard upper bound. Oversized fallback segments remain intact
        rather than being split by character position, so the returned chunks
        can exceed that target.

        Args:
            text (str): The text to be split.

        Returns:
            List[str]: List of merged text chunks.
        """
        _, chunks = self._split_parts(text)
        return chunks

    def _split_document_chunks(
        self, text: str
    ) -> list[tuple[str, Optional[int], Optional[int]]]:
        # Keep the existing adapter for custom implementations of split or its steps.
        cls = type(self)
        if (
            cls.split is not TextSplitter.split
            or cls._merge_splits is not SplitterBase._merge_splits
            or cls._split_adaptively is not SplitterBase._split_adaptively
        ):
            return super()._split_document_chunks(text)

        part_ranges: list[tuple[int, int]] = []
        parts, chunks = self._split_parts(text, part_ranges=part_ranges)
        source_ranges = []
        cursor = 0
        for part in parts:
            start = text.find(part, cursor)
            if start == -1:
                return self._find_chunk_offsets(text, chunks)
            cursor = start + len(part)
            source_ranges.append((start, cursor))

        result = []
        for chunk, (first, past_last) in zip(chunks, part_ranges):
            start = source_ranges[first][0]
            end = source_ranges[past_last - 1][1]
            if text[start:end] == chunk:
                result.append((chunk, start, end))
            else:
                result.append((chunk, None, None))
        return result

    def _split_parts(
        self, text: str, *, part_ranges: Optional[list[tuple[int, int]]] = None
    ) -> tuple[list[str], list[str]]:
        # Step 1: Adjust effective chunk size
        effective_chunk_size = self.chunk_size - self.reserved_metadata_size
        logger.debug(f"Effective chunk size: {effective_chunk_size}")

        # Step 2: Short-circuit for small texts
        if self._get_chunk_size(text) <= effective_chunk_size:
            logger.debug(
                "Text size is smaller than effective chunk size. Returning as a single chunk."
            )
            if part_ranges is not None:
                part_ranges.append((0, 1))
            return [text], [text]

        # Step 3: Use adaptive splitting strategy
        chunks = self._split_adaptively(text)
        logger.debug(f"Initial split into {len(chunks)} chunks.")

        # Step 4: Merge smaller chunks into valid sizes with overlap
        if part_ranges is None:
            merged_chunks = self._merge_splits(chunks, effective_chunk_size)
        else:
            merged_chunks = self._merge_splits(
                chunks, effective_chunk_size, part_ranges=part_ranges
            )
        logger.debug(f"Merged into {len(merged_chunks)} chunks with overlap.")

        return chunks, merged_chunks
