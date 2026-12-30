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

"""
Tools that look up what was left out of a shortened tool result.

The full result stays in the workflow history of the run. ``lookup_note`` tells the
LLM its ref, and the tools find it by that. They are ordinary tools, run by the
agent's ``run_tool`` activity: an older worker that takes over the run answers
"tool not found" instead of failing it.
"""

import hashlib
import json
import re
from dataclasses import dataclass
from itertools import islice
from typing import Annotated, Callable, Iterable, Iterator, List, Optional

from pydantic import BaseModel, Field

from dapr_agents.tool.base import AgentTool

READ_TOOL_NAME = "read_tool_result"
SEARCH_TOOL_NAME = "search_tool_result"

#: Room an answer keeps for its first line, which says what part it shows.
_HEADING_CHARS = 100


class ReadToolResultArgs(BaseModel):
    """Arguments the LLM provides when invoking ``read_tool_result``."""

    ref: str = Field(..., description="The ref from the note in the shortened result.")
    offset: int = Field(0, ge=0, description="Position of the first character to read.")
    limit: Optional[int] = Field(
        None,
        ge=1,
        description="Most characters to return. Leave it out to read as much as fits.",
    )


class SearchToolResultArgs(BaseModel):
    """Arguments the LLM provides when invoking ``search_tool_result``."""

    ref: str = Field(..., description="The ref from the note in the shortened result.")
    phrases: List[Annotated[str, Field(min_length=1, max_length=100)]] = Field(
        ...,
        min_length=1,
        max_length=10,
        description=(
            "Texts to find, any of them, in upper or lower case. Plain text, not "
            "regular expressions."
        ),
    )
    max_matches: int = Field(20, ge=0, description="Most matches to show.")
    context: int = Field(
        150, ge=0, description="Characters to show on each side of a match."
    )


def result_ref(text: str) -> str:
    """The name of a full result, made from its content so that every replay and
    every lookup agree on it."""
    # surrogatepass: tools can return lone surrogates, which strict UTF-8 refuses.
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()[:12]


def lookup_note(text: str) -> str:
    """What the marker in a shortened ``text`` adds for an LLM that has the tools."""
    return (
        f" The full result is kept under ref {result_ref(text)}: search it with "
        f"{SEARCH_TOOL_NAME}, or read any part with {READ_TOOL_NAME}."
    )


@dataclass(frozen=True)
class ToolResultLookup:
    """
    Answers an LLM's questions about the full tool results of its run.

    Attributes:
        find_result: Returns the full result with a given ref, from the run that
            made the current tool call. Raises ``ToolError`` for an unknown ref.
        max_chars: The agent's limit per result. Answers stay within it, so they
            are not shortened again.
    """

    find_result: Callable[[str], str]
    max_chars: int

    def tools(self) -> List[AgentTool]:
        """The lookups as tools for the agent."""
        return [
            AgentTool(
                name=READ_TOOL_NAME,
                description="Read a part of a tool result that was shortened.",
                args_model=ReadToolResultArgs,
                func=self.read,
            ),
            AgentTool(
                name=SEARCH_TOOL_NAME,
                description=(
                    "Search the full text of a tool result that was shortened. "
                    "Returns the number of matches, and the offset and surroundings "
                    "of each."
                ),
                args_model=SearchToolResultArgs,
                func=self.search,
            ),
        ]

    def read(self, ref: str, offset: int, limit: Optional[int] = None) -> str:
        """Up to ``limit`` characters from ``offset`` on, or as many as fit."""
        text = self.find_result(ref)
        start = min(offset, len(text))
        end = min(start + min(limit or self._room, self._room), len(text))
        read_on = f"; read on from offset {end}" if end < len(text) else ""
        return (
            f"[characters {start} to {end} of {len(text)}{read_on}]\n{text[start:end]}"
        )

    def search(
        self, ref: str, phrases: List[str], max_matches: int, context: int
    ) -> str:
        """The first places where any of ``phrases`` occurs, with their surroundings."""
        text = self.find_result(ref)
        pattern = _any_of(phrases)
        total = sum(1 for _ in pattern.finditer(text))
        first = islice(pattern.finditer(text), max_matches)
        # At most a third on each side leaves a third for the match itself.
        excerpts = _excerpts(text, first, min(context, self._room // 3))
        shown = _fitting(excerpts, self._room)
        return (
            f"[{total} matches in {len(text)} characters, {len(shown)} shown]"
            + "".join(shown)
        )

    @property
    def _room(self) -> int:
        """Characters an answer has for the text itself."""
        return self.max_chars - _HEADING_CHARS


def _any_of(phrases: List[str]) -> re.Pattern[str]:
    """
    Finds each phrase as it is, and as it is written in a structured result.

    Those are recorded as JSON, which writes a quote as ``\\"`` and "ü" as ``\\u00fc``.
    """
    quoted = [json.dumps(phrase, ensure_ascii=False)[1:-1] for phrase in phrases]
    texts = [*phrases, *quoted]
    patterns = dict.fromkeys([*map(re.escape, texts), *map(_in_ascii, texts)])
    return re.compile("|".join(patterns), re.IGNORECASE)


def _in_ascii(text: str) -> str:
    """Matches ``text`` with JSON escapes for its non-ASCII characters."""
    return "".join(re.escape(c) if c.isascii() else _escape_of(c) for c in text)


def _escape_of(char: str) -> str:
    """Matches the JSON escape of ``char``, which is another one for "Ü" than for "ü"."""
    cases = (char, char.lower(), char.upper())
    # Without duplicates: they double the time of a near miss with every character.
    # Without ASCII: the upper case of "ß" is "SS", which any "ss" would match.
    escapes = dict.fromkeys(
        json.dumps(case)[1:-1] for case in cases if not case.isascii()
    )
    return f"(?:{'|'.join(map(re.escape, escapes))})"


def _excerpts(
    text: str, matches: Iterable[re.Match[str]], context: int
) -> Iterator[str]:
    """Each match with its surroundings, less the text before it already shown."""
    shown_to = 0
    for match in matches:
        start = min(match.start(), max(shown_to, match.start() - context))
        shown_to = match.end() + context
        yield f"\n--- offset {match.start()}\n{text[start:shown_to]}"


def _fitting(parts: Iterable[str], room: int) -> List[str]:
    """The leading ``parts`` that take at most ``room`` characters together."""
    fitting = []
    for part in parts:
        room -= len(part)
        if room < 0:
            break
        fitting.append(part)
    return fitting


__all__ = ["ToolResultLookup", "lookup_note", "result_ref"]
