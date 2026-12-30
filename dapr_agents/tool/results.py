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
Keeps the tool replies of one turn small enough for one workflow step.

It runs in the workflow body, which Dapr replays, so everything here depends only
on its arguments.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Sequence

Message = Dict[str, Any]

#: Most JSON bytes the replies of one turn may take. They travel in one
#: ``call_llm`` input, and Dapr's Scheduler refuses inputs over 2,097,152 bytes
#: without failing the run. The difference is room for the rest of the input.
MAX_TURN_BYTES = 2_000_000

#: Most JSON bytes a turn over ``MAX_TURN_BYTES`` keeps. Well below it, because the
#: workflow history holds the shortened replies next to the full results.
SHORTENED_TURN_BYTES = 500_000


def shorten_replies(
    replies: Sequence[Message],
    max_chars: int = MAX_TURN_BYTES,
    note: Callable[[str], str] = lambda text: "",
) -> List[Message]:
    """
    The replies of one turn, small enough for the next ``call_llm`` input.

    Args:
        replies: The turn's tool messages.
        max_chars: Most characters per result. The default is no limit of its
            own: a longer result never fits in a turn.
        note: What the marker in a shortened result adds, given the full result.

    Returns:
        The replies in the same order, none longer than ``max_chars``. When they
        still take more than ``MAX_TURN_BYTES``, the longest are shortened further.
    """
    shortened = [_shorten(reply, max_chars, note) for reply in replies]
    if _json_bytes(shortened) <= MAX_TURN_BYTES:
        return shortened
    while max_chars and _json_bytes(shortened) > SHORTENED_TURN_BYTES:
        max_chars //= 2
        shortened = [_shorten(reply, max_chars, note) for reply in replies]
    return shortened


def _shorten(reply: Message, max_chars: int, note: Callable[[str], str]) -> Message:
    content = reply.get("content")
    if not isinstance(content, str) or len(content) <= max_chars:
        return reply
    return {**reply, "content": _start_and_end(content, max_chars, note(content))}


def _start_and_end(text: str, max_chars: int, note: str) -> str:
    """The start and the end of ``text`` around a marker saying what is missing."""
    size = len(text)
    kept = max(0, max_chars - len(_marker(size, size, size, note)))
    start = kept * 3 // 4
    end = size - (kept - start)
    return text[:start] + _marker(start, end, size, note) + text[end:]


def _marker(start: int, end: int, size: int, note: str) -> str:
    return (
        f"\n[... characters {start} to {end} of {size} are left out here. If the "
        "tool can filter or return a part, call it again and ask for less. Don't "
        f"guess what is missing.{note} ...]\n"
    )


def _json_bytes(replies: List[Message]) -> int:
    """Size in the activity input: the workflow SDK writes ASCII-only JSON."""
    return len(json.dumps(replies))


__all__ = ["MAX_TURN_BYTES", "shorten_replies"]
