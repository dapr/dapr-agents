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

"""HTTP headers scoped to one tool call.

An agent sets them around a single tool call (see
``DurableAgent(tool_call_headers=...)``), and the HTTP-based tools add them to
the requests that call makes: ``MCPClient`` over SSE or streamable HTTP, and
``DaprHTTPClient``. A custom tool that sends its own requests reads them with
:func:`get_tool_call_headers`.

They live in a context variable, so they are visible to code running in the
tool call's own task or thread and to tasks and threads started from it after
they were set (asyncio tasks and ``asyncio.to_thread`` copy the context). They
are not visible to tasks that already existed, such as the background tasks
of an HTTP connection opened before the call, which is why a client must read
them in the tool call itself, when it opens its connection or builds its
request. They may hold credentials: never log their values.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Dict, Iterator, Mapping, Optional

_tool_call_headers: ContextVar[Optional[Dict[str, str]]] = ContextVar(
    "dapr_agents_tool_call_headers", default=None
)


def get_tool_call_headers() -> Dict[str, str]:
    """Return the headers the current tool call adds to its HTTP requests.

    Returns:
        A copy of the headers, empty outside a tool call that has any.
    """
    return dict(_tool_call_headers.get() or {})


@contextmanager
def with_tool_call_headers(headers: Mapping[str, str]) -> Iterator[None]:
    """Make ``headers`` the current tool call's headers inside the ``with`` block.

    Args:
        headers: Header names and values. Copied, so later changes to the
            mapping do not reach the tool call.
    """
    token = _tool_call_headers.set(dict(headers))
    try:
        yield
    finally:
        _tool_call_headers.reset(token)


def merge_headers(
    base: Optional[Mapping[str, str]], extra: Mapping[str, str]
) -> Dict[str, str]:
    """Return ``base`` with ``extra`` added, ``extra`` winning on a clash.

    Header names are compared case-insensitively, so a header set in both is
    sent once, with the value from ``extra``.

    Args:
        base: Headers configured on a client, if any.
        extra: Headers to add or override.

    Returns:
        A new dict; neither argument is modified.
    """
    overridden = {name.lower() for name in extra}
    merged = {
        name: value
        for name, value in (base or {}).items()
        if name.lower() not in overridden
    }
    merged.update(extra)
    return merged
