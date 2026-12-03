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

"""Tests for the per-tool-call HTTP headers in dapr_agents.tool.headers."""

import asyncio

from dapr_agents.tool.headers import (
    get_tool_call_headers,
    merge_headers,
    with_tool_call_headers,
)


def test_no_headers_outside_a_tool_call():
    assert get_tool_call_headers() == {}


def test_headers_are_set_inside_the_block_and_restored_after():
    with with_tool_call_headers({"x-run": "a"}):
        assert get_tool_call_headers() == {"x-run": "a"}
        with with_tool_call_headers({"x-run": "b"}):
            assert get_tool_call_headers() == {"x-run": "b"}
        assert get_tool_call_headers() == {"x-run": "a"}
    assert get_tool_call_headers() == {}


def test_headers_are_copied_in_and_out():
    source = {"x-run": "a"}
    with with_tool_call_headers(source):
        source["x-run"] = "changed"
        got = get_tool_call_headers()
        got["x-run"] = "changed too"
        assert get_tool_call_headers() == {"x-run": "a"}


def test_headers_reach_tasks_started_inside_the_block_only():
    """A task started inside the block copies the context; an earlier one does not."""

    async def main():
        started = asyncio.Event()
        release = asyncio.Event()
        seen = {}

        async def early():
            started.set()
            await release.wait()
            seen["early"] = get_tool_call_headers()

        async def late():
            seen["late"] = get_tool_call_headers()

        early_task = asyncio.create_task(early())
        await started.wait()
        with with_tool_call_headers({"x-run": "a"}):
            await asyncio.create_task(late())
            release.set()
            await early_task
        return seen

    assert asyncio.run(main()) == {"early": {}, "late": {"x-run": "a"}}


def test_merge_headers_overrides_case_insensitively():
    base = {"Authorization": "Bearer t", "X-Run": "old"}

    merged = merge_headers(base, {"x-run": "new"})

    assert merged == {"Authorization": "Bearer t", "x-run": "new"}
    assert base == {"Authorization": "Bearer t", "X-Run": "old"}


def test_merge_headers_without_base():
    assert merge_headers(None, {"x-run": "a"}) == {"x-run": "a"}
    assert merge_headers({"a": "1"}, {}) == {"a": "1"}
