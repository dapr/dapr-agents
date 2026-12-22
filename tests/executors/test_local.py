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

"""Unit tests for ``LocalCodeExecutor``."""

import asyncio
import sys
from pathlib import Path

import pytest

from dapr_agents.executors.local import LocalCodeExecutor
from dapr_agents.types.executor import CodeSnippet, ExecutionRequest, ExecutionResult

PROBE_TIMEOUT = 5


class TestGetMissingPackages:
    @pytest.mark.asyncio
    async def test_installed_package_is_not_reported_missing(self):
        executor = LocalCodeExecutor()
        env_path = Path(sys.executable).parent.parent
        missing = await asyncio.wait_for(
            executor._get_missing_packages(["sys"], env_path), PROBE_TIMEOUT
        )
        assert missing == []

    @pytest.mark.asyncio
    async def test_uninstalled_package_is_reported_missing(self):
        executor = LocalCodeExecutor()
        env_path = Path(sys.executable).parent.parent
        missing = await asyncio.wait_for(
            executor._get_missing_packages(
                ["definitely_not_a_real_package_xyz"], env_path
            ),
            PROBE_TIMEOUT,
        )
        assert missing == ["definitely_not_a_real_package_xyz"]


class TestSnippetTimeout:
    """Which timeout ``execute`` hands to the subprocess (issue #1035)."""

    @staticmethod
    async def _timeouts_used(request: ExecutionRequest, cache_dir: Path) -> list:
        executor = LocalCodeExecutor(sandbox="none", cache_dir=cache_dir)
        used = []

        async def no_bootstrap():
            return None

        async def fake_run(cmd, timeout):
            used.append(timeout)
            return ExecutionResult(status="success", output="", exit_code=0)

        # Skip the project dependency install and the real subprocess: only the
        # timeout handed to the subprocess matters here.
        executor._bootstrap_project = no_bootstrap
        executor._run_subprocess = fake_run
        await executor.execute(request)
        return used

    @pytest.mark.asyncio
    async def test_snippet_without_timeout_uses_request_timeout(self, tmp_path):
        request = ExecutionRequest(
            snippets=[CodeSnippet(language="sh", code="true")],
            timeout=30,
        )
        assert await self._timeouts_used(request, tmp_path) == [30]

    @pytest.mark.asyncio
    async def test_snippet_timeout_overrides_request_timeout(self, tmp_path):
        request = ExecutionRequest(
            snippets=[
                CodeSnippet(language="sh", code="echo a", timeout=2),
                CodeSnippet(language="sh", code="echo b"),
            ],
            timeout=30,
        )
        assert await self._timeouts_used(request, tmp_path) == [2, 30]

    @pytest.mark.asyncio
    async def test_zero_snippet_timeout_is_kept(self, tmp_path):
        request = ExecutionRequest(
            snippets=[CodeSnippet(language="sh", code="true", timeout=0)],
            timeout=30,
        )
        assert await self._timeouts_used(request, tmp_path) == [0]

    @pytest.mark.asyncio
    async def test_defaults_keep_five_second_limit(self, tmp_path):
        request = ExecutionRequest(snippets=[CodeSnippet(language="sh", code="true")])
        assert await self._timeouts_used(request, tmp_path) == [5]
