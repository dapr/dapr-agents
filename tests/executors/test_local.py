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
import os
import sys
from pathlib import Path

import pytest

from dapr_agents.executors.local import LocalCodeExecutor
from dapr_agents.types.executor import CodeSnippet, ExecutionRequest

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


class TestSnippetProcessCleanup:
    """A stopped snippet must not leave its child processes running."""

    CHILD_LIFETIME = 2
    # The subshell is a child of the ``sh`` process that the executor launches.
    SNIPPET = f"(touch started; sleep {CHILD_LIFETIME}; touch survived); true"
    ENDLESS_OUTPUT = "touch started; yes"
    # A child that leaves the process group and keeps the snippet's output open.
    DETACHED_CHILD = (
        f"{sys.executable} -c 'import os, time; os.setsid(); "
        f'open("started", "w"); time.sleep({2 * PROBE_TIMEOUT})\'; true'
    )

    @pytest.fixture
    def workdir(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        return tmp_path

    @pytest.fixture
    def executor(self, workdir):
        return LocalCodeExecutor(cache_dir=workdir / "envs", sandbox="none")

    def _request(self, timeout: int, code: str = SNIPPET) -> ExecutionRequest:
        snippet = CodeSnippet(language="sh", code=code, timeout=timeout)
        return ExecutionRequest(snippets=[snippet])

    async def _wait_until_started(self, workdir: Path) -> None:
        while not (workdir / "started").exists():
            await asyncio.sleep(0.01)

    async def _assert_child_was_killed(self, workdir: Path) -> None:
        assert (workdir / "started").exists()
        await asyncio.sleep(self.CHILD_LIFETIME + 0.5)
        assert not (workdir / "survived").exists()

    @pytest.mark.asyncio
    async def test_timeout_kills_child_processes(self, executor, workdir):
        [result] = await executor.execute(self._request(timeout=1))

        assert result.status == "error"
        assert result.output == "execution timed out"
        await self._assert_child_was_killed(workdir)

    @pytest.mark.asyncio
    async def test_cancellation_kills_child_processes(self, executor, workdir):
        execution = asyncio.create_task(executor.execute(self._request(timeout=30)))
        await asyncio.wait_for(self._wait_until_started(workdir), PROBE_TIMEOUT)

        execution.cancel()

        with pytest.raises(asyncio.CancelledError):
            await execution
        await self._assert_child_was_killed(workdir)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "code",
        [ENDLESS_OUTPUT, DETACHED_CHILD],
        ids=["endless-output", "detached-child"],
    )
    async def test_cancellation_does_not_wait_for_open_output(
        self, executor, workdir, code
    ):
        request = self._request(timeout=30, code=code)
        execution = asyncio.create_task(executor.execute(request))
        await asyncio.wait_for(self._wait_until_started(workdir), PROBE_TIMEOUT)

        execution.cancel()

        await asyncio.wait([execution], timeout=PROBE_TIMEOUT)
        assert execution.cancelled()

    @pytest.mark.asyncio
    async def test_failed_kill_does_not_replace_cancellation(
        self, executor, workdir, monkeypatch
    ):
        killpg = os.killpg

        def kill_and_report_failure(group: int, signum: int) -> None:
            killpg(group, signum)
            raise PermissionError

        monkeypatch.setattr(os, "killpg", kill_and_report_failure)
        execution = asyncio.create_task(executor.execute(self._request(timeout=30)))
        await asyncio.wait_for(self._wait_until_started(workdir), PROBE_TIMEOUT)

        execution.cancel()

        with pytest.raises(asyncio.CancelledError):
            await execution

    @pytest.mark.asyncio
    async def test_timeout_without_process_groups(self, executor, workdir, monkeypatch):
        """Windows has no ``os.killpg``, so only the launched process is killed."""
        monkeypatch.delattr(os, "killpg")
        code = f"touch started; sleep {self.CHILD_LIFETIME}; touch survived"

        [result] = await executor.execute(self._request(timeout=1, code=code))

        assert result.output == "execution timed out"
        await self._assert_child_was_killed(workdir)
