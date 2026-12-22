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

PROBE_TIMEOUT = 5


class TestRunSubprocess:
    @pytest.mark.asyncio
    async def test_failed_command_returns_its_traceback(self, tmp_path):
        executor = LocalCodeExecutor(cache_dir=tmp_path)
        cmd = [sys.executable, "-c", "raise ValueError('boom')"]
        result = await executor._run_subprocess(cmd, 10)
        assert result.status == "error"
        assert "ValueError: boom" in result.output

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "script, status, expected",
        [
            pytest.param(
                "echo out; echo err >&2; exit 3", "error", "out\nerr\n", id="both"
            ),
            pytest.param(
                "printf out; echo err >&2; exit 3",
                "error",
                "out\nerr\n",
                id="stdout-without-newline",
            ),
            pytest.param("echo out; exit 3", "error", "out\n", id="stdout-only"),
            pytest.param("echo err >&2; exit 3", "error", "err\n", id="stderr-only"),
            pytest.param("exit 3", "error", "", id="silent"),
            pytest.param(
                r"printf '\377' >&2; exit 1", "error", "\ufffd", id="stderr-not-utf8"
            ),
            pytest.param(
                r"printf '\377'; echo err >&2; exit 1",
                "error",
                "\ufffd\nerr\n",
                id="stdout-not-utf8",
            ),
            pytest.param(
                "echo out; echo warning >&2", "success", "out\n", id="success"
            ),
        ],
    )
    async def test_stderr_is_added_only_on_failure(
        self, tmp_path, script, status, expected
    ):
        executor = LocalCodeExecutor(cache_dir=tmp_path)
        result = await executor._run_subprocess(["sh", "-c", script], 10)
        assert result.status == status
        assert result.output == expected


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
