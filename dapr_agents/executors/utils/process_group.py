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

"""Run a command in a process group of its own."""

import asyncio
import contextlib
import os
import signal
from subprocess import CompletedProcess
from typing import Sequence

# Seconds to wait for the rest of a killed command's output.
_DRAIN_TIMEOUT = 1


async def run_in_process_group(
    cmd: Sequence[str], timeout: float
) -> CompletedProcess[bytes]:
    """
    Run *cmd* in its own process group and capture its output.

    On a timeout or a cancellation the whole group is killed. A process that moved
    to another group is not, and on Windows only *cmd* itself is.

    Args:
        cmd: Command list to execute.
        timeout: Maximum runtime in seconds.

    Returns:
        The exit code and the captured stdout and stderr.

    Raises:
        asyncio.TimeoutError: If *cmd* runs longer than *timeout*.
    """
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout)
    except (asyncio.TimeoutError, asyncio.CancelledError):
        await _kill_process_group(proc)
        raise
    return CompletedProcess(cmd, await proc.wait(), stdout, stderr)


async def _kill_process_group(leader: asyncio.subprocess.Process) -> None:
    """Kill the group that *leader* started and let *leader* finish."""
    # A failed kill must not replace the timeout or the cancellation.
    with contextlib.suppress(ProcessLookupError, PermissionError):
        if hasattr(os, "killpg"):
            # start_new_session makes the leader's PID the ID of its group.
            os.killpg(leader.pid, signal.SIGKILL)
        else:  # Windows
            leader.kill()
    # Most Python versions finish a process only once its output is read to the end.
    # A process that left the group can keep the output open, hence the limit.
    with contextlib.suppress(asyncio.TimeoutError):
        async with asyncio.timeout(_DRAIN_TIMEOUT):
            await leader.communicate()
