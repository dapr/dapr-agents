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

"""Guard that example READMEs only reference paths and Dapr run files that exist.

Example directories get renumbered (e.g. the agents-as-tools example moved from
``09-agents-as-tools`` to ``08-agents-as-tools``), which silently breaks the
``cd examples/...`` instructions and ``dapr run -f <file>`` references inside the
READMEs. This test walks every ``examples/*/README.md`` and verifies that every
referenced example directory and Dapr run file resolves on disk.
"""

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = REPO_ROOT / "examples"

CD_PATTERN = re.compile(r"cd\s+`?(examples/[^\s`]+)")
DAPR_RUN_PATTERN = re.compile(r"dapr run\s+(?:[^#\n`]*?)-f\s+`?([^\s`]+)")


def _example_readmes() -> list[Path]:
    return sorted(EXAMPLES_DIR.glob("*/README.md"))


@pytest.mark.parametrize("readme", _example_readmes(), ids=lambda p: p.parent.name)
def test_readme_cd_paths_exist(readme: Path) -> None:
    text = readme.read_text(encoding="utf-8")
    for match in CD_PATTERN.finditer(text):
        referenced = REPO_ROOT / match.group(1)
        assert referenced.is_dir(), (
            f"{readme.parent.name}/README.md references missing directory: {match.group(1)}"
        )


@pytest.mark.parametrize("readme", _example_readmes(), ids=lambda p: p.parent.name)
def test_readme_dapr_run_files_exist(readme: Path) -> None:
    text = readme.read_text(encoding="utf-8")
    readme_dir = readme.parent
    for match in DAPR_RUN_PATTERN.finditer(text):
        target = match.group(1)
        if target == ".":
            # `dapr run -f .` loads the dapr.yaml in the current (example) directory.
            assert (readme_dir / "dapr.yaml").is_file(), (
                f"{readme.parent.name}/README.md uses 'dapr run -f .' but no dapr.yaml exists there"
            )
        else:
            assert (readme_dir / target).is_file(), (
                f"{readme.parent.name}/README.md references missing Dapr run file: {target}"
            )
