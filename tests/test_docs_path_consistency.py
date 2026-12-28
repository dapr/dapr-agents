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

"""Guard that docs and root markdown only reference repository paths that exist.

Docs drift when code moves or is removed: the development README still told
contributors to run ``tests/test_random_orchestrator.py`` (gone since the
agent-type unification) and documented the env-template resolver
``quickstarts/resolve_env_templates.py`` (removed when the quickstarts moved
to ``envRef`` components). This test walks every ``docs/**/*.md`` file and
the root markdown files and verifies that every repo-relative path
reference resolves on disk. The vendored ``ext/`` tree is not scanned: its
markdown resolves paths relative to its own root.
"""

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

PATH_PATTERN = re.compile(
    r"(?<![\w./-])((?:examples|quickstarts|docs|tests|scripts|schemas|dapr_agents)/[A-Za-z0-9_./-]+)"
)


def _markdown_files() -> list[Path]:
    files = sorted((REPO_ROOT / "docs").rglob("*.md"))
    files.extend(sorted(REPO_ROOT.glob("*.md")))
    return files


def _missing_references(doc: Path) -> list[str]:
    text = doc.read_text(encoding="utf-8")
    missing: list[str] = []
    for match in PATH_PATTERN.finditer(text):
        referenced = match.group(1).rstrip(".,;:)\"'`")
        if any(char in referenced for char in "<>*{}"):
            continue
        if not (REPO_ROOT / referenced).exists():
            missing.append(referenced)
    return missing


@pytest.mark.parametrize(
    "doc", _markdown_files(), ids=lambda p: str(p.relative_to(REPO_ROOT))
)
def test_docs_reference_existing_paths(doc: Path) -> None:
    missing = _missing_references(doc)
    assert not missing, (
        f"{doc.relative_to(REPO_ROOT)} references missing paths: {sorted(set(missing))}"
    )
