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

"""Unit tests for Prompty and PromptyHelper prompt utilities."""

import json
import re
from pathlib import Path

import pytest

from dapr_agents.prompt.prompty import Prompty
from dapr_agents.prompt.utils.prompty import PromptyHelper


class TestPromptyHelperNormalize:
    """Tests for PromptyHelper.normalize() with ${VAR} env references."""

    def test_legacy_default_used_when_var_unset(self, monkeypatch):
        """${VAR:default} returns the default when the env var is unset."""
        monkeypatch.delenv("DA_NORMALIZE_MISSING", raising=False)
        assert PromptyHelper.normalize("${DA_NORMALIZE_MISSING:fallback}") == "fallback"

    def test_unset_var_without_default_returns_none(self, monkeypatch):
        """${VAR} with no default returns None when env_error is False."""
        monkeypatch.delenv("DA_NORMALIZE_MISSING", raising=False)
        assert (
            PromptyHelper.normalize("${DA_NORMALIZE_MISSING}", env_error=False) is None
        )

    def test_set_var_round_trips(self, monkeypatch):
        """${VAR} returns the env value when the variable is set."""
        monkeypatch.setenv("DA_NORMALIZE_SET", "xyz")
        assert PromptyHelper.normalize("${DA_NORMALIZE_SET}") == "xyz"

    def test_env_prefixed_default_still_works(self, monkeypatch):
        """${env:NAME:default} still falls back to the default when unset."""
        monkeypatch.delenv("DA_NORMALIZE_MISSING", raising=False)
        assert PromptyHelper.normalize("${env:DA_NORMALIZE_MISSING:def}") == "def"

    def test_plain_string_unchanged(self):
        """A plain string is returned unchanged."""
        assert PromptyHelper.normalize("hello") == "hello"


class TestPromptyExtractInputVariables:
    """Tests for Prompty.extract_input_variables() return contract."""

    PROMPTY_CONTENT = """---
name: Extract Vars Test
model:
  api: chat
  configuration:
    type: openai
    name: gpt-4o
  parameters:
    max_tokens: 128
    temperature: 0.2
inputs:
  question:
    type: string
sample:
  "topic": "history"
---
system:
You are a helpful assistant.

user:
{{question}} about {{subject}}
"""

    def test_returns_flat_list_of_strings(self):
        """extract_input_variables returns a single flat list of variable names.

        Regression test: the method used to be annotated
        ``-> Tuple[List[str], List[str]]`` while it only ever returns one list,
        so callers (e.g. to_prompt_template) treat the result as ``List[str]``.
        """
        prompty = Prompty.load(self.PROMPTY_CONTENT)

        result = prompty.extract_input_variables("jinja2")

        assert isinstance(result, list)
        assert all(isinstance(name, str) for name in result)
        # Content placeholders (question, subject), declared inputs (question),
        # and sample keys (topic), deduplicated into one flat list.
        assert sorted(result) == ["question", "subject", "topic"]

    def test_result_feeds_prompt_template_input_variables(self):
        """The returned list is used directly as the template input variables."""
        prompty = Prompty.load(self.PROMPTY_CONTENT)

        template = prompty.to_prompt_template("jinja2")

        assert sorted(template.input_variables) == ["question", "subject", "topic"]


class TestPromptyFileReferences:
    """Tests that ${file:...} references resolve relative to the .prompty file."""

    PROMPTY_CONTENT = """---
name: File Reference Test
model:
  api: chat
  configuration:
    type: openai
    name: gpt-4o-mini
  parameters:
    max_tokens: 50
sample: ${file:sample.json}
---
system:
You are a helpful assistant.

user:
{{question}}
"""

    @pytest.fixture
    def prompt_dir(self, tmp_path: Path) -> Path:
        prompts = tmp_path / "prompts"
        prompts.mkdir()
        (prompts / "sample.json").write_text(json.dumps({"question": "hi"}))
        (prompts / "chat.prompty").write_text(self.PROMPTY_CONTENT)
        return prompts

    def test_load_resolves_file_relative_to_prompty_from_other_cwd(
        self, prompt_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Loading works when the CWD is not the .prompty file's directory.

        Regression test: process_file used to resolve the reference against the
        current working directory, discarding the parent path.
        """
        other = tmp_path / "other"
        other.mkdir()
        monkeypatch.chdir(other)

        prompty = Prompty.load(str(prompt_dir / "chat.prompty"))

        assert prompty.sample == {"question": "hi"}

    def test_load_resolves_file_from_prompty_directory_cwd(
        self, prompt_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Loading still works when the CWD is the .prompty file's directory."""
        monkeypatch.chdir(prompt_dir)

        prompty = Prompty.load(str(prompt_dir / "chat.prompty"))

        assert prompty.sample == {"question": "hi"}

    def test_process_file_uses_parent_not_cwd(
        self, prompt_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """process_file looks up relative paths under the given parent."""
        monkeypatch.chdir(tmp_path)

        assert PromptyHelper.process_file("sample.json", prompt_dir) == {
            "question": "hi"
        }

    def test_process_file_resolves_nested_relative_path(
        self, prompt_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Relative paths with subdirectories resolve under the parent."""
        data_dir = prompt_dir / "data"
        data_dir.mkdir()
        (data_dir / "nested.json").write_text(json.dumps({"k": "v"}))
        monkeypatch.chdir(tmp_path)

        assert PromptyHelper.process_file("data/nested.json", prompt_dir) == {"k": "v"}

    def test_process_file_accepts_absolute_path(
        self, prompt_dir: Path, tmp_path: Path
    ) -> None:
        """Absolute paths are used as-is, regardless of the parent."""
        absolute = prompt_dir / "sample.json"

        assert PromptyHelper.process_file(str(absolute), tmp_path / "unrelated") == {
            "question": "hi"
        }

    def test_process_file_missing_reports_path_under_parent(
        self, prompt_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A missing file is reported at its location under the parent."""
        monkeypatch.chdir(tmp_path)

        expected = re.escape(str((prompt_dir / "missing.json").resolve()))
        with pytest.raises(FileNotFoundError, match=expected):
            PromptyHelper.process_file("missing.json", prompt_dir)
