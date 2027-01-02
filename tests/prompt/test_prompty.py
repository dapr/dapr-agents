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


class TestPromptyInlineLineEndings:
    """Regression tests for inline Prompty content with CRLF or CR line endings.

    ``Prompty.load(path)`` reads the file in text mode, which turns CRLF and
    CR into LF before the frontmatter regex runs. Inline strings were matched
    as-is, so the same template passed as a string raised ``ValueError``.
    """

    LF_CONTENT = (
        "---\n"
        "name: Inline Line Endings\n"
        "model:\n"
        "  api: chat\n"
        "  configuration:\n"
        "    type: openai\n"
        "    name: gpt-4o\n"
        "  parameters:\n"
        "    max_tokens: 64\n"
        "---\n"
        "system:\n"
        "You are a helpful assistant.\n"
        "\n"
        "user:\n"
        "{{question}}\n"
    )

    @staticmethod
    def _load_variants(tmp_path):
        lf = TestPromptyInlineLineEndings.LF_CONTENT
        variants = {
            "lf_inline": lf,
            "crlf_inline": lf.replace("\n", "\r\n"),
            "cr_inline": lf.replace("\n", "\r"),
        }
        crlf_file = tmp_path / "inline-line-endings.prompty"
        crlf_file.write_bytes(variants["crlf_inline"].encode("utf-8"))
        variants["crlf_file"] = crlf_file
        return variants

    def test_inline_crlf_and_cr_match_lf_and_file(self, tmp_path):
        """Inline CRLF/CR content loads like LF inline content and a CRLF file."""
        loaded = {
            name: Prompty.load(source)
            for name, source in self._load_variants(tmp_path).items()
        }

        baseline = loaded["lf_inline"]
        for name in ("crlf_inline", "cr_inline", "crlf_file"):
            prompt = loaded[name]
            assert prompt.name == baseline.name == "Inline Line Endings"
            assert prompt.inputs == baseline.inputs
            assert prompt.content == baseline.content
            assert (
                prompt.content
                == "system:\nYou are a helpful assistant.\n\nuser:\n{{question}}\n"
            )

    def test_inline_crlf_keeps_frontmatter_values(self):
        """The parser returns the same metadata for inline CRLF and inline LF."""
        lf_meta, lf_body = PromptyHelper.parse_prompty_content(self.LF_CONTENT)
        crlf_source = self.LF_CONTENT.replace("\n", "\r\n")
        meta, body = PromptyHelper.parse_prompty_content(crlf_source)

        assert meta == lf_meta
        assert meta["name"] == "Inline Line Endings"
        assert meta["model"]["parameters"]["max_tokens"] == 64
        assert body == lf_body

    def test_invalid_inline_content_still_raises(self):
        """Content without frontmatter still raises the existing ValueError."""
        with pytest.raises(ValueError, match="could not extract frontmatter"):
            Prompty.load("no frontmatter here")
