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

"""Cache directory handling of SentenceTransformerEmbedder (no model download)."""

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import pytest

from dapr_agents.document.embedder.sentence import SentenceTransformerEmbedder


class FakeSentenceTransformer:
    """Records how it was loaded and, like the real one, saves into a directory."""

    def __init__(
        self,
        model_name_or_path: str,
        device: Optional[str] = None,
        cache_folder: Optional[str] = None,
    ) -> None:
        self.model_name_or_path = model_name_or_path
        self.cache_folder = cache_folder

    def save(self, path: str) -> None:
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "modules.json").write_text("[]")


@pytest.fixture(autouse=True)
def fake_sentence_transformers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=FakeSentenceTransformer),
    )


def test_existing_empty_cache_dir_is_used_as_download_cache(tmp_path: Path) -> None:
    embedder = SentenceTransformerEmbedder(model="model-a", cache_dir=str(tmp_path))

    assert embedder.client.model_name_or_path == "model-a"
    assert embedder.client.cache_folder == str(tmp_path)


def test_models_sharing_a_cache_dir_are_not_mixed_up(tmp_path: Path) -> None:
    cache_dir = str(tmp_path / "models")

    SentenceTransformerEmbedder(model="model-a", cache_dir=cache_dir)
    second = SentenceTransformerEmbedder(model="model-b", cache_dir=cache_dir)

    assert second.client.model_name_or_path == "model-b"


@pytest.mark.parametrize("marker", ["modules.json", "config.json"])
def test_model_already_saved_in_cache_dir_is_still_loaded(
    tmp_path: Path, marker: str
) -> None:
    (tmp_path / marker).write_text("{}")

    embedder = SentenceTransformerEmbedder(model="model-a", cache_dir=str(tmp_path))

    assert embedder.client.model_name_or_path == str(tmp_path)
