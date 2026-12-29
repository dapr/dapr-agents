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

import sys
from datetime import datetime
from unittest.mock import MagicMock

import pytest
import requests

from dapr_agents.document.fetcher.arxiv import ArxivFetcher


class TestArxivFetcherFormatDate:
    """Unit tests for ArxivFetcher._format_date (no network)."""

    def test_yyyymmdd_string_is_padded_to_twelve_digits(self):
        fetcher = ArxivFetcher()
        assert fetcher._format_date("20240101") == "202401010000"

    def test_yyyymmddhhmm_string_is_returned_unchanged(self):
        fetcher = ArxivFetcher()
        assert fetcher._format_date("202401011200") == "202401011200"

    def test_datetime_object_is_formatted_to_twelve_digits(self):
        fetcher = ArxivFetcher()
        assert fetcher._format_date(datetime(2024, 1, 1, 12, 0)) == "202401011200"

    def test_invalid_string_format_raises(self):
        fetcher = ArxivFetcher()
        with pytest.raises(ValueError, match="Invalid date format"):
            fetcher._format_date("invalid_date")

    def test_invalid_calendar_date_raises(self):
        fetcher = ArxivFetcher()
        with pytest.raises(ValueError, match="Invalid date value"):
            fetcher._format_date("20241332")


def _fake_result():
    result = MagicMock()
    result.entry_id = "http://arxiv.org/abs/1234.5678v1"
    result.title = "A Title: With Punctuation"
    result.authors = []
    result.published = datetime(2024, 1, 1)
    result.updated = datetime(2024, 1, 1)
    result.primary_category = "cs.AI"
    result.categories = ["cs.AI"]
    result.pdf_url = "https://arxiv.org/pdf/1234.5678v1"
    result.summary = " summary "
    result.get_short_id.return_value = "1234.5678v1"
    return result


@pytest.fixture
def fake_arxiv(monkeypatch):
    """Stand in for the arxiv package, exposing only its Client-based API."""
    module = MagicMock()
    module.Search.return_value = MagicMock(spec=[])
    module.Client.return_value.results.return_value = iter([_fake_result()])
    monkeypatch.setitem(sys.modules, "arxiv", module)
    return module


class TestArxivFetcherClientApi:
    """Search and download use the current arxiv API (no network)."""

    def test_search_fetches_results_through_client(self, fake_arxiv):
        documents = ArxivFetcher().search("agents")
        assert [doc.text for doc in documents] == ["summary"]

    def test_search_by_id_fetches_result_through_client(self, fake_arxiv):
        document = ArxivFetcher().search_by_id("1234.5678")
        assert document is not None
        assert document.text == "summary"

    def test_download_saves_pdf_from_pdf_url(self, fake_arxiv, monkeypatch, tmp_path):
        get = MagicMock()
        get.return_value.content = b"%PDF-1.7"
        monkeypatch.setattr("requests.get", get)

        metadata = ArxivFetcher().search_by_id(
            "1234.5678", download=True, dirpath=tmp_path
        )

        saved = tmp_path / "1234.5678v1.A_Title__With_Punctuation.pdf"
        assert metadata["file_path"] == str(saved)
        assert saved.read_bytes() == b"%PDF-1.7"
        get.assert_called_once_with("https://arxiv.org/pdf/1234.5678v1", timeout=60)

    @pytest.mark.parametrize(
        "error, content",
        [
            (requests.HTTPError("404"), b"%PDF-1.7"),
            (None, b"<html>Try again later</html>"),
        ],
    )
    def test_failed_download_reports_no_file(
        self, fake_arxiv, monkeypatch, tmp_path, error, content
    ):
        get = MagicMock()
        get.return_value.raise_for_status.side_effect = error
        get.return_value.content = content
        monkeypatch.setattr("requests.get", get)

        metadata = ArxivFetcher().search_by_id(
            "1234.5678", download=True, dirpath=tmp_path
        )

        assert "file_path" not in metadata
        assert list(tmp_path.iterdir()) == []
