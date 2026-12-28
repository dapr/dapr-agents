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
from pathlib import Path
from types import ModuleType
from typing import Iterator, List, Optional

import pytest

from dapr_agents.document.reader.pdf.pymupdf import PyMuPDFReader


class _FakePage:
    def __init__(self, text: str, error: Optional[Exception] = None) -> None:
        self._text = text
        self._error = error

    def get_text(self) -> str:
        if self._error is not None:
            raise self._error
        return self._text


class _FakeDocument:
    """Minimal stand-in mirroring pymupdf.Document where pages() is a method."""

    def __init__(
        self,
        pages: List[_FakePage],
        len_error: Optional[Exception] = None,
    ) -> None:
        self._pages = pages
        self._len_error = len_error
        self.pages_called = 0
        self.closed = False

    def __len__(self) -> int:
        if self._len_error is not None:
            raise self._len_error
        return len(self._pages)

    def pages(self) -> Iterator[_FakePage]:
        self.pages_called += 1
        return iter(self._pages)

    def close(self) -> None:
        self.closed = True


def _install_fake_pymupdf(
    monkeypatch: pytest.MonkeyPatch,
    doc: _FakeDocument,
) -> List[str]:
    opened: List[str] = []
    fake_module = ModuleType("pymupdf")

    def _open(path: str) -> _FakeDocument:
        opened.append(path)
        return doc

    fake_module.open = _open  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pymupdf", fake_module)
    return opened


class TestPyMuPDFReader:
    def test_load_iterates_pages_method_and_closes_doc(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        doc = _FakeDocument([_FakePage("  Page one  \n"), _FakePage("\nPage two\t")])
        opened = _install_fake_pymupdf(monkeypatch, doc)
        pdf_path = Path("/tmp/sample.pdf")

        documents = PyMuPDFReader().load(pdf_path)

        assert opened == [str(pdf_path)]
        assert doc.pages_called == 1
        assert doc.closed is True
        assert [d.text for d in documents] == ["Page one", "Page two"]
        assert [d.metadata for d in documents] == [
            {
                "file_path": str(pdf_path),
                "page_number": 1,
                "total_pages": 2,
            },
            {
                "file_path": str(pdf_path),
                "page_number": 2,
                "total_pages": 2,
            },
        ]

    def test_load_merges_additional_metadata(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        doc = _FakeDocument([_FakePage("hello"), _FakePage("world")])
        _install_fake_pymupdf(monkeypatch, doc)
        extra = {"source": "unit-test"}

        documents = PyMuPDFReader().load(
            Path("/tmp/meta.pdf"), additional_metadata=extra
        )

        assert doc.closed is True
        assert [d.metadata["source"] for d in documents] == ["unit-test", "unit-test"]
        assert extra == {"source": "unit-test"}

    def test_load_closes_doc_when_page_extraction_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        doc = _FakeDocument(
            [_FakePage("ok"), _FakePage("", error=RuntimeError("boom"))]
        )
        _install_fake_pymupdf(monkeypatch, doc)

        with pytest.raises(RuntimeError, match="boom"):
            PyMuPDFReader().load(Path("/tmp/broken.pdf"))

        assert doc.closed is True

    def test_load_closes_doc_when_len_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        doc = _FakeDocument([], len_error=RuntimeError("bad pdf"))
        _install_fake_pymupdf(monkeypatch, doc)

        with pytest.raises(RuntimeError, match="bad pdf"):
            PyMuPDFReader().load(Path("/tmp/corrupt.pdf"))

        assert doc.closed is True
