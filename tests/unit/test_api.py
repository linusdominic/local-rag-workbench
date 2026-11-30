"""The API without a database or models: the PDF route, validation, and the static page."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ragbench.api import Services, create_app
from ragbench.config import Settings
from ragbench.standins import EchoAnswerModel, HashEmbedder, OverlapReranker
from ragbench.tuned import Tuned

PDF_BYTES = b"%PDF-1.4\n% a stand-in file for the test\n"


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    (tmp_path / "manifests").mkdir()
    (tmp_path / "corpus").mkdir()
    manifest = {
        "files": [
            {
                "id": "guide",
                "title": "Example Guide",
                "name": "guide.pdf",
                "url": "https://example.invalid/guide.pdf",
                "sha256": "0" * 64,
                "bytes": len(PDF_BYTES),
                "pages": 1,
                "downloaded": "2026-12-01",
            },
            {
                "id": "absent",
                "title": "Not downloaded",
                "name": "absent.pdf",
                "url": "https://example.invalid/absent.pdf",
                "sha256": "0" * 64,
                "bytes": 1,
                "pages": 1,
                "downloaded": "2026-12-01",
            },
        ]
    }
    (tmp_path / "manifests" / "corpus.json").write_text(json.dumps(manifest))
    (tmp_path / "corpus" / "guide.pdf").write_bytes(PDF_BYTES)
    (tmp_path / "corpus" / "not-in-manifest.pdf").write_bytes(b"%PDF-1.4 other")
    (tmp_path / "secret.txt").write_text("do not serve")
    settings = Settings(
        root=tmp_path,
        pg_port=1,
        embed_port=1,
        rerank_port=1,
        chat_port=1,
        api_port=1,
        database_url="postgresql://unused",
    )
    services = Services(
        settings=settings,
        tuned=Tuned(True, 384, 30, 5, 60, {}),
        embedder=HashEmbedder(),
        reranker=OverlapReranker(),
        answer_model=EchoAnswerModel(),
        database_url=None,
    )
    return TestClient(create_app(services))


def test_pdf_of_a_known_document_is_served_inline(client: TestClient) -> None:
    response = client.get("/pdf/guide")
    assert response.status_code == 200
    assert response.content == PDF_BYTES
    assert response.headers["content-type"] == "application/pdf"
    assert response.headers["content-disposition"].startswith("inline")


@pytest.mark.parametrize(
    "path",
    [
        "/pdf/unknown",
        "/pdf/guide.pdf",  # the file name is not an id
        "/pdf/not-in-manifest",  # a PDF in corpus/ that the manifest does not list
        "/pdf/not-in-manifest.pdf",
        "/pdf/..%2Fsecret.txt",
        "/pdf/%2e%2e%2fsecret.txt",
        "/pdf/..%2F..%2F..%2F..%2Fetc%2Fpasswd",
        "/pdf/%2Fetc%2Fpasswd",
        "/pdf/guide%00.pdf",
        "/pdf/../secret.txt",
        "/pdf//etc/passwd",
        "/pdf/guide/../../secret.txt",
    ],
)
def test_pdf_refuses_everything_that_is_not_a_known_id(client: TestClient, path: str) -> None:
    response = client.get(path)
    assert response.status_code == 404
    assert b"do not serve" not in response.content
    assert b"root:" not in response.content
    assert not response.content.startswith(b"%PDF")


def test_a_dot_dot_segment_resolves_inside_the_app_and_serves_no_file(client: TestClient) -> None:
    # The HTTP client collapses "/pdf/.." to "/" before sending, which is the web page, not a file.
    response = client.get("/pdf/..")
    assert response.headers["content-type"].startswith("text/html")
    assert b"do not serve" not in response.content


def test_pdf_of_a_known_document_that_is_not_on_disk_is_404(client: TestClient) -> None:
    response = client.get("/pdf/absent")
    assert response.status_code == 404
    assert "make corpus" in response.json()["detail"]


def test_index_is_the_static_page(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    page = response.text
    for needle in (
        'id="question"',
        'id="document"',
        'class="chunking"',
        'class="search"',
        'class="rerank"',
        "/ask",
        "#page=",
    ):
        assert needle in page
    assert "prefers-color-scheme: dark" in page and "max-width: 860px" in page
    assert "<script src=" not in page and "<link" not in page  # no build step, nothing fetched from elsewhere
    assert "innerHTML" not in page  # model output is only ever inserted as text


def test_ask_validates_before_touching_anything(client: TestClient) -> None:
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "   "}).status_code == 422
    assert client.post("/ask", json={"question": "x", "search": "fuzzy"}).status_code == 422
    assert client.post("/ask", json={"question": "x", "chunking": "sentences"}).status_code == 422
    assert client.post("/ask", json={"question": "x", "candidates": 0}).status_code == 422
    assert client.post("/ask", json={"question": "x", "candidates": 3, "final_k": 5}).status_code == 422
    assert client.post("/ask", json={"question": "x" * 2001}).status_code == 422
    assert client.post("/ask", json={"question": "x", "document": "../secret"}).status_code == 404


def test_without_a_database_the_api_says_so(client: TestClient) -> None:
    assert client.post("/ask", json={"question": "What is a widget?"}).status_code == 503
    assert client.get("/documents").status_code == 503
    health = client.get("/healthz")
    assert health.status_code == 503
    body = health.json()
    assert body["status"] == "degraded"
    assert set(body["checks"]) == {"database", "embed", "rerank", "chat"}
