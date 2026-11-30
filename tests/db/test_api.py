"""POST /ask and GET /documents against the test database, with stand-in models."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from ragbench.api import Services, create_app
from ragbench.chunking import PAGE_WINDOW, SECTION
from ragbench.config import load_settings
from ragbench.ingest import ingest_document
from ragbench.parse import ParsedDocument
from ragbench.standins import EchoAnswerModel, HashEmbedder, OverlapReranker
from ragbench.tuned import Tuned

from .conftest import Connection

pytestmark = pytest.mark.db


@pytest.fixture
def client(connection: Connection, sample: ParsedDocument, database_url: str) -> TestClient:
    embedder = HashEmbedder()
    for strategy in (PAGE_WINDOW, SECTION):
        ingest_document(connection, sample, "example.pdf", "sha", strategy, embedder, embedder, section_target=12)
    services = Services(
        settings=load_settings(),
        tuned=Tuned(True, 12, 8, 3, 60, {}),
        embedder=embedder,
        reranker=OverlapReranker(),
        answer_model=EchoAnswerModel(),
        database_url=database_url,
    )
    return TestClient(create_app(services))


def test_documents_lists_what_was_ingested(client: TestClient) -> None:
    body = client.get("/documents").json()
    (document,) = body["documents"]
    assert document["id"] == "example" and document["title"] == "Example Guide" and document["pages"] == 4
    assert document["chunks"]["section"] > 0 and document["chunks"]["page_window"] > 0
    assert document["pdf"] == "/pdf/example"
    assert body["defaults"] == {"candidates": 8, "final_k": 3, "rrf_k": 60}


def test_ask_returns_the_answer_and_all_its_evidence(client: TestClient) -> None:
    response = client.post("/ask", json={"question": "How many widgets per account does the quota allow?"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"].endswith("[1]") and body["checks"]["flagged"] is False
    assert body["config"] == {
        "chunking": "section", "search": "hybrid", "rerank": True, "candidates": 8, "final_k": 3, "rrf_k": 60,
        "document": None, "abstain": True,
    }  # fmt: skip
    assert [e["cited_as"] for e in body["excerpts"][:3]] == [1, 2, 3]
    assert set(body["timings_ms"]) == {"embed", "search", "rerank", "generate", "total"}
    assert "FULL OUTER JOIN" in body["sql"]["statement"] and body["sql"]["parameters"]["rrf_k"] == 60
    assert body["prompt"]["user"].startswith("Excerpts:")


def test_ask_honours_the_switches(client: TestClient) -> None:
    body = client.post(
        "/ask",
        json={
            "question": "widget quota",
            "chunking": "page_window",
            "search": "keyword",
            "rerank": False,
            "final_k": 2,
        },
    ).json()
    assert body["config"]["chunking"] == "page_window" and body["config"]["final_k"] == 2
    assert "embed" not in body["timings_ms"] and "rerank" not in body["timings_ms"]
    assert all(e["section_path"] == "" and e["dense_rank"] is None for e in body["excerpts"])
    assert body["sql"]["statement"].startswith("WITH terms AS")
