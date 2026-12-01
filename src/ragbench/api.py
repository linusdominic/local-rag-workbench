"""The HTTP API and the one static page.

    GET  /healthz           database and model servers reachable?
    GET  /documents         the ingested documents and their chunk counts
    POST /ask               answer one question and return all the evidence
    GET  /playbooks         the taught playbooks that /ask can answer with
    GET  /pdf/{document}    the local PDF of a known document id, so a citation can link to #page=N
    GET  /                  the web page

`make serve` binds this to 127.0.0.1 only.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx
import psycopg
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from ragbench.config import Settings, load_settings
from ragbench.db import connect
from ragbench.models import (
    AnswerModel,
    Embedder,
    LlamaAnswerModel,
    LlamaEmbedder,
    LlamaReranker,
    ModelServerError,
    Reranker,
)
from ragbench.parse import corpus_documents
from ragbench.pipeline import Deps, ask, default_config, load_titles, result_payload
from ragbench.teach import playbook as playbooks
from ragbench.teach.playbook import PLAYBOOK_DIR, PlaybookError
from ragbench.teach.student import Prepared, ask_taught, prepare, taught_payload
from ragbench.tuned import Tuned, load_tuned

WEB_DIR = Path(__file__).parent / "web"


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    document: str | None = Field(default=None, description="restrict retrieval to one document id")
    chunking: Literal["section", "page_window"] = "section"
    search: Literal["dense", "keyword", "hybrid"] = "hybrid"
    rerank: bool = True
    abstain: bool = True
    candidates: int | None = Field(default=None, ge=1, le=100)
    final_k: int | None = Field(default=None, ge=1, le=10)
    rrf_k: int | None = Field(default=None, ge=1, le=1000)
    playbook: str = Field(
        default="none",
        pattern=r"^(none|v\d{3})$",
        description="'none' for the base pipeline, or a version from GET /playbooks. A playbook brings its own "
        "retrieval settings, so chunking, search, rerank, abstain, candidates, final_k and rrf_k are ignored with one.",
    )


@dataclass
class Services:
    """What a request needs. The tests build this with stand-ins and no database."""

    settings: Settings
    tuned: Tuned
    embedder: Embedder
    reranker: Reranker
    answer_model: AnswerModel
    database_url: str | None
    playbook_dir: Path = PLAYBOOK_DIR
    _prepared: dict[str, Prepared] = field(default_factory=dict)

    def prepared(self, version: str) -> Prepared:
        """A playbook with the embeddings of its worked examples, loaded once per version."""
        if version not in self._prepared:
            self._prepared[version] = prepare(playbooks.load(version, self.playbook_dir), self.embedder)
        return self._prepared[version]

    @contextmanager
    def connection(self) -> Iterator[psycopg.Connection[tuple[object, ...]]]:
        if self.database_url is None:
            raise HTTPException(status_code=503, detail="no database configured")
        try:
            connection = connect(self.database_url)
        except psycopg.OperationalError as error:
            raise HTTPException(status_code=503, detail="the database is not reachable; run `make up`") from error
        try:
            yield connection
        finally:
            connection.close()


def default_services() -> Services:
    settings = load_settings()
    return Services(
        settings=settings,
        tuned=load_tuned(),
        embedder=LlamaEmbedder(settings.embed_url),
        reranker=LlamaReranker(settings.rerank_url),
        answer_model=LlamaAnswerModel(settings.chat_url),
        database_url=settings.database_url,
    )


def known_documents(settings: Settings) -> dict[str, Path]:
    """Document id -> PDF path, from the committed manifest. The only files /pdf/ will ever serve."""
    return {document.id: settings.corpus_dir / document.file_name for document in corpus_documents(settings)}


def create_app(services: Services | None = None) -> FastAPI:
    state: dict[str, Services] = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        state["services"] = services or default_services()
        yield

    app = FastAPI(title="local-rag-workbench", version="0.1.0", lifespan=lifespan, docs_url=None, redoc_url=None)

    def current() -> Services:
        if "services" not in state:
            state["services"] = services or default_services()
        return state["services"]

    @app.get("/healthz")
    def healthz() -> JSONResponse:
        svc = current()
        checks: dict[str, str] = {}
        try:
            with svc.connection() as connection:
                connection.execute("SELECT 1")
            checks["database"] = "ok"
        except HTTPException as error:
            checks["database"] = str(error.detail)
        for name, url in (
            ("embed", svc.settings.embed_url),
            ("rerank", svc.settings.rerank_url),
            ("chat", svc.settings.chat_url),
        ):
            try:
                checks[name] = "ok" if httpx.get(f"{url}/health", timeout=2.0).status_code == 200 else "not ready"
            except httpx.HTTPError:
                checks[name] = "not reachable; run `make models-up`"
        healthy = all(value == "ok" for value in checks.values())
        return JSONResponse(
            {"status": "ok" if healthy else "degraded", "checks": checks}, status_code=200 if healthy else 503
        )

    @app.get("/documents")
    def documents() -> dict[str, Any]:
        svc = current()
        with svc.connection() as connection:
            rows = connection.execute(
                """
                SELECT d.id, d.title, d.pages, d.chars, d.sections, d.sha256,
                       count(*) FILTER (WHERE c.strategy = 'section') AS section_chunks,
                       count(*) FILTER (WHERE c.strategy = 'page_window') AS page_window_chunks
                FROM documents d LEFT JOIN chunks c ON c.document_id = d.id
                GROUP BY d.id ORDER BY d.id
                """
            ).fetchall()
        return {
            "documents": [
                {
                    "id": row[0],
                    "title": row[1],
                    "pages": row[2],
                    "chars": row[3],
                    "sections": row[4],
                    "sha256": row[5],
                    "chunks": {"section": row[6], "page_window": row[7]},
                    "pdf": f"/pdf/{row[0]}",
                }
                for row in rows
            ],
            "defaults": {"candidates": svc.tuned.candidates, "final_k": svc.tuned.final_k, "rrf_k": svc.tuned.rrf_k},
        }

    @app.get("/playbooks")
    def list_playbooks() -> dict[str, Any]:
        svc = current()
        listed = []
        for version in playbooks.versions(svc.playbook_dir):
            playbook = playbooks.load(version, svc.playbook_dir)
            listed.append(
                {
                    "version": version,
                    "note": playbook.note,
                    "retrieval": playbook.retrieval.label(),
                    "search_steps": playbook.search_steps_on,
                    "quote_first": playbook.quote_first,
                    "cite_by_reranker": playbook.cite_by_reranker,
                    "verify": playbook.verify.enabled,
                    "examples": len(playbook.examples),
                    "examples_per_question": playbook.examples_per_question,
                    "vocabulary_notes": len(playbook.vocabulary),
                }
            )
        return {"playbooks": listed, "latest": listed[-1]["version"] if listed else None}

    @app.post("/ask")
    def ask_question(request: AskRequest) -> dict[str, Any]:
        svc = current()
        question = request.question.strip()
        if not question:
            raise HTTPException(status_code=422, detail="the question is empty")
        if request.document is not None and request.document not in known_documents(svc.settings):
            raise HTTPException(status_code=404, detail="unknown document")
        overrides: dict[str, Any] = {
            "chunking": request.chunking,
            "search": request.search,
            "rerank": request.rerank,
            "abstain": request.abstain,
            "document": request.document,
        }
        for name in ("candidates", "final_k", "rrf_k"):
            value = getattr(request, name)
            if value is not None:
                overrides[name] = value
        config = default_config(svc.tuned, **overrides)
        try:
            config.validate()
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        prepared: Prepared | None = None
        if request.playbook != "none":
            try:
                prepared = svc.prepared(request.playbook)
            except PlaybookError as error:
                raise HTTPException(status_code=404, detail=str(error)) from error
            except ModelServerError as error:
                raise HTTPException(status_code=503, detail=str(error)) from error
        with svc.connection() as connection:
            deps = Deps(
                connection=connection,
                embedder=svc.embedder,
                reranker=svc.reranker,
                answer_model=svc.answer_model,
                tuned=svc.tuned,
                titles=load_titles(connection),
            )
            try:
                if prepared is not None:
                    return taught_payload(ask_taught(question, prepared, deps, request.document))
                result = ask(question, config, deps)
            except ModelServerError as error:
                raise HTTPException(status_code=503, detail=str(error)) from error
        return result_payload(result)

    @app.get("/pdf/{document}")
    def pdf(document: str) -> FileResponse:
        # The id is looked up in the manifest. It is never joined into a path, so "../" or an
        # absolute path in the URL cannot name a file.
        path = known_documents(current().settings).get(document)
        if path is None:
            raise HTTPException(status_code=404, detail="unknown document")
        if not path.is_file():
            raise HTTPException(status_code=404, detail="the PDF is not on disk; run `make corpus`")
        return FileResponse(path, media_type="application/pdf", content_disposition_type="inline", filename=path.name)

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html", media_type="text/html")

    return app


app = create_app()
