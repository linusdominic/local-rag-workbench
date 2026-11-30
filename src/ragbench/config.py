"""Settings. Every value has a default; the environment can override it (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


@dataclass(frozen=True)
class Settings:
    root: Path
    pg_port: int
    embed_port: int
    rerank_port: int
    chat_port: int
    api_port: int
    database_url: str

    @property
    def embed_url(self) -> str:
        return f"http://127.0.0.1:{self.embed_port}"

    @property
    def rerank_url(self) -> str:
        return f"http://127.0.0.1:{self.rerank_port}"

    @property
    def chat_url(self) -> str:
        return f"http://127.0.0.1:{self.chat_port}"

    @property
    def models_dir(self) -> Path:
        return self.root / "models"

    @property
    def corpus_dir(self) -> Path:
        return self.root / "corpus"

    @property
    def run_dir(self) -> Path:
        return self.root / ".run"

    @property
    def manifests_dir(self) -> Path:
        return self.root / "manifests"


def load_settings() -> Settings:
    pg_port = _int("RAG_PG_PORT", 45710)
    # The database is a throwaway container bound to loopback; its password is not a secret.
    default_url = f"postgresql://rag:rag@127.0.0.1:{pg_port}/rag"
    return Settings(
        root=Path(os.environ.get("RAG_ROOT", str(ROOT))),
        pg_port=pg_port,
        embed_port=_int("RAG_EMBED_PORT", 45711),
        rerank_port=_int("RAG_RERANK_PORT", 45712),
        chat_port=_int("RAG_CHAT_PORT", 45713),
        api_port=_int("RAG_API_PORT", 45714),
        database_url=os.environ.get("RAG_DATABASE_URL", default_url),
    )
