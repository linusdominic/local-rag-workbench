"""A disk cache for the local models' answers, so that a repeated run only pays for what changed.

The coaching loop runs the same practice questions again for every candidate playbook.
The three local models are deterministic for a given input (greedy decoding, fixed seed),
so an embedding, a reranker score or a completion that was computed once is read back.

The cache lives in .run/ and is never committed. The two test runs behind the headline
numbers do not use it: their latency is measured with every call made.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from ragbench.models import AnswerModel, Completion, Embedder, Reranker


class DiskCache:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        self._db.commit()

    @staticmethod
    def key(namespace: str, payload: Any) -> str:
        text = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return namespace + ":" + hashlib.sha256(text.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Any | None:
        with self._lock:
            row = self._db.execute("SELECT value FROM kv WHERE key = ?", (key,)).fetchone()
        return None if row is None else json.loads(row[0])

    def put(self, key: str, value: Any) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO kv (key, value) VALUES (?, ?)", (key, json.dumps(value)))
            self._db.commit()

    def close(self) -> None:
        with self._lock:
            self._db.close()


class CachedEmbedder:
    def __init__(self, inner: Embedder, cache: DiskCache) -> None:
        self._inner = inner
        self._cache = cache
        self._memory: dict[str, list[float]] = {}

    def embed(self, texts: list[str]) -> list[list[float]]:
        for text in dict.fromkeys(texts):
            if text in self._memory:
                continue
            key = DiskCache.key("embed", text)
            stored = self._cache.get(key)
            if stored is None:
                stored = self._inner.embed([text])[0]
                self._cache.put(key, stored)
            self._memory[text] = [float(x) for x in stored]
        return [self._memory[text] for text in texts]


class CachedReranker:
    """One score per (question, excerpt), each asked for in a request of its own, as the base evaluation does."""

    def __init__(self, inner: Reranker, cache: DiskCache) -> None:
        self._inner = inner
        self._cache = cache
        self.calls = 0

    def score(self, query: str, documents: list[str]) -> list[float]:
        scores: list[float] = []
        for document in documents:
            key = DiskCache.key("rerank", [query, document])
            stored = self._cache.get(key)
            if stored is None:
                stored = self._inner.score(query, [document])[0]
                self._cache.put(key, stored)
                self.calls += 1
            scores.append(float(stored))
        return scores


class CachedAnswerModel:
    def __init__(self, inner: AnswerModel, cache: DiskCache) -> None:
        self._inner = inner
        self._cache = cache
        self.calls = 0
        self.hits = 0

    def complete(self, system: str, user: str) -> Completion:
        return self.chat([{"role": "system", "content": system}, {"role": "user", "content": user}])

    def chat(self, messages: list[dict[str, str]], max_tokens: int | None = None) -> Completion:
        key = DiskCache.key("chat", {"messages": messages, "max_tokens": max_tokens})
        stored = self._cache.get(key)
        if stored is not None:
            self.hits += 1
            return Completion(
                text=str(stored["text"]),
                prompt_tokens=int(stored["prompt_tokens"]),
                completion_tokens=int(stored["completion_tokens"]),
            )
        completion = self._inner.chat(messages, max_tokens)
        self.calls += 1
        self._cache.put(
            key,
            {
                "text": completion.text,
                "prompt_tokens": completion.prompt_tokens,
                "completion_tokens": completion.completion_tokens,
            },
        )
        return completion
