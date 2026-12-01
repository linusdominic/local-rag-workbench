"""Deterministic stand-ins for the three models, behind the same interfaces as the real ones.

They exist so that the database tests and CI run the real SQL and the real pipeline
without downloading weights. They are not models: a hashed bag of words has no notion of
meaning, and no retrieval number in results/ comes from them.
"""

from __future__ import annotations

import hashlib
import math
import re

from ragbench.models import EMBEDDING_DIM, Completion

_WORD = re.compile(r"[a-z0-9]+")


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


class HashEmbedder:
    """A hashed bag of words: each word adds 1 to one of 1024 buckets, then L2-normalise."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._one(text) for text in texts]

    def count(self, text: str) -> int:
        return len(text.split())

    @staticmethod
    def _one(text: str) -> list[float]:
        vector = [0.0] * EMBEDDING_DIM
        for word in _words(text):
            bucket = int.from_bytes(hashlib.sha256(word.encode()).digest()[:4], "big") % EMBEDDING_DIM
            vector[bucket] += 1.0
        norm = math.sqrt(sum(x * x for x in vector))
        if norm == 0.0:
            vector[0] = 1.0
            return vector
        return [x / norm for x in vector]


class OverlapReranker:
    """Score = share of the query's distinct words that appear in the document, as a logit-like number."""

    def score(self, query: str, documents: list[str]) -> list[float]:
        wanted = set(_words(query))
        scores = []
        for document in documents:
            share = len(wanted & set(_words(document))) / len(wanted) if wanted else 0.0
            scores.append(10.0 * share - 5.0)
        return scores


class EchoAnswerModel:
    """Answers with the first sentence of excerpt [1] and cites it, or refuses when there is none."""

    def chat(self, messages: list[dict[str, str]], max_tokens: int | None = None) -> Completion:
        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        return self.complete(system, user)

    def complete(self, system: str, user: str) -> Completion:
        match = re.search(r"^\[1\][^\n]*\n(.+?)(?:\n\[2\]|\nQuestion:)", user, flags=re.DOTALL | re.MULTILINE)
        if match is None:
            text = "Not in the documents."
        else:
            first = re.split(r"(?<=[.!?])\s", match.group(1).strip(), maxsplit=1)[0]
            text = f"{first} [1]"
        return Completion(text=text, prompt_tokens=len(user.split()), completion_tokens=len(text.split()))
