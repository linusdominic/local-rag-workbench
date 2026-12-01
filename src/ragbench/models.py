"""The three model roles and their llama-server clients.

Everything else in the package talks to the protocols, so the tests and CI can put
deterministic stand-ins (standins.py) behind the same interfaces.

The request and response shapes below are what llama-server build 11669 returned when
each endpoint was tried by hand:

    POST /v1/embeddings        {"input": [...]}                -> data[i].embedding, usage.prompt_tokens
    POST /v1/rerank            {"query": ..., "documents": []} -> results[] of {index, relevance_score}
    POST /v1/chat/completions  OpenAI chat shape               -> choices[0].message.content, usage, timings
    POST /tokenize             {"content": "one string"}       -> tokens[]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import httpx

EMBEDDING_DIM = 1024


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class TokenCounter(Protocol):
    def count(self, text: str) -> int: ...


class Reranker(Protocol):
    def score(self, query: str, documents: list[str]) -> list[float]:
        """One relevance score per document, in the order given. Higher is more relevant."""
        ...


@dataclass(frozen=True)
class Completion:
    text: str
    prompt_tokens: int
    completion_tokens: int


class AnswerModel(Protocol):
    def complete(self, system: str, user: str) -> Completion: ...

    def chat(self, messages: list[dict[str, str]], max_tokens: int | None = None) -> Completion:
        """A whole conversation (system, then user and assistant turns). The taught pipeline uses it
        for worked examples given as earlier turns and for its short search steps."""
        ...


class ModelServerError(RuntimeError):
    pass


def _post(client: httpx.Client, path: str, body: dict[str, Any]) -> dict[str, Any]:
    try:
        response = client.post(path, json=body)
    except httpx.HTTPError as error:
        raise ModelServerError(f"{client.base_url}{path}: {error!r}. Is `make models-up` running?") from error
    if response.status_code != 200:
        raise ModelServerError(f"{client.base_url}{path}: HTTP {response.status_code}: {response.text[:300]}")
    payload: dict[str, Any] = response.json()
    return payload


class LlamaEmbedder:
    """bge-m3 through llama-server. Vectors come back L2-normalised."""

    def __init__(self, base_url: str, timeout: float = 300.0) -> None:
        self._client = httpx.Client(base_url=base_url, timeout=timeout)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        payload = _post(self._client, "/v1/embeddings", {"input": texts})
        rows = sorted(payload["data"], key=lambda row: int(row["index"]))
        vectors = [[float(x) for x in row["embedding"]] for row in rows]
        if len(vectors) != len(texts) or any(len(v) != EMBEDDING_DIM for v in vectors):
            raise ModelServerError("embedding server returned an unexpected number or size of vectors")
        return vectors

    def count(self, text: str) -> int:
        """Tokens of the embedding model's own tokenizer, without the two special tokens."""
        payload = _post(self._client, "/tokenize", {"content": text})
        return len(payload["tokens"])


class LlamaReranker:
    """bge-reranker-v2-m3 through llama-server. Scores are the model's raw logits."""

    def __init__(self, base_url: str, timeout: float = 300.0) -> None:
        self._client = httpx.Client(base_url=base_url, timeout=timeout)

    def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        payload = _post(self._client, "/v1/rerank", {"query": query, "documents": documents})
        scores = [0.0] * len(documents)
        seen = 0
        for result in payload["results"]:
            scores[int(result["index"])] = float(result["relevance_score"])
            seen += 1
        if seen != len(documents):
            raise ModelServerError("rerank server returned a score for only some of the documents")
        return scores


class LlamaAnswerModel:
    """Qwen2.5-3B-Instruct through llama-server's chat endpoint. Greedy, fixed seed."""

    def __init__(self, base_url: str, max_tokens: int = 400, seed: int = 20261130, timeout: float = 300.0) -> None:
        self._client = httpx.Client(base_url=base_url, timeout=timeout)
        self._max_tokens = max_tokens
        self._seed = seed

    def complete(self, system: str, user: str) -> Completion:
        return self.chat([{"role": "system", "content": system}, {"role": "user", "content": user}])

    def count(self, text: str) -> int:
        """Tokens of the answer model's own tokenizer."""
        payload = _post(self._client, "/tokenize", {"content": text})
        return len(payload["tokens"])

    def chat(self, messages: list[dict[str, str]], max_tokens: int | None = None) -> Completion:
        body = {
            "messages": messages,
            "temperature": 0.0,
            "seed": self._seed,
            "max_tokens": self._max_tokens if max_tokens is None else max_tokens,
            # A cached prefix changes nothing in the text at temperature 0, but it would make
            # the generate timing depend on the previous question.
            "cache_prompt": False,
        }
        payload = _post(self._client, "/v1/chat/completions", body)
        usage = payload.get("usage", {})
        return Completion(
            text=str(payload["choices"][0]["message"]["content"]).strip(),
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
        )
