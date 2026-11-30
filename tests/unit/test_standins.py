from __future__ import annotations

import math

from ragbench.answer import Excerpt, build_user_prompt, check_answer
from ragbench.models import EMBEDDING_DIM
from ragbench.standins import EchoAnswerModel, HashEmbedder, OverlapReranker


def test_hash_embedder_is_deterministic_normalised_and_rewards_shared_words() -> None:
    embedder = HashEmbedder()
    first, second, third = embedder.embed(
        ["widget quota per account", "the widget quota", "unrelated sentence entirely"]
    )
    assert first == embedder.embed(["widget quota per account"])[0]
    assert len(first) == EMBEDDING_DIM
    assert abs(math.sqrt(sum(x * x for x in first)) - 1.0) < 1e-9

    def cosine(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b, strict=True))

    assert cosine(first, second) > cosine(first, third)
    assert embedder.embed([""])[0][0] == 1.0  # an empty text still gets a unit vector
    assert embedder.count("three short words") == 3


def test_overlap_reranker_orders_by_shared_words() -> None:
    scores = OverlapReranker().score("widget quota", ["the widget quota is 100", "a widget", "nothing here"])
    assert scores == sorted(scores, reverse=True)
    assert scores[0] == 5.0 and scores[2] == -5.0


def test_echo_answer_model_cites_the_first_excerpt_or_refuses() -> None:
    model = EchoAnswerModel()
    excerpts = [
        Excerpt(1, "Guide", "Guide > A", 1, 1, "The quota is 100. More text."),
        Excerpt(2, "Guide", "", 2, 2, "Other."),
    ]
    completion = model.complete("system", build_user_prompt("What is the quota?", excerpts))
    assert completion.text == "The quota is 100. [1]"
    assert not check_answer(completion.text, 2).flagged
    assert model.complete("system", "Excerpts:\n\nQuestion: anything").text == "Not in the documents."
