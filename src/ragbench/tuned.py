"""The retrieval settings chosen on the dev split.

config/retrieval.json is written by `make tune` (tune.py) and read by everything else.
The dev numbers behind each choice are in results/tuning.json and results/tuning.md.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ragbench.config import ROOT

TUNED_PATH = ROOT / "config" / "retrieval.json"


def config_key(chunking: str, search: str, rerank: bool) -> str:
    return f"{chunking}/{search}/{'rerank' if rerank else 'no-rerank'}"


@dataclass(frozen=True)
class Tuned:
    tuned: bool
    section_target_tokens: int
    candidates: int
    final_k: int
    rrf_k: int
    # config_key -> abstention cut-off on that configuration's signal (see abstain.py)
    cutoffs: dict[str, float]

    def cutoff_for(self, chunking: str, search: str, rerank: bool) -> float | None:
        return self.cutoffs.get(config_key(chunking, search, rerank))

    def as_dict(self) -> dict[str, Any]:
        return {
            "tuned": self.tuned,
            "section_target_tokens": self.section_target_tokens,
            "candidates": self.candidates,
            "final_k": self.final_k,
            "rrf_k": self.rrf_k,
            "cutoffs": dict(sorted(self.cutoffs.items())),
        }


def load_tuned(path: Path = TUNED_PATH) -> Tuned:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return Tuned(
        tuned=bool(raw.get("tuned", False)),
        section_target_tokens=int(raw["section_target_tokens"]),
        candidates=int(raw["candidates"]),
        final_k=int(raw["final_k"]),
        rrf_k=int(raw["rrf_k"]),
        cutoffs={str(key): float(value) for key, value in raw.get("cutoffs", {}).items()},
    )


def save_tuned(tuned: Tuned, note: str, path: Path = TUNED_PATH) -> None:
    payload = {"note": note, **tuned.as_dict()}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
