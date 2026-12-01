"""Where a teaching run reads and writes, and which teacher it talks to.

With the real teacher everything goes to the committed places: teach/practice.yaml,
teach/playbooks/, results/teach/. With the scripted teacher the same code writes under
.run/teach-scripted/ instead, so a rehearsal of the whole loop costs nothing and leaves
the committed results alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ragbench.config import ROOT
from ragbench.teach.budget import (
    BudgetGuard,
    Ledger,
    PriceTable,
    cap_from_environment,
    load_prices,
    reserve_from_environment,
)
from ragbench.teach.teacher import SCRIPTED_MODEL, TEACHER_MODEL, ClaudeTeacher, TeacherClient

RESULTS_DIR = ROOT / "results" / "teach"
SCRIPTED_ROOT = ROOT / ".run" / "teach-scripted"


@dataclass
class Harness:
    teacher: TeacherClient
    scripted: bool
    results_dir: Path
    practice_path: Path
    playbook_dir: Path

    @property
    def rounds_path(self) -> Path:
        return self.results_dir / "rounds.jsonl"

    @property
    def settings_path(self) -> Path:
        return self.results_dir / "settings.json"

    @property
    def rejected_dir(self) -> Path:
        return self.results_dir / "rejected"


def make_teacher(kind: str, run: str) -> Harness:
    prices = load_prices()
    if kind == "scripted":
        from ragbench.teach.scripted import scripted_teacher

        # The rehearsal prices its made-up token counts like the real model, into a ledger of its own.
        table = PriceTable(read_on=prices.read_on, models={SCRIPTED_MODEL: prices.price(TEACHER_MODEL)})
        guard = BudgetGuard(
            Ledger(SCRIPTED_ROOT / "ledger.jsonl"), table, cap_from_environment(), reserve_from_environment()
        )
        return Harness(
            teacher=TeacherClient(scripted_teacher(), guard, run),
            scripted=True,
            results_dir=SCRIPTED_ROOT / "results",
            practice_path=SCRIPTED_ROOT / "practice.yaml",
            playbook_dir=SCRIPTED_ROOT / "playbooks",
        )
    if kind != "claude":
        raise ValueError(f"unknown teacher: {kind}")
    guard = BudgetGuard(Ledger(), prices, cap_from_environment(), reserve_from_environment())
    return Harness(
        teacher=TeacherClient(ClaudeTeacher(), guard, run, baseline_marker=RESULTS_DIR / "test_baseline.json"),
        scripted=False,
        results_dir=RESULTS_DIR,
        practice_path=ROOT / "teach" / "practice.yaml",
        playbook_dir=ROOT / "teach" / "playbooks",
    )
