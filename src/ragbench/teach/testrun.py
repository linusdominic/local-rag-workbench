"""Runs on the TEST split, and the rules that keep them few.

    python -m ragbench.teach.testrun baseline             the base system, before any teaching
    python -m ragbench.teach.testrun final                the last accepted playbook, after teaching has ended
    python -m ragbench.teach.testrun ablation NAME        a part of the final playbook removed, after the final run

The headline needs exactly two runs: baseline and final. Each is written once. Running
one again needs `--rerun "why"`, and the reason and the replaced run's numbers stay in
the file. The baseline is the file whose existence allows the first call to the teacher
(teacher.TeacherClient). Ablations are only possible once the final run is recorded, and
nothing is chosen from them.

No test question, evidence quote or answer from these files is ever put into a prompt
for the teacher during teaching. The loop does not read them.
"""

from __future__ import annotations

import argparse
import datetime
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from ragbench.config import ROOT, load_settings
from ragbench.evalcore import load_eval_set, quantile
from ragbench.teach import playbook as playbooks
from ragbench.teach.playbook import Playbook, Step
from ragbench.teach.runner import open_deps, outcome_from_row, row, run_questions
from ragbench.teach.score import summarize
from ragbench.teach.student import prepare

RESULTS_DIR = ROOT / "results" / "teach"
BASELINE_PATH = RESULTS_DIR / "test_baseline.json"
FINAL_PATH = RESULTS_DIR / "test_final.json"

ABLATIONS = {
    "no-search-steps": "the final playbook with every search step switched off",
    "no-answer-playbook": "the final playbook with the base answer prompt (no taught wording, examples or procedure)",
    "settings-only": "the final retrieval settings with nothing else of the playbook",
}


def ablated(playbook: Playbook, name: str) -> Playbook:
    off = Step()
    if name == "no-search-steps":
        return replace(
            playbook,
            rewrite=off,
            rerank_with_rewrite=False,
            multi_query=off,
            hypothetical_passage=False,
            decompose=off,
            second_try=off,
        )
    if name == "no-answer-playbook":
        return replace(
            playbook,
            answer_instructions="",
            answer_reminder="",
            quote_first=False,
            cite_by_reranker=False,
            verify=off,
            examples_per_question=0,
        )
    if name == "settings-only":
        return Playbook(version=playbook.version, parent=playbook.parent, retrieval=playbook.retrieval)
    raise KeyError(name)


def cost_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """What a question costs the local machine: time, calls to the answer model, prompt length."""
    totals = [float(r["total_ms"]) for r in rows]
    calls = [int(r["student_calls"]) for r in rows]
    prompts = [int(r["answer_prompt_tokens"]) for r in rows if r["answer_prompt_tokens"]]
    all_prompt = [int(r["prompt_tokens"]) for r in rows]
    stages: dict[str, list[float]] = {}
    for r in rows:
        for stage, ms in r["timings_ms"].items():
            stages.setdefault(stage, []).append(float(ms))
    return {
        "questions": len(rows),
        "latency_ms": {"p50": round(quantile(totals, 0.5), 1), "p95": round(quantile(totals, 0.95), 1)},
        "mean_latency_ms": round(sum(totals) / len(totals), 1),
        "student_calls_per_question": round(sum(calls) / len(calls), 2),
        "answer_prompt_tokens": {
            "mean": round(sum(prompts) / len(prompts), 1) if prompts else None,
            "p95": round(quantile([float(p) for p in prompts], 0.95), 1) if prompts else None,
        },
        "student_prompt_tokens_per_question": round(sum(all_prompt) / len(all_prompt), 1),
        "mean_ms_by_stage": {stage: round(sum(values) / len(rows), 1) for stage, values in sorted(stages.items())},
    }


def record(
    path: Path, label: str, playbook: Playbook | None, rerun_reason: str | None, use_cache: bool
) -> dict[str, Any]:
    previous: dict[str, Any] | None = None
    if path.exists():
        if not rerun_reason:
            raise SystemExit(f'{path.name} is already recorded. A test run is repeated only with --rerun "why".')
        previous = json.loads(path.read_text(encoding="utf-8"))
    settings = load_settings()
    evalset = load_eval_set(settings)
    test = evalset.split("test")
    started = time.perf_counter()
    with open_deps(settings, use_cache=use_cache) as deps:
        prepared = None if playbook is None else prepare(playbook, deps.embedder)
        ran = run_questions(deps, test, evalset.gold, prepared, label)
    rows = [row(one) for one in ran]
    result: dict[str, Any] = {
        "generated": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "label": label,
        "split": "test",
        "playbook": "none" if playbook is None else playbook.version,
        "cache_used": use_cache,
        "seconds": round(time.perf_counter() - started, 1),
        "summary": summarize([outcome_from_row(r) for r in rows]),
        "cost": cost_summary(rows),
        "reruns": [],
        "rows": rows,
    }
    if previous is not None:
        result["reruns"] = [
            *previous.get("reruns", []),
            {
                "replaced_run_generated": previous["generated"],
                "replaced_run_accuracy": previous["summary"]["accuracy"],
                "reason": rerun_reason,
            },
        ]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    accuracy = result["summary"]["accuracy"]
    print(
        f"{label}: accuracy {accuracy['count']}/{accuracy['n']} = {accuracy['share']:.3f} on the test split, "
        f"written to {path.relative_to(ROOT)} in {result['seconds']:.0f} s"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["baseline", "final", "ablation"])
    parser.add_argument("name", nargs="?", choices=sorted(ABLATIONS))
    parser.add_argument("--rerun", metavar="WHY", help="replace a recorded run and keep the reason in the file")
    arguments = parser.parse_args()
    if arguments.what == "baseline":
        record(BASELINE_PATH, "baseline", None, arguments.rerun, use_cache=False)
        return
    if not BASELINE_PATH.exists():
        raise SystemExit("record the baseline first: make teach-baseline")
    final = playbooks.latest()
    if arguments.what == "final":
        record(FINAL_PATH, f"final ({final.version})", final, arguments.rerun, use_cache=False)
        return
    if arguments.name is None:
        raise SystemExit("name the ablation: " + ", ".join(sorted(ABLATIONS)))
    if not FINAL_PATH.exists():
        raise SystemExit("ablations run after the final test run, with everything frozen")
    recorded = json.loads(FINAL_PATH.read_text(encoding="utf-8"))
    if recorded["playbook"] != final.version:
        raise SystemExit(f"the final run used {recorded['playbook']} but the latest playbook is {final.version}")
    path = RESULTS_DIR / f"test_ablation_{arguments.name}.json"
    record(path, f"ablation {arguments.name}", ablated(final, arguments.name), arguments.rerun, use_cache=True)


if __name__ == "__main__":
    main()
