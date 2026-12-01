"""`make teach-eval`: the taught system against the baseline on the TEST split.

    python -m ragbench.teach.evaluate                # final run, ablations, grading, report
    python -m ragbench.teach.evaluate --no-grade     # the same without the graded score
    python -m ragbench.teach.evaluate --report-only  # write the report again from the recorded files

In order, each step skipped when its file exists:

1. the final test run with the last accepted playbook (results/teach/test_final.json),
   only after the coaching loop has stopped;
2. three ablations of the frozen playbook on the test split (nothing is chosen from them);
3. the graded score of the baseline and final answers (results/teach/graded.json), with
   the money reserved for it;
4. results/teach/report.json and report.md.
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path
from typing import Any

from ragbench.config import load_settings
from ragbench.db import connect
from ragbench.evalcore import load_eval_set
from ragbench.teach import playbook as playbooks
from ragbench.teach.budget import Ledger, cap_from_environment, load_prices, reserve_from_environment
from ragbench.teach.grade import build_items, grade_items, graded_summary
from ragbench.teach.harness import RESULTS_DIR, make_teacher
from ragbench.teach.loop import read_rounds
from ragbench.teach.report import write_report
from ragbench.teach.runner import outcome_from_row
from ragbench.teach.score import paired
from ragbench.teach.teacher import TEACHER_MODEL, TEACHER_NAME
from ragbench.teach.testrun import ABLATIONS, BASELINE_PATH, FINAL_PATH, ablated, record

GRADED_PATH = RESULTS_DIR / "graded.json"
STOPPED_PATH = RESULTS_DIR / "stopped.json"
STUDENT_NAME = "Qwen2.5-3B-Instruct (Q4_K_M) through llama-server"


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _now() -> str:
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_grading() -> None:
    settings = load_settings()
    harness = make_teacher("claude", run="grade")
    baseline, final = _read(BASELINE_PATH), _read(FINAL_PATH)
    questions = {question.id: question for question in load_eval_set(settings).split("test")}
    chunk_ids = sorted({chunk for run in (baseline, final) for row in run["rows"] for chunk in row["used_chunks"]})
    with connect(settings.database_url) as connection:
        rows = connection.execute("SELECT id, header, body FROM chunks WHERE id = ANY(%s)", (chunk_ids,)).fetchall()
        connection.rollback()
    chunk_text = {int(str(row[0])): (f"{row[1]}\n{row[2]}" if row[1] else str(row[2])) for row in rows}
    items = build_items([baseline["rows"], final["rows"]], questions, chunk_text)
    spent_before = harness.teacher.guard.spent()
    print(f"grade: {len(items)} distinct answers to grade; {spent_before:.4f} USD spent before grading")
    grades, ungraded = grade_items(harness.teacher, items)
    result = {
        "generated": _now(),
        "model": TEACHER_MODEL,
        "items": len(items),
        "ungraded": ungraded,
        "cost_usd": round(harness.teacher.guard.spent() - spent_before, 6),
        "baseline": graded_summary(baseline["rows"], grades),
        "final": graded_summary(final["rows"], grades),
        "grades": grades,
    }
    GRADED_PATH.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"grade: wrote {GRADED_PATH.name}; grading cost {result['cost_usd']:.4f} USD")


def build_report() -> dict[str, Any]:
    baseline, final = _read(BASELINE_PATH), _read(FINAL_PATH)
    before = [outcome_from_row(row) for row in baseline["rows"]]
    after = [outcome_from_row(row) for row in final["rows"]]
    playbook = playbooks.load(final["playbook"])
    ablations = {}
    for name, description in ABLATIONS.items():
        path = RESULTS_DIR / f"test_ablation_{name}.json"
        if path.exists():
            run = _read(path)
            ablations[name] = {
                "description": description,
                "generated": run["generated"],
                "summary": run["summary"],
                "cost": run["cost"],
                "paired_against_final": paired([outcome_from_row(row) for row in run["rows"]], after),
            }
    graded = _read(GRADED_PATH) if GRADED_PATH.exists() else None
    if graded is not None:
        ids = [row["id"] for row in baseline["rows"]]
        a = [1 if graded["baseline"]["per_question"][qid] else 0 for qid in ids]
        b = [1 if graded["final"]["per_question"][qid] else 0 for qid in ids]
        from ragbench.scoring import mcnemar_exact

        only_before, only_after, p_value = mcnemar_exact(a, b)
        graded = {
            **{key: value for key, value in graded.items() if key != "grades"},
            "paired": {
                "only_before_correct": only_before,
                "only_after_correct": only_after,
                "mcnemar_p": round(p_value, 4),
            },
        }
    ledger = Ledger()
    entries = ledger.entries()
    prices = load_prices()
    final_failures: dict[str, int] = {}
    for row in final["rows"]:
        if row["correct"]:
            continue
        if row["kind"] == "unanswerable":
            reason = "unanswerable question answered"
        elif not row["evidence_in_front"]:
            reason = (
                "evidence not among the reranked candidates"
                if row["evidence_rank"] is None
                else "evidence among the candidates but not in the prompt"
            )
        elif row["refused_by"] is not None:
            reason = "refused with the evidence in front"
        elif row["flagged"]:
            reason = "answer failed the format checks"
        elif not row["contains_fact"]:
            reason = "evidence in front, expected fact missing from the answer"
        else:
            reason = "fact right, citation does not cover the evidence"
        final_failures[reason] = final_failures.get(reason, 0) + 1
    practice_path = RESULTS_DIR / "practice.json"
    first_attempt = [
        {
            key: entry.get(key)
            for key in (
                "round",
                "kind",
                "scope",
                "status",
                "from_version",
                "version",
                "proposed",
                "edit_summary",
                "validation_before",
                "validation_after",
                "teacher_cost_usd",
            )
        }
        for entry in read_rounds(RESULTS_DIR / "first_attempt" / "rounds.jsonl")
    ]
    settings_path = RESULTS_DIR / "settings.json"
    eval_path = RESULTS_DIR.parent / "eval.json"
    return {
        "generated": _now(),
        "machine": _read(eval_path).get("machine") if eval_path.exists() else None,
        "teacher": {"name": TEACHER_NAME, "model": TEACHER_MODEL},
        "student": STUDENT_NAME,
        "target_accuracy": 0.90,
        "test": {
            "baseline": {
                key: baseline[key] for key in ("generated", "playbook", "seconds", "summary", "cost", "reruns")
            },
            "final": {key: final[key] for key in ("generated", "playbook", "seconds", "summary", "cost", "reruns")},
            "paired": paired(before, after),
            "final_failures": dict(sorted(final_failures.items(), key=lambda pair: -pair[1])),
            "ablations": ablations,
        },
        "graded": graded,
        "playbook": {
            "version": playbook.version,
            "retrieval": playbook.retrieval.label(),
            "search_steps": playbook.search_steps_on,
            "hypothetical_passage": playbook.hypothetical_passage,
            "quote_first": playbook.quote_first,
            "cite_by_reranker": playbook.cite_by_reranker,
            "verify": playbook.verify.enabled,
            "examples": len(playbook.examples),
            "examples_per_question": playbook.examples_per_question,
            "vocabulary_notes": len(playbook.vocabulary),
        },
        "rounds": [
            {
                key: entry.get(key)
                for key in (
                    "round",
                    "kind",
                    "text",
                    "scope",
                    "at",
                    "status",
                    "from_version",
                    "version",
                    "proposed",
                    "diagnosis",
                    "edit_summary",
                    "edits_dropped",
                    "detail",
                    "validation_before",
                    "validation_after",
                    "paired",
                    "teacher_cost_usd",
                    "batch",
                )
            }
            for entry in read_rounds(RESULTS_DIR / "rounds.jsonl")
        ],
        "first_attempt": first_attempt,
        "stopped": _read(STOPPED_PATH) if STOPPED_PATH.exists() else None,
        "settings": _read(settings_path) if settings_path.exists() else None,
        "practice": _read(practice_path) if practice_path.exists() else None,
        "spend": {
            "total_usd": round(ledger.total(), 6),
            "by_purpose_usd": {purpose: round(total, 6) for purpose, total in ledger.total_by_purpose().items()},
            "calls": len(entries),
            "input_tokens": sum(
                e.input_tokens + e.cache_creation_input_tokens + e.cache_read_input_tokens for e in entries
            ),
            "cache_read_tokens": sum(e.cache_read_input_tokens for e in entries),
            "output_tokens": sum(e.output_tokens for e in entries),
            "cap_usd": cap_from_environment(),
            "grading_reserve_usd": reserve_from_environment(),
            "prices_read_on": prices.read_on,
            "prices_usd_per_million_tokens": prices.price(TEACHER_MODEL).__dict__,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--no-grade", action="store_true")
    arguments = parser.parse_args()
    if not BASELINE_PATH.exists():
        raise SystemExit("no baseline test run. Run `make teach-baseline` and `make teach` first.")
    if not arguments.report_only:
        if not FINAL_PATH.exists():
            if not STOPPED_PATH.exists():
                raise SystemExit("the coaching loop has not stopped yet. Run `make teach` to a stop condition first.")
            final = playbooks.latest()
            record(FINAL_PATH, f"final ({final.version})", final, None, use_cache=False)
        final = playbooks.load(_read(FINAL_PATH)["playbook"])
        for name in ABLATIONS:
            path = RESULTS_DIR / f"test_ablation_{name}.json"
            if not path.exists():
                record(path, f"ablation {name}", ablated(final, name), None, use_cache=True)
        if not arguments.no_grade and not GRADED_PATH.exists():
            run_grading()
    if not FINAL_PATH.exists():
        raise SystemExit("no final test run to report on")
    report = build_report()
    (RESULTS_DIR / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_report(report, RESULTS_DIR / "report.md")
    base, taught = report["test"]["baseline"]["summary"]["accuracy"], report["test"]["final"]["summary"]["accuracy"]
    print(
        "teach-eval: wrote results/teach/report.json and report.md. "
        f"Test accuracy: baseline {base['count']}/{base['n']} "
        f"= {base['share']:.3f}, taught ({report['playbook']['version']}) {taught['count']}/{taught['n']} = "
        f"{taught['share']:.3f}. Teacher spend {report['spend']['total_usd']:.4f} USD."
    )


if __name__ == "__main__":
    main()
