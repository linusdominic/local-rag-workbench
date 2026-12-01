"""Render results/teach/report.json as Markdown. Every number is one that is in the JSON file."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ragbench.report import pct, table

KIND_LABELS = {
    "exact_term": "exact term",
    "paraphrase": "paraphrase",
    "multi_section": "multi-section",
    "cross_lingual": "cross-lingual",
    "unanswerable": "unanswerable",
}
ABLATION_LABELS = {
    "no-search-steps": "final playbook without its search steps",
    "no-answer-playbook": "final playbook with the base answer prompt",
    "settings-only": "final retrieval settings, nothing else",
}


def share(block: dict[str, Any]) -> str:
    if not block["n"]:
        return "none"
    return f"{block['count']} of {block['n']} ({pct(block['count'] / block['n'])})"


def ci(block: dict[str, Any]) -> str:
    if not block["n"]:
        return ""
    return f"{100 * block['ci95'][0]:.1f} to {100 * block['ci95'][1]:.1f}"


def seconds(ms: float) -> str:
    return f"{ms / 1000:.1f} s"


def p_value(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def bounds_sentence(report: dict[str, Any]) -> str:
    """What the numbers say about where the taught system stops, in one paragraph."""
    final = report["test"]["final"]["summary"]
    accuracy = final["accuracy"]
    ceilings = final["ceilings"]
    in_front = ceilings["evidence_in_front"]
    with_evidence = ceilings["accuracy_with_evidence_in_front"]
    target = report["target_accuracy"]
    verdict = "reaches" if accuracy["share"] >= target else "is below"
    parts = [
        f"The taught system answers {share(accuracy)} of the test questions correctly, which {verdict} the target of "
        f"{pct(target)}.",
        f"Retrieval put the evidence in front of the student for {share(in_front)} of the answerable questions. With "
        f"every one of those answered and cited correctly and every unanswerable question refused, accuracy would be "
        f"{pct(ceilings['accuracy_if_every_one_were_right'])}.",
        f"With the evidence in front of it the student is right on {share(with_evidence)}.",
    ]
    failures = report["test"]["final_failures"]
    if failures:
        listed = "; ".join(f"{name}: {count}" for name, count in failures.items())
        wrong = accuracy["n"] - accuracy["count"]
        parts.append(f"The {wrong} wrong answers: {listed}.")
    return " ".join(parts)


def compact_edits(entry: dict[str, Any]) -> str:
    """The edits of a round in a few words: switches and rewordings by name, examples and notes by count.

    The reasons the teacher gave for each edit are in rounds.jsonl and report.json.
    """
    items = entry.get("edit_summary") or []
    counted = {
        "add example": "worked example(s) added",
        "remove example": "worked example(s) removed",
        "vocabulary:": "vocabulary note(s) added",
        "remove vocabulary": "vocabulary note(s) removed",
    }
    names = [item.split(" (")[0] for item in items if not item.startswith(tuple(counted))]
    for prefix, label in counted.items():
        number = sum(1 for item in items if item.startswith(prefix))
        if number:
            names.append(f"{number} {label}")
    return "; ".join(names) or (entry.get("detail") or "no edit")


def round_table(rounds: list[dict[str, Any]]) -> str:
    rows = []
    for entry in rounds:
        if entry["kind"] == "note":
            continue
        before = entry["validation_before"]
        after = entry.get("validation_after") or before
        scope = entry.get("scope") or ("settings" if entry["kind"] == "settings" else "any")
        if entry["kind"] == "settings":
            what = f"harness: {entry['proposed']}"
        elif entry["status"] == "failed":
            what = f"no usable reply from the teacher ({entry.get('detail', '')})"
        else:
            what = compact_edits(entry)
        result = entry["status"] + (f" as {entry['version']}" if entry.get("version") else "")
        rows.append(
            [
                entry["round"],
                scope,
                entry["from_version"],
                what.replace("|", "/"),
                f"{before['correct']} of {before['questions']}",
                f"{after['correct']} of {after['questions']}",
                result,
                f"{entry['teacher_cost_usd']:.4f}",
            ]
        )
    headers = ["round", "scope", "from", "what was proposed", "validation before", "validation after", "result"]
    return table([*headers, "teacher USD"], rows)


def write_report(report: dict[str, Any], path: Path) -> None:
    test = report["test"]
    base, final = test["baseline"], test["final"]
    b, f = base["summary"], final["summary"]
    playbook = report["playbook"]
    out: list[str] = ["# Teaching the local model: results", ""]
    machine = report.get("machine") or {}
    where = (
        f" Machine: {machine['cpu']}, {machine['memory_gb']} GB, {machine['os']}; llama-server "
        f"{machine['llama_server'].removeprefix('version: ')}."
        if machine
        else ""
    )
    out += [
        f"Written by `make teach-eval` on {report['generated']}.{where}",
        "",
        f"Teacher: {report['teacher']['name']} (`{report['teacher']['model']}`) through the Claude API. Student: "
        f"{report['student']}. The teacher changed what the student is told and shown. No model's weights changed.",
        "",
        f"Both columns are measured on the test split of the base evaluation ({b['accuracy']['n']} questions). The "
        f"baseline run was recorded on {base['generated']}, before the first call to the teacher. The final run was "
        f"recorded on {final['generated']}, after the coaching loop had stopped, with playbook "
        f"`{playbook['version']}`.",
        "",
    ]
    for label, run in (("baseline", base), ("final", final)):
        for rerun in run["reruns"]:
            out += [
                f"The {label} run was repeated once more: {rerun['reason']} The run it replaced was recorded on "
                f"{rerun['replaced_run_generated']} with accuracy {share(rerun['replaced_run_accuracy'])}.",
                "",
            ]

    out += ["## 1. Accuracy on the test split", ""]
    out += [
        "An answerable question is correct when the answer contains the expected fact, cites an excerpt that covers "
        "the evidence quote (every quote for a multi-section question) and passes the answer checks. An unanswerable "
        "question is correct when the system refuses. No judge model is involved. The interval is a 95% percentile "
        "bootstrap over questions.",
        "",
    ]
    rows = [
        ["all questions", share(b["accuracy"]), ci(b["accuracy"]), share(f["accuracy"]), ci(f["accuracy"])],
    ]
    for kind, label in KIND_LABELS.items():
        if kind in b["by_kind"]:
            rows.append(
                [
                    label,
                    share(b["by_kind"][kind]["accuracy"]),
                    ci(b["by_kind"][kind]["accuracy"]),
                    share(f["by_kind"][kind]["accuracy"]),
                    ci(f["by_kind"][kind]["accuracy"]),
                ]
            )
    out += [table(["questions", "baseline", "95% interval", "taught", "95% interval"], rows), ""]
    pair = test["paired"]
    low, high = pair["difference_ci95"]
    out += [
        f"Paired on the same {pair['questions']} questions: {pair['only_after_correct']} are correct only after "
        f"teaching and {pair['only_before_correct']} only before. Exact McNemar test: "
        f"p = {p_value(pair['mcnemar_p'])}. "
        f"Difference in accuracy: {100 * pair['difference']:+.1f} points (95% interval {100 * low:+.1f} to "
        f"{100 * high:+.1f}).",
        "",
        bounds_sentence(report),
        "",
    ]

    out += ["## 2. The ceilings", ""]
    rows = []
    for label, s in (("baseline", b), ("taught", f)):
        c = s["ceilings"]
        rows.append(
            [
                label,
                share(c["evidence_in_front"]),
                share(c["accuracy_with_evidence_in_front"]),
                pct(c["accuracy_if_every_one_were_right"]),
                share(s["unanswerable"]["refused"]),
                s["answerable"]["wrongly_refused"],
            ]
        )
    out += [
        table(
            [
                "",
                "answerable questions with the evidence in front of the student",
                "correct among those",
                "accuracy if every one of those were right",
                "unanswerable questions refused",
                "answerable questions refused",
            ],
            rows,
        ),
        "",
        '"In front of the student" means that the excerpts in the answer prompt cover the evidence quote (both quotes '
        "for a multi-section question).",
        "",
    ]

    out += ["## 3. Two more scores", ""]
    rows = [["fact accuracy (no citation condition)", share(b["fact_accuracy"]), share(f["fact_accuracy"])]]
    graded = report.get("graded")
    if graded is not None:
        rows.append(
            [
                "graded by the teacher: answer correct and cited excerpts support it",
                share(graded["baseline"]["answer_correct_and_citations_support"]),
                share(graded["final"]["answer_correct_and_citations_support"]),
            ]
        )
        rows.append(
            [
                "graded by the teacher: answer correct",
                share(graded["baseline"]["answer_correct"]),
                share(graded["final"]["answer_correct"]),
            ]
        )
    out += [table(["score", "baseline", "taught"], rows), ""]
    out += [
        "Fact accuracy counts an answerable question as right when the answer contains the expected fact and passes "
        "the checks, whichever excerpt it cites.",
        "",
    ]
    if graded is not None:
        gp = graded["paired"]
        out += [
            f"The graded score: after the final run was recorded, {report['teacher']['name']} read {graded['items']} "
            "distinct delivered answers to answerable test questions from both runs, mixed and without the name of the "
            "system that wrote them, each with the question, the gold evidence, the expected fact and the text of the "
            "cited excerpts. A refusal was not sent: it is wrong for an answerable question and right for an "
            f"unanswerable one. {graded['ungraded']} answers stayed ungraded. Paired: {gp['only_after_correct']} "
            f"questions right only after teaching, {gp['only_before_correct']} only before, McNemar p = "
            f"{p_value(gp['mcnemar_p'])}. Against the deterministic score, the grader accepted "
            f"{graded['baseline']['graded_right_deterministic_wrong']} baseline and "
            f"{graded['final']['graded_right_deterministic_wrong']} taught answers that the deterministic score counts "
            f"as wrong, and rejected {graded['baseline']['graded_wrong_deterministic_right']} and "
            f"{graded['final']['graded_wrong_deterministic_right']} that it counts as right. "
            f"Grading cost {graded['cost_usd']:.4f} USD.",
            "",
        ]

    out += ["## 4. What the student costs per question", ""]
    rows = []
    for label, run in (("baseline", base), ("taught", final)):
        cost = run["cost"]
        rows.append(
            [
                label,
                seconds(cost["latency_ms"]["p50"]),
                seconds(cost["latency_ms"]["p95"]),
                cost["student_calls_per_question"],
                cost["answer_prompt_tokens"]["mean"],
                cost["answer_prompt_tokens"]["p95"],
                cost["student_prompt_tokens_per_question"],
            ]
        )
    out += [
        table(
            [
                "",
                "latency p50",
                "latency p95",
                "calls to the answer model per question",
                "answer prompt tokens, mean",
                "answer prompt tokens, p95",
                "prompt tokens over all calls, mean",
            ],
            rows,
        ),
        "",
    ]
    stages = sorted(set(base["cost"]["mean_ms_by_stage"]) | set(final["cost"]["mean_ms_by_stage"]))
    labels = {
        "steps": "search steps (answer model)",
        "generate": "answer (answer model)",
        "attribute": "citations set by the reranker",
    }
    rows = [
        [
            labels.get(stage, stage),
            base["cost"]["mean_ms_by_stage"].get(stage, 0.0),
            final["cost"]["mean_ms_by_stage"].get(stage, 0.0),
        ]
        for stage in stages
    ]
    out += [
        "Mean milliseconds per question by stage. Both runs made every model call (no cache), one question at a time.",
        "",
        table(["stage", "baseline", "taught"], rows),
        "",
    ]

    out += ["## 5. The final playbook", ""]
    steps = ", ".join(playbook["search_steps"]) or "none"
    out += [
        f"`teach/playbooks/{playbook['version']}.yaml`. Retrieval: {playbook['retrieval']}. Search steps on: {steps}"
        + (" (with a hypothetical passage)" if playbook["hypothetical_passage"] else "")
        + f". Quote first: {'on' if playbook['quote_first'] else 'off'}. Citations set by the reranker: "
        f"{'on' if playbook.get('cite_by_reranker') else 'off'}. Second pass (verify): "
        f"{'on' if playbook['verify'] else 'off'}. Worked examples: {playbook['examples']} in the bank, "
        f"{playbook['examples_per_question']} shown per question. Vocabulary notes: {playbook['vocabulary_notes']}.",
        "",
    ]

    rounds = report["rounds"]
    if rounds:
        out += ["## 6. Validation accuracy by round", ""]
        out += [
            "A candidate playbook is kept only when it answers strictly more of the validation questions correctly "
            "than the playbook before it. The validation questions are the validation half of the practice set and "
            "the dev split of the base evaluation. The teacher never sees them.",
            "",
        ]
        out += [round_table(rounds), ""]
        coach = [entry for entry in rounds if entry["kind"] == "coach"]
        harness = [entry for entry in rounds if entry["kind"] == "settings"]
        stopped = report.get("stopped") or {}
        line = (
            f"Of {len(coach)} coaching rounds {sum(1 for e in coach if e['status'] == 'accepted')} were accepted, "
            f"{sum(1 for e in coach if e['status'] == 'rejected')} rejected"
        )
        failed = sum(1 for e in coach if e["status"] == "failed")
        line += f" and {failed} had no usable reply from the teacher" if failed else ""
        line += (
            f". Of {len(harness)} proposals of the harness itself (retrieval settings) "
            f"{sum(1 for e in harness if e['status'] == 'accepted')} were accepted."
        )
        line += f" The loop stopped: {stopped['reason']}." if stopped else ""
        out += [line, ""]
        for entry in coach:
            if entry["status"] == "accepted" and entry.get("diagnosis"):
                out += [
                    f"Round {entry['round']}, accepted as {entry['version']}. The teacher's note: {entry['diagnosis']}",
                    "",
                ]
        for entry in rounds:
            dropped = entry.get("edits_dropped") or []
            if dropped:
                out += [f"Round {entry['round']}, edits dropped by code: " + "; ".join(dropped) + ".", ""]
        notes = [entry for entry in rounds if entry["kind"] == "note"]
        if notes:
            out += ["Changes to the harness between rounds, as they were written into the round log:", ""]
            out += [f"- {entry['at']}: {entry['text']}" for entry in notes]
            out += [""]

    first = report.get("first_attempt") or []
    if first:
        out += ["### The first form of the loop", ""]
        out += [
            "The loop first ran in an earlier form: a round could change anything at once, and the gate was the "
            f"{first[0]['validation_before']['questions']} practice validation questions alone. Its rounds are below. "
            "It was stopped and teaching was started again from the base playbook with one scope per round and with "
            "the dev split added to the gate, because a candidate that changes several things is accepted or "
            "rejected as a whole, and because the practice validation half has few unanswerable questions, almost "
            "all of them near misses. The versions in this table were set aside "
            "(`results/teach/first_attempt/`). The teacher calls are in the ledger and in the spend below.",
            "",
            round_table(first),
            "",
        ]

    settings = report.get("settings")
    if settings:
        out += ["## 7. Retrieval settings chosen again", ""]
        q = settings["questions"]
        out += [
            f"Chosen on {q['practice_validation']} practice validation questions and {q['base_dev']} questions of the "
            f"base dev split ({q['answerable']} of them answerable). The test split is not an input. Started from: "
            f"{settings['start']}. Chosen: {settings['chosen']}.",
            "",
        ]
        for step in settings["steps"]:
            out += [f"**{step['step']}** ({step['measure']})", ""]
            tried = step.get("tried")
            if tried and "settings" in tried[0]:
                rows = [
                    [
                        t["settings"],
                        pct(t["hit_at_1"]),
                        pct(t["hit_at_5"]),
                        pct(t["hit_at_10"]),
                        t["mrr_at_10"],
                        "chosen" if t["chosen"] else "",
                    ]
                    for t in tried
                ]
                out += [table(["settings", "hit@1", "hit@5", "hit@10", "MRR@10", ""], rows), ""]
            elif tried and "candidates" in tried[0]:
                rows = [
                    [
                        t["candidates"],
                        pct(t["hit_at_1"]),
                        pct(t["hit_at_5"]),
                        pct(t["hit_at_10"]),
                        t["mrr_at_10"],
                        "chosen" if t["chosen"] else "",
                    ]
                    for t in tried
                ]
                out += [table(["N", "hit@1", "hit@5", "hit@10", "MRR@10", ""], rows), ""]
            elif tried:
                rows = [
                    [
                        t["final_k"],
                        f"{t['correct']} of {t['questions']} ({pct(t['accuracy'])})",
                        t["answerable_with_evidence_in_front"],
                        "chosen" if t["chosen"] else "",
                    ]
                    for t in tried
                ]
                out += [table(["K", "correct", "answerable questions with the evidence in front", ""], rows), ""]
            else:
                without = step["without_cutoff"]
                line = f"Without a cut-off: {without['correct']} of {without['questions']} correct."
                if "with_cutoff" in step:
                    w = step["with_cutoff"]
                    line += f" With the cut-off {w['cutoff']:.4f}: {w['correct']} of {w['questions']}."
                out += [line + f" Chosen: {step['chosen']}.", ""]

    practice = report.get("practice")
    if practice:
        out += ["## 8. The practice set", ""]
        kept = practice["kept"]
        out += [
            f"The teacher drafted {practice['drafted']} items from {sum(practice['requested_slots'].values())} slots "
            f"({practice['calls_failed']} calls failed). Code kept {kept['items']}: "
            + ", ".join(f"{count} {KIND_LABELS.get(kind, kind)}" for kind, count in kept["by_kind"].items())
            + f". Split by a hash of the id: {kept['by_split'].get('teach', 0)} teach, "
            f"{kept['by_split'].get('validation', 0)} validation. "
            f"Passages were sampled from {practice['pool_chunks']:,} "
            f"section chunks, none of which overlaps one of the {practice['evaluation_evidence_spans_excluded']} "
            "evidence quotes of the base evaluation.",
            "",
            table(["dropped by code", "items"], [[reason, count] for reason, count in practice["dropped"].items()]),
            "",
        ]

    spend = report["spend"]
    out += ["## 9. What the teacher cost", ""]
    price = spend["prices_usd_per_million_tokens"]
    out += [
        table(
            ["purpose", "USD"],
            [[purpose, f"{usd:.4f}"] for purpose, usd in spend["by_purpose_usd"].items()]
            + [["total", f"{spend['total_usd']:.4f}"]],
        ),
        "",
        f"{spend['calls']} calls, {spend['input_tokens']:,} input tokens ({spend['cache_read_tokens']:,} of them read "
        f"from the prompt cache) and {spend['output_tokens']:,} output tokens, from `results/teach/ledger.jsonl`. The "
        f"cap was {spend['cap_usd']:.2f} USD with {spend['grading_reserve_usd']:.2f} USD of it reserved for grading. "
        f"Prices per million tokens, read on {spend['prices_read_on']}: input {price['input']:.2f}, output "
        f"{price['output']:.2f}, cache read {price['cache_read']:.2f}, 5-minute cache write "
        f"{price['cache_write_5m']:.2f}.",
        "",
    ]

    if test["ablations"]:
        out += ["## 10. What each part contributed", ""]
        out += [
            "Run on the test split after the final run, with the playbook frozen. Nothing was changed because of "
            "these numbers.",
            "",
        ]
        if not playbook["search_steps"]:
            out += [
                "The final playbook has no search step switched on. The row without search steps is therefore the "
                "final playbook run a second time, and the two rows below it are one and the same system: the final "
                "retrieval settings with the base answer prompt.",
                "",
            ]
        rows = [
            [
                "baseline",
                share(b["accuracy"]),
                share(b["ceilings"]["evidence_in_front"]),
                base["cost"]["student_calls_per_question"],
            ]
        ]
        for name, block in test["ablations"].items():
            s = block["summary"]
            rows.append(
                [
                    ABLATION_LABELS.get(name, name),
                    share(s["accuracy"]),
                    share(s["ceilings"]["evidence_in_front"]),
                    block["cost"]["student_calls_per_question"],
                ]
            )
        rows.append(
            [
                "final playbook",
                share(f["accuracy"]),
                share(f["ceilings"]["evidence_in_front"]),
                final["cost"]["student_calls_per_question"],
            ]
        )
        out += [
            table(
                [
                    "system",
                    "accuracy",
                    "answerable questions with the evidence in front",
                    "calls to the answer model per question",
                ],
                rows,
            ),
            "",
        ]
    path.write_text("\n".join(out).rstrip() + "\n", encoding="utf-8")
