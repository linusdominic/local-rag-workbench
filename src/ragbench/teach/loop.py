"""The coaching loop.

    python -m ragbench.teach.loop                    # settings stage, then coaching rounds
    python -m ragbench.teach.loop --teacher scripted # a rehearsal without the API, written under .run/

Before the first round the harness chooses the retrieval settings again (settings.py).
That candidate and every later one pass the same gate: the playbook is kept only when it
answers strictly more of the validation questions correctly than the playbook before it.
A tie is a rejection. The validation questions are the `validation` half of the practice
set together with the dev split of the base evaluation. The practice questions are many
and written by the teacher; the dev questions are fewer, written by hand in the same way
as the test questions, and refuse-or-answer behaviour is judged better on them.

One round:

1. the student answers a batch of the `teach` questions with the current playbook;
2. the failures are collected with their trace: the question, the queries searched, where
   the evidence ranked, the excerpts shown, what the student wrote, which condition
   failed, and the model answer;
3. the teacher gets the current playbook, the history of earlier rounds, validation
   accuracy as numbers only, and a bounded sample of those failures, and returns
   structured edits, each with a one-line reason;
4. code applies the edits (dropping any that break a bound), runs the candidate on the
   validation questions, and accepts or rejects it.

Each round has one scope, in a fixed rotation: the answer step (its procedure and its
wording), the search steps, the worked examples. The teacher may only edit what is in the round's
scope and code drops the rest, so that the one number validation returns can be put down
to one kind of change. (A candidate that changes the procedure, the wording and the
examples at once is accepted or rejected as a whole, and nobody learns which part did it.)

The teacher sees questions of the teach split only. It never sees a validation question
or a dev question, and nothing from the base evaluation's test split is read by this
module.

The loop stops when validation accuracy reaches the target, at the round limit, or when
the budget guard refuses a call. Every round, accepted or not, is a line in
results/teach/rounds.jsonl.

After the last round the harness asks one more question of its own: with the taught
answer procedure, does the student do better with more or fewer excerpts in the prompt?
Each other value of K goes through the same gate.
"""

from __future__ import annotations

import argparse
import datetime
import json
import random
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ragbench.evalset import KINDS, Question
from ragbench.teach import playbook as playbooks
from ragbench.teach.budget import BudgetExceededError
from ragbench.teach.harness import Harness
from ragbench.teach.playbook import (
    ANSWER_INSTRUCTION_TOKENS,
    BASE_VERSION,
    EXAMPLE_BANK,
    EXAMPLE_TOKENS,
    EXAMPLES_PER_QUESTION,
    REMINDER_TOKENS,
    STEP_INSTRUCTION_TOKENS,
    VOCABULARY_NOTES,
    VOCABULARY_TOKENS,
    CountTokens,
    Playbook,
    RetrievalSettings,
)
from ragbench.teach.practice import PracticeItem
from ragbench.teach.runner import Ran
from ragbench.teach.schemas import PlaybookEdits
from ragbench.teach.score import accepts, paired, summarize
from ragbench.teach.teacher import TEACHER_NAME, TeacherError, TeacherRequest
from ragbench.tuned import Tuned

Evaluate = Callable[[Playbook, Sequence[Question]], list[Ran]]

TARGET = 0.90
MAX_FAILURES_SHOWN = 12
EXCERPT_CHARS = 420
COVERING_EXCERPT_CHARS = 1400


@dataclass(frozen=True)
class LoopConfig:
    max_rounds: int = 10
    batch_size: int = 40
    target: float = TARGET
    max_failures: int = MAX_FAILURES_SHOWN
    effort: str = "high"
    max_tokens: int = 12000
    seed: int = 20261201
    scoped: bool = True  # one scope per round, in the fixed rotation


def base_playbook(tuned: Tuned) -> Playbook:
    """The base system written down as a playbook: the dev-tuned settings and nothing switched on."""
    return Playbook(
        version=BASE_VERSION,
        note="The base system: the settings of config/retrieval.json, the base answer prompt, no search step.",
        retrieval=RetrievalSettings(
            candidates=tuned.candidates,
            final_k=tuned.final_k,
            rrf_k=tuned.rrf_k,
            use_cutoff=True,
            cutoff=tuned.cutoff_for("section", "hybrid", True),
        ),
    )


# --- what a failure is -------------------------------------------------------------------------


def failure_type(one: Ran) -> str | None:
    outcome = one.outcome
    if outcome.correct:
        return None
    if not outcome.answerable:
        return "unanswerable question answered"
    if not outcome.evidence_in_front:
        if one.evidence_rank is None:
            return "evidence not among the candidates"
        return "evidence among the candidates but below the top K"
    if outcome.refused:
        return "refused with the evidence in front"
    if outcome.flagged:
        return "answer failed the format checks"
    if not outcome.contains_fact:
        return "evidence in front, expected fact missing from the answer"
    return "fact right, citation does not cover the evidence"


def failure_counts(ran: Sequence[Ran]) -> dict[str, int]:
    counts = Counter(kind for kind in (failure_type(one) for one in ran) if kind is not None)
    return dict(sorted(counts.items(), key=lambda pair: (-pair[1], pair[0])))


def kind_line(ran: Sequence[Ran]) -> str:
    parts = []
    for kind in KINDS:
        members = [one for one in ran if one.question.kind == kind]
        if members:
            parts.append(f"{kind} {sum(1 for one in members if one.outcome.correct)}/{len(members)}")
    return ", ".join(parts)


def sample_failures(ran: Sequence[Ran], limit: int, seed: int) -> list[Ran]:
    """A bounded sample of the failures, taking turns over the failure types so that no type crowds out the rest."""
    groups: dict[str, list[Ran]] = {}
    for one in ran:
        kind = failure_type(one)
        if kind is not None:
            groups.setdefault(kind, []).append(one)
    rng = random.Random(seed)
    for members in groups.values():
        rng.shuffle(members)
    chosen: list[Ran] = []
    order = sorted(groups, key=lambda kind: (-len(groups[kind]), kind))
    while len(chosen) < limit and any(groups[kind] for kind in order):
        for kind in order:
            if groups[kind] and len(chosen) < limit:
                chosen.append(groups[kind].pop())
    return chosen


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def render_failure(number: int, one: Ran, item: PracticeItem) -> str:
    result, question = one.result, one.question
    lines = [
        f"--- failure {number} | kind: {question.kind} | {failure_type(one)} ---",
        f"Question: {question.question}",
    ]
    searched = [f"[{query.source}] {query.text}" for query in result.queries if query.source != "question"]
    if searched:
        lines.append("Queries the student wrote: " + " | ".join(searched))
    steps = [call for call in result.calls if not call.step.startswith("answer")]
    for call in steps:
        if call.step in ("decompose", "verify"):
            lines.append(f"Student's {call.step} reply: {_clip(call.output, 200)}")
    if question.answerable:
        for quote in item.evidence:
            lines.append(f'Gold evidence: "{_clip(quote, 500)}"')
        if one.evidence_rank is None:
            lines.append(f"Evidence rank: not among the {len(result.ranked)} reranked candidates")
        else:
            lines.append(
                f"Evidence rank after reranking: {one.evidence_rank} (the top {result.config.final_k} are shown)"
            )
        lines.append("Expected fact (patterns): " + " ; ".join(item.must_include))
        lines.append(f"Model answer: {item.model_answer}")
    else:
        lines.append(f"This question is unanswerable ({question.subkind}); the correct reply is the refusal sentence.")
    if result.used:
        lines.append("Excerpts shown to the student:")
        gold = set(item.evidence)
        for position, candidate in enumerate(result.used, start=1):
            covering = any(quote in candidate.body for quote in gold)
            limit = COVERING_EXCERPT_CHARS if covering else EXCERPT_CHARS
            mark = " (contains the gold evidence)" if covering else ""
            where = candidate.section_path.split(" > ")[-1] if candidate.section_path else candidate.document_id
            lines.append(f"[{position}]{mark} {where}: {_clip(candidate.body, limit)}")
    elif result.refused_by == "retrieval":
        lines.append("The cut-off rule refused before the student was asked.")
    answers = [call for call in result.calls if call.step.startswith("answer")]
    if answers:
        lines.append(f"Student's reply: {_clip(answers[-1].output, 700)}")
    lines.append(f"Final answer after code: {_clip(result.answer, 500)}")
    return "\n".join(lines)


# --- the prompt -----------------------------------------------------------------------------------

SYSTEM = f"""You are {TEACHER_NAME}, coaching a small local language model (Qwen2.5-3B-Instruct, 4-bit, 8,192-token \
context) that answers questions over two AWS guides: the Amazon Bedrock User Guide and the Amazon Bedrock AgentCore \
Developer Guide (about 15 million characters, about 20,000 chunks). You cannot change the student's weights. You \
change its PLAYBOOK: what it is told and shown. After each proposal, code runs the student on held-out validation \
questions that you never see and keeps your playbook only if strictly more of them are answered correctly. \
Otherwise the proposal is discarded. About two thirds of the validation questions are practice questions like the \
ones you are shown; the rest are hand-written questions of the base evaluation's dev split, with a larger share of \
unanswerable questions.

How an answer is scored, by code and without a judge:
- An answerable question is correct only if the final answer (a) contains the expected fact (regular expressions), \
(b) cites at least one excerpt that contains the gold evidence quote (every quote for a multi_section question), \
and (c) passes the format checks: at least one citation like [2], only numbers of excerpts that were shown.
- An unanswerable question is correct only if the final answer is exactly the sentence "Not in the documents."
- Kinds: exact_term (names an identifier), paraphrase (uses none of the passage's distinctive words; retrieval is \
weakest here), multi_section (needs two passages from different sections), cross_lingual (Spanish question, English \
guides, Spanish answer), unanswerable (outside the guides, or a near miss that sounds like them).

The pipeline and what you control:
1. Search steps. Each is one extra call to the student and costs one to two seconds. Code parses the reply.
   - rewrite: the student writes ONE search query in the guides' vocabulary.
   - rerank_with_rewrite (needs rewrite on): the reranker reads every candidate against the rewritten query as \
well as against the original question, and a candidate keeps the higher of its two scores. It doubles the \
reranker's time. It is for the failure type "evidence among the candidates but below the top K": the passage was \
found, but in the user's wording the reranker did not recognise it.
   - multi_query: the student writes three different queries (Q1, Q2, Q3). With hypothetical_passage on, it also \
writes one or two sentences that the guide might contain, which are searched by embedding only.
   - decompose: the student replies ONE, or two part queries (A, B). Each part is searched on its own and the best \
excerpts of each part are guaranteed a place in the prompt.
   - second_try: only when the first pass ends in a refusal. The student writes one different query, the new \
candidates are merged, and the question is answered again if the excerpts changed.
   The original question is always searched as well. All of its candidates are kept and every further query adds \
its 30 best new ones, so a search step can add the evidence to the candidates and cannot remove it. A cross-encoder \
reranker then orders all candidates against the ORIGINAL question, and the top K become the numbered excerpts.
   Vocabulary notes ("what people say -> what the guides say") are shown to the student in rewrite, multi_query and \
second_try.
2. The answer step.
   - answer instructions (the system prompt) and a one-line reminder that ends the user message. The student \
follows what it read last.
   - quote_first: the student replies "Quote: <a sentence copied from an excerpt>" and then "Answer: ...". Code \
finds the excerpt that contains the quoted sentence and sets the citation itself, replacing any number the student \
wrote. Code appends the exact description of this format after your instructions, so do not describe another one.
   - cite_by_reranker: code sets the citations after the student has answered. For each sentence of the answer \
the reranker reads every excerpt against the question plus that sentence, and the sentence gets the number of the \
excerpt that scores highest, and of the runner-up when it is nearly as high. This replaces whatever numbers the \
student wrote (and the citation from a quote). It costs no call to the student and about a second of reranker \
time. It is for the failure type "fact right, citation does not cover the evidence".
   - verify: a second pass in which the student checks its answer against the excerpt it cites (YES or NO) and \
answers again after a NO.
   - worked examples: a bank. For each question the k examples with the most similar question are shown as earlier \
turns of the conversation (user: excerpts and question; assistant: the ideal reply). You write an example as: a \
question; one to three SHORT excerpts (two or three sentences each); the quotes, copied word for word from those \
excerpts; the answer, citing the number of the excerpt each quote is in. A refusal example has the answer \
"Not in the documents." and no quotes. Useful examples for this student: a distractor excerpt beside the right one; \
a Spanish question over English excerpts with a Spanish answer; a refusal where the excerpts are on the topic but \
lack the detail asked for; an answer that needs two excerpts and gives two quotes.
3. Fixed by code and not editable: the retrieval settings, the reply formats, the refusal sentence.

Bounds, in the student's tokens. An edit that breaks one is dropped:
- answer instructions at most {ANSWER_INSTRUCTION_TOKENS} tokens; the reminder at most {REMINDER_TOKENS} tokens and \
one line; instructions of a step at most {STEP_INSTRUCTION_TOKENS} tokens;
- at most {VOCABULARY_NOTES} vocabulary notes, {VOCABULARY_TOKENS} tokens together;
- at most {EXAMPLE_BANK} examples in the bank, each at most {EXAMPLE_TOKENS} tokens in all, and at most \
{EXAMPLES_PER_QUESTION} shown per question.

How to coach this student:
- It is small. Short, concrete, imperative wording works. Long rule lists do not. An instruction edit REPLACES the \
text of its target, so return the complete new wording.
- A candidate is accepted or rejected as a whole, so each round has ONE SCOPE, named in the user message. Edit \
only what is in the scope; code drops every edit outside it. If nothing in the scope would help, return no edits.
- A rejected candidate is gone and the playbook is as it was before. Read what validation said about it under \
EARLIER ROUNDS: which kinds improved, which got worse, and how the failure types moved. Keep what helped and drop \
or soften what hurt, instead of repeating the same candidate.
- Refusals cut both ways. Most questions are answerable, so wording that makes the student refuse more readily \
wins the few unanswerable questions and loses many more answerable ones. The base build measured this on its dev \
split: with the refusal rule repeated in the reminder line, this student refused questions it could answer.
- Every search step makes every question slower. Switch on what the failures call for.
- Vocabulary notes are general mappings from users' words to the guides' terms, learned from the failures you are \
shown. They are not answers to particular questions.
- You see failures from the teach split. Worked examples must transfer: write fresh short excerpts in the style of \
the guides instead of copying a teach question with its passage.

Return your edits in the schema. Every edit carries a one-line reason. `diagnosis` is two to four sentences: what \
the failures show and what this round changes. Leave a list empty and `examples_per_question` null to keep that \
part as it is. Worked examples are shown only while `examples_per_question` is at least 1, and it is 0 in the base \
playbook, so set it when you add the first examples. A step's wording is used only while its switch is on."""


def _kind_shift(before: dict[str, Any], after: dict[str, Any]) -> str:
    kinds = [kind for kind in KINDS if kind in before.get("by_kind", {})]
    return ", ".join(f"{kind} {before['by_kind'][kind]} -> {after['by_kind'].get(kind, 0)}" for kind in kinds)


def history_lines(rounds: Sequence[dict[str, Any]]) -> list[str]:
    """One entry per earlier round: what was proposed, what validation said, and how the failures moved.

    Numbers only. The teacher learns from a rejection which kinds of question got better
    and which got worse, without seeing a validation question.
    """
    lines = []
    for entry in rounds:
        if entry["kind"] == "note":
            lines.append(f"- note from the harness: {entry['text']}")
            continue
        before, after = entry["validation_before"], entry.get("validation_after")
        if entry["kind"] == "settings":
            what = f"the harness proposed retrieval settings: {entry['proposed']}"
        else:
            what = entry.get("diagnosis", "") + " Edits: " + "; ".join(entry.get("edit_summary", []))
        if entry["status"] not in ("accepted", "rejected") or after is None:
            lines.append(f"- round {entry['round']}: {entry['status']}. {entry.get('detail', '')}")
            continue
        verdict = f"ACCEPTED as {entry['version']}" if entry["status"] == "accepted" else "REJECTED"
        scope = f" [scope: {entry['scope']}]" if entry.get("scope") else ""
        moved = f"validation {before['correct']} -> {after['correct']}"
        lines.append(f"- round {entry['round']}{scope}: {verdict} ({moved}). {what}")
        if after.get("by_kind") and before.get("by_kind"):
            lines.append(f"  Correct by kind, before -> after: {_kind_shift(before, after)}.")
        if after.get("failure_types"):
            listed = "; ".join(f"{name}: {count}" for name, count in after["failure_types"].items())
            lines.append(f"  Failure types on validation with that candidate: {listed}.")
    return lines


def coach_prompt(
    round_number: int,
    current: Playbook,
    validation: Sequence[Ran],
    batch: Sequence[Ran],
    shown: Sequence[tuple[Ran, PracticeItem]],
    rounds: Sequence[dict[str, Any]],
    scope: str | None = None,
) -> str:
    correct = sum(1 for one in validation if one.outcome.correct)
    calls = sum(one.result.student_calls for one in validation) / max(len(validation), 1)
    parts = [f"ROUND {round_number}"]
    if scope is not None:
        parts.append(f"THIS ROUND'S SCOPE: {scope}. You may change only {SCOPES[scope]}")
    parts += [
        f"CURRENT PLAYBOOK ({current.version}):\n{playbooks.dump(current)}",
        "VALIDATION with the current playbook (held out, numbers only: practice validation questions and the "
        "hand-written dev questions of the base evaluation): "
        f"{correct}/{len(validation)} correct = {correct / max(len(validation), 1):.1%}. "
        f"By kind: {kind_line(validation)}. "
        f"Student calls per question: {calls:.2f}.\n"
        "Failure types on validation: "
        + "; ".join(f"{name}: {count}" for name, count in failure_counts(validation).items()),
    ]
    history = history_lines(rounds)
    if history:
        parts.append("EARLIER ROUNDS:\n" + "\n".join(history))
    batch_correct = sum(1 for one in batch if one.outcome.correct)
    parts.append(
        f"THIS ROUND'S TEACH BATCH: {len(batch)} questions, {batch_correct} correct. By kind: {kind_line(batch)}.\n"
        "Failure types in the batch: " + "; ".join(f"{name}: {count}" for name, count in failure_counts(batch).items())
    )
    parts.append(
        f"FAILURES (a sample of {len(shown)}):\n\n"
        + "\n\n".join(render_failure(number, one, item) for number, (one, item) in enumerate(shown, start=1))
    )
    return "\n\n".join(parts)


# --- one scope per round -----------------------------------------------------------------------------

ANSWER_SWITCHES = ("quote_first", "cite_by_reranker", "verify")
SEARCH_SWITCHES = ("rewrite", "rerank_with_rewrite", "multi_query", "hypothetical_passage", "decompose", "second_try")
SEARCH_WORDING = ("rewrite", "multi_query", "decompose", "second_try")
ANSWER_WORDING = ("answer", "answer_reminder", "verify")

SCOPES = {
    "answer": "the switches quote_first, cite_by_reranker and verify, the answer instructions, the reminder line "
    "and the wording of verify. No examples, no search steps.",
    "search": "ONE of the switches rewrite, rerank_with_rewrite, multi_query, hypothetical_passage, decompose and "
    "second_try (code keeps the first switch you list and drops the others), the wording of the search steps, and "
    "the vocabulary notes.",
    "worked examples": "worked examples to add or remove, and examples_per_question.",
}
# The scope of a round is ROTATION[number of coaching rounds so far % len(ROTATION)]. Search comes up
# every second round, because most of the distance to the target is evidence that never reaches the prompt.
ROTATION = ("answer", "search", "answer", "search", "worked examples")


def scope_of(coached: int) -> str:
    return ROTATION[coached % len(ROTATION)]


def restrict(edits: PlaybookEdits, scope: str) -> tuple[PlaybookEdits, list[str]]:
    """The edits that are inside the round's scope, and a line for every edit that was outside it."""
    if scope not in SCOPES:
        raise KeyError(scope)
    outside: list[str] = []

    def keep(allowed: bool, what: str) -> bool:
        if not allowed:
            outside.append(f"{what}: outside this round's scope ({scope})")
        return allowed

    switches_in = {"answer": ANSWER_SWITCHES, "search": SEARCH_SWITCHES}.get(scope, ())
    wording_in = {"answer": ANSWER_WORDING, "search": SEARCH_WORDING}.get(scope, ())
    examples = scope == "worked examples"
    vocabulary = scope == "search"
    per_question = edits.examples_per_question
    if per_question is not None and not keep(examples, f"examples per question = {per_question}"):
        per_question = None
    switches = [e for e in edits.switches if keep(e.name in switches_in, f"switch {e.name}")]
    if scope == "search" and len(switches) > 1:
        # One search switch per round: the gate returns one number, and two switches make one candidate.
        outside.extend(
            f"switch {e.name}: a search round changes one switch, the first one listed" for e in switches[1:]
        )
        switches = switches[:1]
    kept = PlaybookEdits(
        diagnosis=edits.diagnosis,
        switches=switches,
        instructions=[e for e in edits.instructions if keep(e.target in wording_in, f"wording for {e.target}")],
        examples_per_question=per_question,
        add_examples=[e for e in edits.add_examples if keep(examples, f"add example {e.id}")],
        remove_examples=[e for e in edits.remove_examples if keep(examples, f"remove example {e.key}")],
        add_vocabulary=[e for e in edits.add_vocabulary if keep(vocabulary, f"vocabulary note {e.user_says!r}")],
        remove_vocabulary=[e for e in edits.remove_vocabulary if keep(vocabulary, f"remove vocabulary {e.key!r}")],
    )
    return kept, outside


def edit_summary(edits: PlaybookEdits) -> list[str]:
    lines = [f"{switch.name} {'on' if switch.on else 'off'} ({switch.reason})" for switch in edits.switches]
    lines += [f"new wording for {edit.target} ({edit.reason})" for edit in edits.instructions]
    if edits.examples_per_question is not None:
        lines.append(f"examples per question = {edits.examples_per_question}")
    lines += [f"add example {example.id} ({example.reason})" for example in edits.add_examples]
    lines += [f"remove example {removal.key} ({removal.reason})" for removal in edits.remove_examples]
    lines += [f"vocabulary: {note.user_says} -> {note.guide_says} ({note.reason})" for note in edits.add_vocabulary]
    lines += [f"remove vocabulary {removal.key} ({removal.reason})" for removal in edits.remove_vocabulary]
    return lines


# --- rounds ------------------------------------------------------------------------------------------


def read_rounds(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def numbered(rounds: Sequence[dict[str, Any]]) -> int:
    """How many rounds the log holds. Notes from the harness are entries too, but not rounds."""
    return sum(1 for entry in rounds if entry["kind"] != "note")


def append_note(path: Path, text: str) -> None:
    """A dated remark in the round log, for a change to the harness itself between two rounds.

    The teacher reads it with the history of earlier rounds, and the report prints it.
    """
    append_round(path, {"kind": "note", "at": _now(), "text": " ".join(text.split())})


def append_round(path: Path, entry: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def validation_questions(items: Sequence[PracticeItem], extra: Sequence[Question] = ()) -> list[Question]:
    """The questions of the gate: the practice validation half, then the base dev split."""
    return [*(item.as_question() for item in items if item.split == "validation"), *extra]


def validation_block(ran: Sequence[Ran]) -> dict[str, Any]:
    summary = summarize([one.outcome for one in ran])
    practice = [one for one in ran if one.question.split == "validation"]
    dev = [one for one in ran if one.question.split != "validation"]
    return {
        "correct": summary["accuracy"]["count"],
        "questions": summary["accuracy"]["n"],
        "accuracy": summary["accuracy"]["share"],
        "practice": {"correct": sum(1 for one in practice if one.outcome.correct), "questions": len(practice)},
        "dev": {"correct": sum(1 for one in dev if one.outcome.correct), "questions": len(dev)},
        "by_kind": {kind: block["accuracy"]["count"] for kind, block in summary["by_kind"].items()},
        "by_kind_questions": {kind: block["accuracy"]["n"] for kind, block in summary["by_kind"].items()},
        "evidence_in_front": summary["ceilings"]["evidence_in_front"]["count"],
        "student_calls_per_question": round(sum(one.result.student_calls for one in ran) / max(len(ran), 1), 2),
        "failure_types": failure_counts(ran),
    }


def _now() -> str:
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def gate(
    harness: Harness,
    evaluate: Evaluate,
    validation_questions: Sequence[Question],
    current: Playbook,
    current_ran: list[Ran],
    candidate: Playbook,
    entry: dict[str, Any],
    count: CountTokens | None,
) -> tuple[Playbook, list[Ran]]:
    """Run the candidate on the validation questions; keep it only if it answers strictly more of them correctly."""
    candidate_ran = evaluate(candidate, validation_questions)
    before = [one.outcome for one in current_ran]
    after = [one.outcome for one in candidate_ran]
    accepted = accepts(before, after)
    entry["validation_after"] = validation_block(candidate_ran)
    entry["paired"] = paired(before, after)
    entry["status"] = "accepted" if accepted else "rejected"
    if accepted:
        playbooks.validate(candidate, count)
        playbooks.save(candidate, harness.playbook_dir)
        entry["version"] = candidate.version
        return candidate, candidate_ran
    harness.rejected_dir.mkdir(parents=True, exist_ok=True)
    (harness.rejected_dir / f"round{entry['round']:02d}.yaml").write_text(playbooks.dump(candidate), encoding="utf-8")
    return current, current_ran


def run_rounds(
    harness: Harness,
    evaluate: Evaluate,
    items: Sequence[PracticeItem],
    count: CountTokens,
    config: LoopConfig,
    say: Callable[[str], None] = print,
    extra_validation: Sequence[Question] = (),
) -> str:
    """Coaching rounds until a stop condition. Returns the reason for stopping."""
    by_id = {item.id: item for item in items}
    teach = [item.as_question() for item in items if item.split == "teach"]
    validation = validation_questions(items, extra_validation)
    random.Random(config.seed).shuffle(teach)
    current = playbooks.latest(harness.playbook_dir)
    current_ran = evaluate(current, validation)
    rounds = read_rounds(harness.rounds_path)
    coached = sum(1 for entry in rounds if entry["kind"] == "coach")
    while True:
        accuracy = sum(1 for one in current_ran if one.outcome.correct) / max(len(validation), 1)
        say(f"teach: {current.version} validation accuracy {accuracy:.3f} after {coached} coaching round(s)")
        if accuracy >= config.target:
            return f"target reached: validation accuracy {accuracy:.3f} >= {config.target}"
        if coached >= config.max_rounds:
            return f"round limit reached: {config.max_rounds} coaching rounds"
        round_number = numbered(rounds) + 1
        start = (coached * config.batch_size) % max(len(teach), 1)
        batch_questions = (teach + teach)[start : start + config.batch_size]
        batch = evaluate(current, batch_questions)
        failures = sample_failures(batch, config.max_failures, config.seed + round_number)
        shown = [(one, by_id[one.question.id]) for one in failures]
        scope = scope_of(coached) if config.scoped else None
        entry: dict[str, Any] = {
            "round": round_number,
            "kind": "coach",
            "scope": scope,
            "at": _now(),
            "from_version": current.version,
            "batch": {
                "questions": len(batch),
                "correct": sum(1 for one in batch if one.outcome.correct),
                "failure_types": failure_counts(batch),
                "failures_shown": [one.question.id for one in failures],
            },
            "validation_before": validation_block(current_ran),
        }
        request = TeacherRequest(
            purpose="coach",
            system=SYSTEM,
            user=coach_prompt(round_number, current, current_ran, batch, shown, rounds, scope),
            schema=PlaybookEdits,
            max_tokens=config.max_tokens,
            effort=config.effort,
        )
        spent_before = harness.teacher.guard.spent()
        try:
            edits = harness.teacher.ask(request, PlaybookEdits)
        except BudgetExceededError as error:
            return f"budget: {error}"
        except TeacherError as error:
            entry.update({"status": "failed", "detail": str(error), "teacher_cost_usd": _spent(harness, spent_before)})
            append_round(harness.rounds_path, entry)
            rounds.append(entry)
            coached += 1
            continue
        entry["teacher_cost_usd"] = _spent(harness, spent_before)
        outside: list[str] = []
        if scope is not None:
            edits, outside = restrict(edits, scope)
        entry["diagnosis"] = edits.diagnosis
        entry["edits"] = edits.model_dump()
        entry["edit_summary"] = edit_summary(edits)
        candidate, dropped = playbooks.apply_edits(current, edits, playbooks.next_version(harness.playbook_dir), count)
        entry["edits_dropped"] = [*outside, *dropped]
        if replace(candidate, version=current.version, parent=current.parent, note=current.note) == current:
            entry.update({"status": "rejected", "detail": "the edits change nothing in the playbook"})
            entry["validation_after"] = entry["validation_before"]
        else:
            current, current_ran = gate(harness, evaluate, validation, current, current_ran, candidate, entry, count)
        append_round(harness.rounds_path, entry)
        rounds.append(entry)
        coached += 1
        after = entry["validation_after"]["correct"]
        say(
            f"teach: round {round_number} {entry['status']}: validation {entry['validation_before']['correct']} -> "
            f"{after} of {len(validation)}; teacher cost {entry['teacher_cost_usd']:.4f} USD; "
            f"ledger {harness.teacher.guard.spent():.4f} USD"
        )


def _spent(harness: Harness, before: float) -> float:
    return round(harness.teacher.guard.spent() - before, 6)


def settings_round(
    harness: Harness,
    evaluate: Evaluate,
    items: Sequence[PracticeItem],
    chosen: RetrievalSettings,
    count: CountTokens | None,
    say: Callable[[str], None] = print,
    extra_validation: Sequence[Question] = (),
) -> None:
    """Put the re-chosen retrieval settings through the same gate as every other change."""
    validation = validation_questions(items, extra_validation)
    current = playbooks.latest(harness.playbook_dir)
    rounds = read_rounds(harness.rounds_path)
    current_ran = evaluate(current, validation)
    entry: dict[str, Any] = {
        "round": numbered(rounds) + 1,
        "kind": "settings",
        "at": _now(),
        "from_version": current.version,
        "proposed": chosen.label(),
        "validation_before": validation_block(current_ran),
        "teacher_cost_usd": 0.0,
    }
    if chosen == current.retrieval:
        entry.update({"status": "rejected", "detail": "the chosen settings are the current ones"})
        entry["validation_after"] = entry["validation_before"]
    else:
        candidate = replace(
            current,
            version=playbooks.next_version(harness.playbook_dir),
            parent=current.version,
            note=f"Retrieval settings chosen again on practice validation and the dev split: {chosen.label()}.",
            retrieval=chosen,
        )
        gate(harness, evaluate, validation, current, current_ran, candidate, entry, count)
    append_round(harness.rounds_path, entry)
    say(
        f"teach: settings round {entry['status']}: validation {entry['validation_before']['correct']} -> "
        f"{entry['validation_after']['correct']} of {len(validation)}"
    )


def recheck_excerpts(
    harness: Harness,
    evaluate: Evaluate,
    items: Sequence[PracticeItem],
    counts: Sequence[int],
    count: CountTokens | None,
    say: Callable[[str], None] = print,
    extra_validation: Sequence[Question] = (),
) -> None:
    """After coaching: try the other numbers of excerpts with the final playbook, each through the gate.

    K was chosen with the base answer prompt. A student that has learned to quote the
    sentence it answers from may use more excerpts than it could before.
    """
    for final_k in counts:
        current = playbooks.latest(harness.playbook_dir)
        if final_k == current.retrieval.final_k or final_k > current.retrieval.candidates:
            continue
        proposed = replace(current.retrieval, final_k=final_k)
        settings_round(harness, evaluate, items, proposed, count, say, extra_validation)


def main() -> None:
    from ragbench.config import load_settings
    from ragbench.evalcore import load_eval_set
    from ragbench.models import LlamaAnswerModel
    from ragbench.parse import corpus_documents, load_document
    from ragbench.teach.harness import make_teacher
    from ragbench.teach.practice import load_items, locate_gold
    from ragbench.teach.runner import open_deps
    from ragbench.teach.settings import EXCERPT_COUNTS, choose_settings, evaluator

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--teacher", default="claude", choices=["claude", "scripted"])
    parser.add_argument("--rounds", type=int, default=LoopConfig.max_rounds, help="limit on coaching rounds in total")
    parser.add_argument("--batch", type=int, default=LoopConfig.batch_size, help="teach questions per round")
    parser.add_argument("--effort", default=LoopConfig.effort)
    parser.add_argument(
        "--limit", type=int, help="use only the first N teach, validation and dev questions (rehearsal)"
    )
    parser.add_argument("--settings-only", action="store_true", help="stop after the settings stage")
    parser.add_argument("--no-recheck", action="store_true", help="skip the check of K after the last round")
    parser.add_argument("--note", help="write a remark about a change to the harness into the round log first")
    arguments = parser.parse_args()

    settings = load_settings()
    harness = make_teacher(arguments.teacher, run="teach")
    if not harness.practice_path.exists():
        raise SystemExit(f"{harness.practice_path} is missing. Run `make teach-practice` first.")
    if (harness.results_dir / "test_final.json").exists():
        raise SystemExit("the final test run is recorded: teaching has ended and the playbook is frozen")
    items = load_items(harness.practice_path)
    evalset = load_eval_set(settings)
    dev = evalset.split("dev")
    if arguments.limit:
        teach_items = [item for item in items if item.split == "teach"][: arguments.limit]
        validation_items = [item for item in items if item.split == "validation"][: arguments.limit]
        items = [*teach_items, *validation_items]
        dev = dev[: arguments.limit]
    texts = {document.id: load_document(settings, document).text for document in corpus_documents(settings)}
    gold = {**locate_gold(items, texts), **{question.id: evalset.gold[question.id] for question in dev}}
    count = LlamaAnswerModel(settings.chat_url).count
    config = LoopConfig(max_rounds=arguments.rounds, batch_size=arguments.batch, effort=arguments.effort)
    if arguments.note:
        append_note(harness.rounds_path, arguments.note)
    with open_deps(settings, use_cache=True) as deps:
        evaluate = evaluator(deps, gold)
        if not playbooks.versions(harness.playbook_dir):
            playbooks.save(base_playbook(deps.tuned), harness.playbook_dir)
        if not harness.settings_path.exists():
            base = playbooks.load(BASE_VERSION, harness.playbook_dir)
            chosen, log = choose_settings(deps, base, validation_questions(items, dev), gold, evaluate)
            harness.results_dir.mkdir(parents=True, exist_ok=True)
            harness.settings_path.write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
            settings_round(harness, evaluate, items, chosen, count, extra_validation=dev)
        if arguments.settings_only:
            print("teach: settings stage done")
            return
        reason = run_rounds(harness, evaluate, items, count, config, extra_validation=dev)
        if not arguments.no_recheck and not reason.startswith("target reached"):
            recheck_excerpts(harness, evaluate, items, EXCERPT_COUNTS, count, extra_validation=dev)
    final = playbooks.latest(harness.playbook_dir)
    stop = {
        "at": _now(),
        "reason": reason,
        "final_version": final.version,
        "ledger_usd": round(harness.teacher.guard.spent(), 6),
    }
    (harness.results_dir / "stopped.json").write_text(json.dumps(stop, indent=2) + "\n", encoding="utf-8")
    print(f"teach: stopped ({reason}). Final playbook {final.version}. Ledger total {stop['ledger_usd']:.4f} USD.")


if __name__ == "__main__":
    main()
