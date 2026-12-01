"""The playbook: everything the student is told and shown, as one plain file per version.

    teach/playbooks/v000.yaml   the base system written down as a playbook: nothing switched on
    teach/playbooks/v001.yaml   the first accepted change
    ...

A playbook holds the retrieval settings, the answer instructions, the answer procedure,
a bank of worked examples, the search steps with their wording, and vocabulary notes.
Code owns the formats the student has to reply in (student.py); the playbook owns the
wording around them, and that wording is bounded, because the student has a context of
8,192 tokens and has to read the excerpts as well:

    answer instructions            at most 400 tokens
    the reminder line              at most  60 tokens
    instructions of a search step  at most 200 tokens each
    vocabulary notes               at most  30 notes and 600 tokens together
    worked examples                at most  40 in the bank, 320 tokens each, 3 per question

Tokens are the answer model's own tokens. `apply_edits` drops any edit of the teacher that
would break a bound, and `validate` refuses a playbook that breaks one.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

from ragbench.answer import REFUSAL, cited_numbers, is_refusal
from ragbench.config import ROOT
from ragbench.teach.schemas import PlaybookEdits

PLAYBOOK_DIR = ROOT / "teach" / "playbooks"
BASE_VERSION = "v000"

ANSWER_INSTRUCTION_TOKENS = 400
REMINDER_TOKENS = 60
STEP_INSTRUCTION_TOKENS = 200
VOCABULARY_NOTES = 30
VOCABULARY_TOKENS = 600
EXAMPLE_BANK = 40
EXAMPLE_TOKENS = 320
EXAMPLES_PER_QUESTION = 3

SEARCH_STEPS = ("rewrite", "multi_query", "decompose", "second_try")

CountTokens = Callable[[str], int]


class PlaybookError(ValueError):
    pass


@dataclass(frozen=True)
class RetrievalSettings:
    chunking: str = "section"
    search: str = "hybrid"
    exact: bool = False  # True: exact scan; False: the HNSW index with ef_search
    ef_search: int = 100
    candidates: int = 50
    final_k: int = 5
    rrf_k: int = 10
    use_cutoff: bool = True
    cutoff: float | None = None  # on the best reranker score; None with use_cutoff means "no rule"

    def label(self) -> str:
        path = "exact scan" if self.exact else f"HNSW ef_search={self.ef_search}"
        rule = f"cut-off {self.cutoff:.4f}" if self.use_cutoff and self.cutoff is not None else "no cut-off"
        return f"{self.chunking}, {self.search}, rerank, {path}, N={self.candidates}, K={self.final_k}, {rule}"


@dataclass(frozen=True)
class Step:
    enabled: bool = False
    instructions: str = ""  # empty: the default wording in student.py


@dataclass(frozen=True)
class Example:
    id: str
    question: str
    excerpts: tuple[str, ...]
    quotes: tuple[str, ...]  # sentences copied from the excerpts; empty for a refusal
    answer: str  # with citation markers that point at the excerpts above, or the refusal sentence


@dataclass(frozen=True)
class VocabularyNote:
    user_says: str
    guide_says: str


@dataclass(frozen=True)
class Playbook:
    version: str
    parent: str | None = None
    note: str = ""
    retrieval: RetrievalSettings = field(default_factory=RetrievalSettings)
    answer_instructions: str = ""  # empty: the base system prompt in answer.py
    answer_reminder: str = ""  # empty: the default last line for the procedure
    quote_first: bool = False
    cite_by_reranker: bool = False  # code sets each sentence's citation with the reranker
    verify: Step = field(default_factory=Step)
    examples_per_question: int = 0
    rewrite: Step = field(default_factory=Step)
    rerank_with_rewrite: bool = False  # the reranker also reads the candidates against the rewritten query
    multi_query: Step = field(default_factory=Step)
    hypothetical_passage: bool = False
    decompose: Step = field(default_factory=Step)
    second_try: Step = field(default_factory=Step)
    vocabulary: tuple[VocabularyNote, ...] = ()
    examples: tuple[Example, ...] = ()

    def step(self, name: str) -> Step:
        if name not in (*SEARCH_STEPS, "verify"):
            raise KeyError(name)
        step: Step = getattr(self, name)
        return step

    @property
    def search_steps_on(self) -> list[str]:
        names = []
        for name in SEARCH_STEPS:
            if self.step(name).enabled:
                names.append(name)
                if name == "rewrite" and self.rerank_with_rewrite:
                    names.append("rerank_with_rewrite")
        return names

    @property
    def teaches_answer(self) -> bool:
        return bool(
            self.answer_instructions
            or self.answer_reminder
            or self.quote_first
            or self.cite_by_reranker
            or self.verify.enabled
            or (self.examples_per_question and self.examples)
        )


# --- bounds ------------------------------------------------------------------------------


def word_tokens(text: str) -> int:
    """A tokenizer stand-in for tests: four tokens for every three words, rounded up."""
    return (len(text.split()) * 4 + 2) // 3


def example_text(example: Example) -> str:
    return "\n".join([example.question, *example.excerpts, *example.quotes, example.answer])


def vocabulary_text(notes: Sequence[VocabularyNote]) -> str:
    return "\n".join(f"{note.user_says} -> {note.guide_says}" for note in notes)


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def example_problem(example: Example, count: CountTokens | None) -> str | None:
    """Why a worked example cannot go into the bank, or None when it can."""
    if not example.id or not example.question.strip() or not example.excerpts:
        return "an example needs an id, a question and at least one excerpt"
    if count is not None and count(example_text(example)) > EXAMPLE_TOKENS:
        return f"longer than {EXAMPLE_TOKENS} tokens"
    cited = cited_numbers(example.answer)
    if is_refusal(example.answer):
        if example.quotes or cited:
            return "a refusal example has no quote and no citation"
        return None
    if not example.quotes:
        return "an answer example needs the sentence it rests on"
    if not cited or any(n < 1 or n > len(example.excerpts) for n in cited):
        return "the answer must cite the example's own excerpts by number"
    for quote in example.quotes:
        holders = [n for n, text in enumerate(example.excerpts, start=1) if _squash(quote) in _squash(text)]
        if not holders:
            return "a quote is not found word for word in the example's excerpts"
        if not set(holders) & set(cited):
            return "the answer does not cite the excerpt its quote comes from"
    return None


def problems(playbook: Playbook, count: CountTokens | None) -> list[str]:
    """Everything wrong with a playbook. Without a token counter the length bounds are not checked."""
    found: list[str] = []
    if not re.fullmatch(r"v\d{3}", playbook.version):
        found.append("the version must look like v007")
    if count is not None:
        if count(playbook.answer_instructions) > ANSWER_INSTRUCTION_TOKENS:
            found.append(f"answer instructions are longer than {ANSWER_INSTRUCTION_TOKENS} tokens")
        if count(playbook.answer_reminder) > REMINDER_TOKENS:
            found.append(f"the reminder is longer than {REMINDER_TOKENS} tokens")
        for name in (*SEARCH_STEPS, "verify"):
            if count(playbook.step(name).instructions) > STEP_INSTRUCTION_TOKENS:
                found.append(f"instructions of {name} are longer than {STEP_INSTRUCTION_TOKENS} tokens")
        if count(vocabulary_text(playbook.vocabulary)) > VOCABULARY_TOKENS:
            found.append(f"vocabulary notes are longer than {VOCABULARY_TOKENS} tokens together")
    if len(playbook.vocabulary) > VOCABULARY_NOTES:
        found.append(f"more than {VOCABULARY_NOTES} vocabulary notes")
    if len(playbook.examples) > EXAMPLE_BANK:
        found.append(f"more than {EXAMPLE_BANK} worked examples")
    if not 0 <= playbook.examples_per_question <= EXAMPLES_PER_QUESTION:
        found.append(f"examples per question must be between 0 and {EXAMPLES_PER_QUESTION}")
    if len({example.id for example in playbook.examples}) != len(playbook.examples):
        found.append("two worked examples share an id")
    for example in playbook.examples:
        problem = example_problem(example, count)
        if problem is not None:
            found.append(f"example {example.id}: {problem}")
    settings = playbook.retrieval
    if settings.chunking not in ("section", "page_window") or settings.search not in ("dense", "hybrid", "keyword"):
        found.append("unknown chunking or search mode")
    if not 1 <= settings.final_k <= settings.candidates <= 200:
        found.append("need 1 <= K <= N <= 200")
    return found


def validate(playbook: Playbook, count: CountTokens | None) -> None:
    found = problems(playbook, count)
    if found:
        raise PlaybookError(f"playbook {playbook.version}: " + "; ".join(found))


# --- files -------------------------------------------------------------------------------


class _Dumper(yaml.SafeDumper):
    pass


def _represent_str(dumper: yaml.SafeDumper, value: str) -> yaml.ScalarNode:
    style = "|" if "\n" in value else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", value, style=style)


_Dumper.add_representer(str, _represent_str)


def _step_dict(step: Step) -> dict[str, Any]:
    return {"enabled": step.enabled, "instructions": step.instructions}


def to_dict(playbook: Playbook) -> dict[str, Any]:
    settings = playbook.retrieval
    return {
        "version": playbook.version,
        "parent": playbook.parent,
        "note": playbook.note,
        "retrieval": {
            "chunking": settings.chunking,
            "search": settings.search,
            "access_path": "exact" if settings.exact else "hnsw",
            "ef_search": settings.ef_search,
            "candidates": settings.candidates,
            "final_k": settings.final_k,
            "rrf_k": settings.rrf_k,
            "use_cutoff": settings.use_cutoff,
            "cutoff": settings.cutoff,
        },
        "answer": {
            "instructions": playbook.answer_instructions,
            "reminder": playbook.answer_reminder,
            "quote_first": playbook.quote_first,
            "cite_by_reranker": playbook.cite_by_reranker,
            "verify": _step_dict(playbook.verify),
            "examples_per_question": playbook.examples_per_question,
        },
        "search": {
            "rewrite": {**_step_dict(playbook.rewrite), "also_rerank_with_it": playbook.rerank_with_rewrite},
            "multi_query": {**_step_dict(playbook.multi_query), "hypothetical_passage": playbook.hypothetical_passage},
            "decompose": _step_dict(playbook.decompose),
            "second_try": _step_dict(playbook.second_try),
        },
        "vocabulary": [{"user_says": note.user_says, "guide_says": note.guide_says} for note in playbook.vocabulary],
        "examples": [
            {
                "id": example.id,
                "question": example.question,
                "excerpts": list(example.excerpts),
                "quotes": list(example.quotes),
                "answer": example.answer,
            }
            for example in playbook.examples
        ],
    }


def _step(raw: dict[str, Any]) -> Step:
    return Step(enabled=bool(raw.get("enabled", False)), instructions=str(raw.get("instructions", "")))


def from_dict(raw: dict[str, Any]) -> Playbook:
    retrieval = raw.get("retrieval", {})
    answer = raw.get("answer", {})
    search = raw.get("search", {})
    cutoff = retrieval.get("cutoff")
    return Playbook(
        version=str(raw["version"]),
        parent=None if raw.get("parent") is None else str(raw["parent"]),
        note=str(raw.get("note", "")),
        retrieval=RetrievalSettings(
            chunking=str(retrieval.get("chunking", "section")),
            search=str(retrieval.get("search", "hybrid")),
            exact=str(retrieval.get("access_path", "hnsw")) == "exact",
            ef_search=int(retrieval.get("ef_search", 100)),
            candidates=int(retrieval.get("candidates", 50)),
            final_k=int(retrieval.get("final_k", 5)),
            rrf_k=int(retrieval.get("rrf_k", 10)),
            use_cutoff=bool(retrieval.get("use_cutoff", True)),
            cutoff=None if cutoff is None else float(cutoff),
        ),
        answer_instructions=str(answer.get("instructions", "")),
        answer_reminder=str(answer.get("reminder", "")),
        quote_first=bool(answer.get("quote_first", False)),
        cite_by_reranker=bool(answer.get("cite_by_reranker", False)),
        verify=_step(answer.get("verify", {})),
        examples_per_question=int(answer.get("examples_per_question", 0)),
        rewrite=_step(search.get("rewrite", {})),
        rerank_with_rewrite=bool(search.get("rewrite", {}).get("also_rerank_with_it", False)),
        multi_query=_step(search.get("multi_query", {})),
        hypothetical_passage=bool(search.get("multi_query", {}).get("hypothetical_passage", False)),
        decompose=_step(search.get("decompose", {})),
        second_try=_step(search.get("second_try", {})),
        vocabulary=tuple(
            VocabularyNote(user_says=str(note["user_says"]), guide_says=str(note["guide_says"]))
            for note in raw.get("vocabulary", [])
        ),
        examples=tuple(
            Example(
                id=str(example["id"]),
                question=str(example["question"]),
                excerpts=tuple(str(text) for text in example.get("excerpts", [])),
                quotes=tuple(str(text) for text in example.get("quotes", [])),
                answer=str(example["answer"]),
            )
            for example in raw.get("examples", [])
        ),
    )


def dump(playbook: Playbook) -> str:
    return yaml.dump(to_dict(playbook), Dumper=_Dumper, sort_keys=False, allow_unicode=True, width=110)


def save(playbook: Playbook, directory: Path = PLAYBOOK_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{playbook.version}.yaml"
    path.write_text(dump(playbook), encoding="utf-8")
    return path


def versions(directory: Path = PLAYBOOK_DIR) -> list[str]:
    """The versions on disk, oldest first. Only accepted playbooks are written there."""
    if not directory.exists():
        return []
    return sorted(path.stem for path in directory.glob("v[0-9][0-9][0-9].yaml"))


def load(version: str, directory: Path = PLAYBOOK_DIR, count: CountTokens | None = None) -> Playbook:
    """Read one version. Pass the answer model's token counter to check the length bounds as well;
    the coaching loop does, before a playbook is written."""
    if not re.fullmatch(r"v\d{3}", version):
        raise PlaybookError(f"not a playbook version: {version!r}")
    path = directory / f"{version}.yaml"
    if not path.is_file():
        raise PlaybookError(f"no playbook {version} in {directory}")
    playbook = from_dict(yaml.safe_load(path.read_text(encoding="utf-8")))
    if playbook.version != version:
        raise PlaybookError(f"{path.name} says it is {playbook.version}")
    validate(playbook, count)
    return playbook


def latest(directory: Path = PLAYBOOK_DIR, count: CountTokens | None = None) -> Playbook:
    found = versions(directory)
    if not found:
        raise PlaybookError(f"no playbook in {directory}")
    return load(found[-1], directory, count)


def next_version(directory: Path = PLAYBOOK_DIR) -> str:
    found = versions(directory)
    return f"v{(int(found[-1][1:]) + 1 if found else 0):03d}"


# --- the teacher's edits -------------------------------------------------------------------


def _clean_id(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40] or "example"


def apply_edits(
    playbook: Playbook, edits: PlaybookEdits, version: str, count: CountTokens
) -> tuple[Playbook, list[str]]:
    """The candidate playbook that the edits describe, and a line for every edit that was dropped.

    An edit that would break a bound, name something that is not there, or add an example
    that does not hold together is dropped; the rest still apply.
    """
    dropped: list[str] = []
    changes: dict[str, Any] = {}

    def current(name: str) -> Any:
        return changes.get(name, getattr(playbook, name))

    for switch in edits.switches:
        if switch.name in (*SEARCH_STEPS, "verify"):
            changes[switch.name] = replace(current(switch.name), enabled=switch.on)
        else:
            changes[switch.name] = switch.on

    for instruction in edits.instructions:
        text = instruction.text.strip()
        if instruction.target == "answer":
            limit, name = ANSWER_INSTRUCTION_TOKENS, "answer_instructions"
        elif instruction.target == "answer_reminder":
            limit, name = REMINDER_TOKENS, "answer_reminder"
        else:
            limit, name = STEP_INSTRUCTION_TOKENS, instruction.target
        if count(text) > limit:
            dropped.append(f"instructions for {instruction.target}: {count(text)} tokens, the bound is {limit}")
            continue
        if instruction.target == "answer_reminder" and "\n" in text:
            dropped.append("the reminder must be one line")
            continue
        changes[name] = text if name.startswith("answer_") else replace(current(name), instructions=text)

    if edits.examples_per_question is not None:
        if 0 <= edits.examples_per_question <= EXAMPLES_PER_QUESTION:
            changes["examples_per_question"] = edits.examples_per_question
        else:
            dropped.append(f"examples per question {edits.examples_per_question}: outside 0..{EXAMPLES_PER_QUESTION}")

    examples = list(playbook.examples)
    for removal in edits.remove_examples:
        if any(example.id == removal.key for example in examples):
            examples = [example for example in examples if example.id != removal.key]
        else:
            dropped.append(f"remove example {removal.key}: no such example")
    for draft in edits.add_examples:
        example = Example(
            id=f"{version}-{_clean_id(draft.id)}",
            question=draft.question.strip(),
            excerpts=tuple(text.strip() for text in draft.excerpts if text.strip()),
            quotes=tuple(text.strip() for text in draft.quotes if text.strip()),
            answer=draft.answer.strip() if not is_refusal(draft.answer) else REFUSAL,
        )
        problem = example_problem(example, count)
        if problem is None and any(existing.id == example.id for existing in examples):
            problem = "an example with this id is already in the bank"
        if problem is None and len(examples) >= EXAMPLE_BANK:
            problem = f"the bank already holds {EXAMPLE_BANK} examples"
        if problem is not None:
            dropped.append(f"add example {draft.id}: {problem}")
            continue
        examples.append(example)
    changes["examples"] = tuple(examples)

    notes = list(playbook.vocabulary)
    for removal in edits.remove_vocabulary:
        if any(note.user_says == removal.key for note in notes):
            notes = [note for note in notes if note.user_says != removal.key]
        else:
            dropped.append(f"remove vocabulary note {removal.key!r}: no such note")
    for addition in edits.add_vocabulary:
        note = VocabularyNote(user_says=addition.user_says.strip(), guide_says=addition.guide_says.strip())
        if not note.user_says or not note.guide_says:
            dropped.append("add vocabulary note: both sides are needed")
        elif any(existing.user_says == note.user_says for existing in notes):
            dropped.append(f"add vocabulary note {note.user_says!r}: already there")
        elif len(notes) >= VOCABULARY_NOTES or count(vocabulary_text([*notes, note])) > VOCABULARY_TOKENS:
            dropped.append(f"add vocabulary note {note.user_says!r}: the notes are full")
        else:
            notes.append(note)
    changes["vocabulary"] = tuple(notes)

    candidate = replace(playbook, version=version, parent=playbook.version, note=edits.diagnosis.strip(), **changes)
    validate(candidate, count)
    return candidate, dropped


# --- choosing worked examples for a question --------------------------------------------------


def select_examples(
    examples: Sequence[Example], vectors: Sequence[Sequence[float]], question_vector: Sequence[float], k: int
) -> list[Example]:
    """The k examples whose questions are most similar to this question (cosine of unit vectors).

    Ties keep the order of the bank. The most similar example comes last, next to the
    real question, because a small model leans on what it read most recently.
    """
    if k <= 0 or not examples:
        return []
    if len(examples) != len(vectors):
        raise ValueError("one vector per example is needed")
    scored = [
        (sum(a * b for a, b in zip(vector, question_vector, strict=True)), -position)
        for position, vector in enumerate(vectors)
    ]
    order = sorted(range(len(examples)), key=lambda i: scored[i], reverse=True)[:k]
    return [examples[i] for i in reversed(order)]
