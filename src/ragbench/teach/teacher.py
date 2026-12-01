"""The teacher: Claude Opus 5.5 through the Claude API, behind an interface with a scripted stand-in.

`ClaudeTeacher` is the only code in the repository that talks to a hosted model. It reads
`ANTHROPIC_API_KEY` from the environment and nowhere else. `ScriptedTeacher` answers from
functions given to it, so the tests and CI never call the API.

`TeacherClient` is what the rest of the package uses. It puts the budget guard around
every call: count the input tokens, set the worst case aside or refuse, send, write the
real cost to the ledger.

Request shape (Opus 5.5): thinking is always on and is adaptive, so there is no thinking
budget to send; `output_config.effort` sets how much it thinks; the reply is constrained
to a JSON schema with `output_config.format`; the system prompt carries a cache
breakpoint because it is the same for every call of one purpose. The request is streamed
and read with `get_final_message()`, so a long reply cannot run into an HTTP timeout,
and the reply is validated here instead of by the SDK's parse helper, so the usage of a
truncated reply still reaches the ledger.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from ragbench.teach.budget import BudgetGuard, Usage

TEACHER_MODEL = "claude-opus-5-5"
TEACHER_NAME = "Claude Opus 5.5"
SCRIPTED_MODEL = "scripted"

T = TypeVar("T", bound=BaseModel)


class TeacherError(RuntimeError):
    pass


class TeacherOutputError(TeacherError):
    """The call was made and paid for, but the reply could not be used (refused, cut off, or not the schema)."""


@dataclass(frozen=True)
class TeacherRequest:
    purpose: str  # "practice", "coach", "grade" or "trial": the ledger's column
    system: str
    user: str
    schema: type[BaseModel]
    max_tokens: int
    effort: str = "medium"


@dataclass(frozen=True)
class TeacherReply:
    text: str
    usage: Usage
    stop_reason: str


class Teacher(Protocol):
    model: str

    def count_tokens(self, request: TeacherRequest) -> int: ...

    def send(self, request: TeacherRequest) -> TeacherReply: ...


class ClaudeTeacher:
    """Claude Opus 5.5 with the official SDK."""

    model = TEACHER_MODEL

    def __init__(self) -> None:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise TeacherError(
                "ANTHROPIC_API_KEY is not set. Load it into the environment of this one command; "
                "see the README section 'Teaching the local model'."
            )
        import anthropic

        self._anthropic = anthropic
        self._client = anthropic.Anthropic()

    def _system(self, request: TeacherRequest) -> list[dict[str, Any]]:
        return [{"type": "text", "text": request.system, "cache_control": {"type": "ephemeral"}}]

    def _output_config(self, request: TeacherRequest) -> dict[str, Any]:
        schema = self._anthropic.transform_schema(request.schema)
        return {"effort": request.effort, "format": {"type": "json_schema", "schema": schema}}

    def count_tokens(self, request: TeacherRequest) -> int:
        counted = self._client.messages.count_tokens(
            model=self.model,
            system=self._system(request),  # type: ignore[arg-type]
            messages=[{"role": "user", "content": request.user}],
            output_config=self._output_config(request),  # type: ignore[arg-type]
        )
        return int(counted.input_tokens)

    def send(self, request: TeacherRequest) -> TeacherReply:
        with self._client.messages.stream(
            model=self.model,
            max_tokens=request.max_tokens,
            system=self._system(request),  # type: ignore[arg-type]
            messages=[{"role": "user", "content": request.user}],
            thinking={"type": "adaptive"},
            output_config=self._output_config(request),  # type: ignore[arg-type]
        ) as stream:
            message = stream.get_final_message()
        usage = message.usage
        text = "".join(block.text for block in message.content if block.type == "text")
        return TeacherReply(
            text=text,
            usage=Usage(
                input_tokens=int(usage.input_tokens),
                output_tokens=int(usage.output_tokens),
                cache_creation_input_tokens=int(usage.cache_creation_input_tokens or 0),
                cache_read_input_tokens=int(usage.cache_read_input_tokens or 0),
            ),
            stop_reason=str(message.stop_reason),
        )


def _rough_tokens(text: str) -> int:
    """A stand-in for a tokenizer: four characters per token, rounded up."""
    return (len(text) + 3) // 4


class ScriptedTeacher:
    """Answers each purpose with the function registered for it. No network."""

    model = SCRIPTED_MODEL

    def __init__(self, scripts: dict[str, Callable[[TeacherRequest], BaseModel | str]]) -> None:
        self._scripts = scripts
        self.requests: list[TeacherRequest] = []

    def count_tokens(self, request: TeacherRequest) -> int:
        return _rough_tokens(request.system) + _rough_tokens(request.user)

    def send(self, request: TeacherRequest) -> TeacherReply:
        self.requests.append(request)
        if request.purpose not in self._scripts:
            raise TeacherError(f"the scripted teacher has no script for purpose {request.purpose!r}")
        produced = self._scripts[request.purpose](request)
        text = produced if isinstance(produced, str) else produced.model_dump_json()
        return TeacherReply(
            text=text,
            usage=Usage(input_tokens=self.count_tokens(request), output_tokens=_rough_tokens(text)),
            stop_reason="end_turn",
        )


class TeacherClient:
    """A teacher with the budget guard around it.

    `baseline_marker` is the file the baseline test run writes. When it is given, no call
    is made until that file exists: the baseline is recorded before the teacher is ever
    asked anything.
    """

    def __init__(self, teacher: Teacher, guard: BudgetGuard, run: str, baseline_marker: Path | None = None) -> None:
        self.teacher = teacher
        self.guard = guard
        self.run = run
        self.baseline_marker = baseline_marker

    def ask(self, request: TeacherRequest, schema: type[T]) -> T:
        if schema is not request.schema:
            raise ValueError("the schema asked for must be the one in the request")
        if self.baseline_marker is not None and not self.baseline_marker.exists():
            raise TeacherError(
                f"the baseline test run is not recorded yet ({self.baseline_marker.name}); "
                "run `make teach-baseline` before any call to the teacher"
            )
        tokens = self.teacher.count_tokens(request)
        ticket = self.guard.reserve(request.purpose, self.teacher.model, tokens, request.max_tokens)
        try:
            reply = self.teacher.send(request)
        except BaseException:
            self.guard.release(ticket)
            raise
        self.guard.record(ticket, self.run, request.purpose, self.teacher.model, reply.usage, reply.stop_reason)
        if reply.stop_reason != "end_turn":
            # "refusal": a safety classifier declined. "max_tokens": the reply was cut off.
            raise TeacherOutputError(f"the teacher's reply ended with stop_reason {reply.stop_reason!r}")
        try:
            return schema.model_validate_json(reply.text)
        except ValidationError as error:
            raise TeacherOutputError(f"the teacher's reply does not match the schema: {error}") from error
