"""The budget guard and the ledger, against arithmetic done by hand."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import BaseModel

from ragbench.teach.budget import (
    BudgetExceededError,
    BudgetGuard,
    Ledger,
    Price,
    PriceTable,
    Usage,
    cost_usd,
    load_prices,
    worst_case_usd,
)
from ragbench.teach.teacher import (
    TEACHER_MODEL,
    ScriptedTeacher,
    TeacherClient,
    TeacherError,
    TeacherOutputError,
    TeacherReply,
    TeacherRequest,
)

PRICE = Price(input=4.0, output=20.0, cache_read=0.2, cache_write_5m=5.0, cache_write_1h=8.0)
TABLE = PriceTable(read_on="2026-12-01", models={"scripted": PRICE})


class Reply(BaseModel):
    text: str


def request(purpose: str = "coach", user: str = "x" * 4000, max_tokens: int = 1000) -> TeacherRequest:
    return TeacherRequest(purpose=purpose, system="s" * 400, user=user, schema=Reply, max_tokens=max_tokens)


def test_cost_of_one_call_by_hand() -> None:
    usage = Usage(
        input_tokens=1000, output_tokens=500, cache_creation_input_tokens=2000, cache_read_input_tokens=10_000
    )
    # 1000 * 4 + 2000 * 5 + 10000 * 0.2 + 500 * 20 = 4000 + 10000 + 2000 + 10000 = 26000 micro-dollars
    assert cost_usd(usage, PRICE) == pytest.approx(0.026)


def test_worst_case_prices_every_input_token_as_a_cache_write() -> None:
    # 10000 * 5 + 2000 * 20 = 90000 micro-dollars
    assert worst_case_usd(10_000, 2_000, PRICE) == pytest.approx(0.09)


def test_the_committed_price_table_has_the_teacher_model() -> None:
    prices = load_prices()
    price = prices.price(TEACHER_MODEL)
    assert prices.read_on
    assert price.cache_write_5m == pytest.approx(1.25 * price.input)
    assert price.cache_write_1h == pytest.approx(2 * price.input)
    with pytest.raises(KeyError):
        prices.price("some-other-model")


def test_the_guard_records_real_cost_and_the_ledger_holds_no_prompt(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger.jsonl")
    guard = BudgetGuard(ledger, TABLE, cap_usd=1.0, grading_reserve_usd=0.0)
    teacher = ScriptedTeacher({"coach": lambda _: Reply(text="a secret reply")})
    client = TeacherClient(teacher, guard, run="test")
    reply = client.ask(request(user="a secret prompt " * 250), Reply)
    assert reply.text == "a secret reply"
    [entry] = ledger.entries()
    assert entry.purpose == "coach" and entry.model == "scripted" and entry.run == "test"
    assert entry.cost_usd == pytest.approx(round(cost_usd(Usage(entry.input_tokens, entry.output_tokens), PRICE), 6))
    written = (tmp_path / "ledger.jsonl").read_text()
    assert "secret" not in written
    assert set(json.loads(written)) == {
        "at",
        "run",
        "purpose",
        "model",
        "input_tokens",
        "output_tokens",
        "cache_creation_input_tokens",
        "cache_read_input_tokens",
        "cost_usd",
        "stop_reason",
    }


def test_the_guard_refuses_at_the_cap_and_makes_no_call(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger.jsonl")
    # worst case of the request: (100 + 1000) input tokens * 5 + 1000 * 20 = 25500 micro-dollars = 0.0255 USD
    guard = BudgetGuard(ledger, TABLE, cap_usd=0.0254, grading_reserve_usd=0.0)
    teacher = ScriptedTeacher({"coach": lambda _: Reply(text="ok")})
    with pytest.raises(BudgetExceededError):
        TeacherClient(teacher, guard, run="test").ask(request(), Reply)
    assert teacher.requests == [] and ledger.entries() == []
    roomy = BudgetGuard(ledger, TABLE, cap_usd=0.0256, grading_reserve_usd=0.0)
    TeacherClient(teacher, roomy, run="test").ask(request(), Reply)
    assert len(ledger.entries()) == 1


def test_the_ledger_is_cumulative_across_runs(tmp_path: Path) -> None:
    path = tmp_path / "ledger.jsonl"
    teacher = ScriptedTeacher({"coach": lambda _: Reply(text="ok")})
    first = BudgetGuard(Ledger(path), TABLE, cap_usd=0.032, grading_reserve_usd=0.0)
    TeacherClient(teacher, first, run="monday").ask(request(), Reply)
    spent = Ledger(path).total()
    assert spent > 0
    # A new process: a new guard reading the same file. What Monday spent counts on Tuesday.
    second = BudgetGuard(Ledger(path), TABLE, cap_usd=0.032, grading_reserve_usd=0.0)
    assert second.spent() == pytest.approx(spent)
    assert second.remaining("coach") == pytest.approx(0.032 - spent)
    TeacherClient(teacher, second, run="tuesday").ask(request(), Reply)
    assert {entry.run for entry in Ledger(path).entries()} == {"monday", "tuesday"}
    with pytest.raises(BudgetExceededError):
        TeacherClient(teacher, second, run="tuesday").ask(request(), Reply)
    assert len(Ledger(path).entries()) == 2


def test_the_grading_reserve_is_kept_from_other_purposes(tmp_path: Path) -> None:
    guard = BudgetGuard(Ledger(tmp_path / "ledger.jsonl"), TABLE, cap_usd=0.05, grading_reserve_usd=0.03)
    teacher = ScriptedTeacher({"coach": lambda _: Reply(text="ok"), "grade": lambda _: Reply(text="ok")})
    client = TeacherClient(teacher, guard, run="test")
    with pytest.raises(BudgetExceededError, match=r"0\.02"):
        client.ask(request("coach"), Reply)  # 0.0255 worst case against 0.05 - 0.03
    client.ask(request("grade"), Reply)  # grading may use the whole cap


def test_estimates_of_calls_in_flight_count_against_the_cap(tmp_path: Path) -> None:
    guard = BudgetGuard(Ledger(tmp_path / "ledger.jsonl"), TABLE, cap_usd=0.05, grading_reserve_usd=0.0)
    ticket = guard.reserve("coach", "scripted", 1100, 1000)
    with pytest.raises(BudgetExceededError):
        guard.reserve("coach", "scripted", 1100, 1000)
    guard.release(ticket)
    guard.reserve("coach", "scripted", 1100, 1000)


def test_a_cut_off_reply_is_paid_for_and_then_refused(tmp_path: Path) -> None:
    class CutOff(ScriptedTeacher):
        def send(self, request: TeacherRequest) -> TeacherReply:
            return TeacherReply(text='{"text": "half', usage=Usage(100, 50), stop_reason="max_tokens")

    ledger = Ledger(tmp_path / "ledger.jsonl")
    guard = BudgetGuard(ledger, TABLE, cap_usd=1.0, grading_reserve_usd=0.0)
    with pytest.raises(TeacherOutputError, match="max_tokens"):
        TeacherClient(CutOff({}), guard, run="test").ask(request(), Reply)
    [entry] = ledger.entries()
    assert entry.stop_reason == "max_tokens" and entry.cost_usd == pytest.approx((100 * 4 + 50 * 20) / 1e6)


def test_no_call_before_the_baseline_is_recorded(tmp_path: Path) -> None:
    guard = BudgetGuard(Ledger(tmp_path / "ledger.jsonl"), TABLE, cap_usd=1.0, grading_reserve_usd=0.0)
    teacher = ScriptedTeacher({"coach": lambda _: Reply(text="ok")})
    marker = tmp_path / "test_baseline.json"
    client = TeacherClient(teacher, guard, run="test", baseline_marker=marker)
    with pytest.raises(TeacherError, match="baseline"):
        client.ask(request(), Reply)
    assert teacher.requests == []
    marker.write_text("{}")
    assert client.ask(request(), Reply).text == "ok"


def test_the_real_teacher_needs_the_key_in_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    from ragbench.teach.teacher import ClaudeTeacher

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(TeacherError, match="ANTHROPIC_API_KEY"):
        ClaudeTeacher()
