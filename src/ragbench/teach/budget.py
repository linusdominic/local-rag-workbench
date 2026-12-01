"""What the teacher costs: the price table, the ledger and the guard that refuses a call.

Every call to the teacher goes through `BudgetGuard`:

1. before the call, the worst case is estimated from the counted input tokens and
   `max_tokens` (thinking tokens are output tokens and are inside `max_tokens`), and the
   call is refused when the ledger total plus that estimate would pass the cap;
2. after the call, the cost is computed from the usage the API returned and appended to
   the ledger.

The ledger is one JSON object per line and is cumulative across runs. It holds token
counts and dollars, never a prompt, a reply or a credential.

Part of the cap is reserved for grading the final answers, so the coaching loop cannot
spend the money the last step needs.
"""

from __future__ import annotations

import datetime
import json
import os
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

from ragbench.config import ROOT

PRICES_PATH = ROOT / "config" / "teacher_prices.json"
LEDGER_PATH = ROOT / "results" / "teach" / "ledger.jsonl"
DEFAULT_CAP_USD = 10.00
DEFAULT_GRADING_RESERVE_USD = 1.50
GRADING_PURPOSE = "grade"
PER_MILLION = 1_000_000.0


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens."""

    input: float
    output: float
    cache_read: float
    cache_write_5m: float
    cache_write_1h: float


@dataclass(frozen=True)
class PriceTable:
    read_on: str
    models: dict[str, Price]

    def price(self, model: str) -> Price:
        if model not in self.models:
            raise KeyError(f"no price recorded for model {model!r} in the price table")
        return self.models[model]


def load_prices(path: Path = PRICES_PATH) -> PriceTable:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return PriceTable(
        read_on=str(raw["read_on"]),
        models={
            name: Price(**{key: float(value) for key, value in entry.items()}) for name, entry in raw["models"].items()
        },
    )


@dataclass(frozen=True)
class Usage:
    """Token counts as the API reports them. `input_tokens` excludes the two cache counts."""

    input_tokens: int
    output_tokens: int
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0


def cost_usd(usage: Usage, price: Price) -> float:
    """Dollars for one call. Cache writes are priced at the 5-minute rate, the only one this package uses."""
    return (
        usage.input_tokens * price.input
        + usage.cache_creation_input_tokens * price.cache_write_5m
        + usage.cache_read_input_tokens * price.cache_read
        + usage.output_tokens * price.output
    ) / PER_MILLION


def worst_case_usd(input_tokens: int, max_tokens: int, price: Price) -> float:
    """The most one call can cost: every input token written to the cache, every output token used."""
    return (input_tokens * max(price.input, price.cache_write_5m) + max_tokens * price.output) / PER_MILLION


@dataclass(frozen=True)
class LedgerEntry:
    at: str
    run: str
    purpose: str
    model: str
    input_tokens: int
    output_tokens: int
    cache_creation_input_tokens: int
    cache_read_input_tokens: int
    cost_usd: float
    stop_reason: str


class Ledger:
    """Append-only JSON lines. Reading it again is how a new run learns what earlier runs spent."""

    def __init__(self, path: Path = LEDGER_PATH) -> None:
        self.path = path

    def entries(self) -> list[LedgerEntry]:
        if not self.path.exists():
            return []
        lines = [line for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return [LedgerEntry(**json.loads(line)) for line in lines]

    def total(self) -> float:
        return sum(entry.cost_usd for entry in self.entries())

    def total_by_purpose(self) -> dict[str, float]:
        totals: dict[str, float] = {}
        for entry in self.entries():
            totals[entry.purpose] = totals.get(entry.purpose, 0.0) + entry.cost_usd
        return dict(sorted(totals.items()))

    def append(self, entry: LedgerEntry) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(asdict(entry), sort_keys=True) + "\n")


class BudgetExceededError(RuntimeError):
    """The next call could take the ledger past the cap, so it was not made."""


def cap_from_environment() -> float:
    return float(os.environ.get("TEACH_BUDGET_USD", str(DEFAULT_CAP_USD)))


def reserve_from_environment() -> float:
    return float(os.environ.get("TEACH_GRADING_RESERVE_USD", str(DEFAULT_GRADING_RESERVE_USD)))


class BudgetGuard:
    """Refuses a call that could pass the cap, and records what each call cost.

    Calls of any purpose other than grading may only use the cap minus the grading
    reserve. Estimates of calls that are in flight count against the limit, so calls
    made from several threads cannot pass it together.
    """

    def __init__(
        self,
        ledger: Ledger,
        prices: PriceTable,
        cap_usd: float = DEFAULT_CAP_USD,
        grading_reserve_usd: float = DEFAULT_GRADING_RESERVE_USD,
    ) -> None:
        if cap_usd < 0 or grading_reserve_usd < 0 or grading_reserve_usd > cap_usd:
            raise ValueError("the cap must be non-negative and the reserve must fit inside it")
        self.ledger = ledger
        self.prices = prices
        self.cap_usd = cap_usd
        self.grading_reserve_usd = grading_reserve_usd
        self._lock = threading.Lock()
        self._in_flight: dict[int, float] = {}
        self._next_ticket = 0

    def limit_for(self, purpose: str) -> float:
        return self.cap_usd if purpose == GRADING_PURPOSE else self.cap_usd - self.grading_reserve_usd

    def spent(self) -> float:
        return self.ledger.total()

    def remaining(self, purpose: str) -> float:
        with self._lock:
            return self.limit_for(purpose) - self.ledger.total() - sum(self._in_flight.values())

    def reserve(self, purpose: str, model: str, input_tokens: int, max_tokens: int) -> int:
        """Set the worst case of one call aside, or raise. Returns a ticket for `record` or `release`."""
        estimate = worst_case_usd(input_tokens, max_tokens, self.prices.price(model))
        with self._lock:
            committed = self.ledger.total() + sum(self._in_flight.values())
            limit = self.limit_for(purpose)
            if committed + estimate > limit + 1e-12:
                raise BudgetExceededError(
                    f"a {purpose} call could cost up to {estimate:.4f} USD; {committed:.4f} USD is spent or in flight "
                    f"and the limit for this purpose is {limit:.2f} USD"
                )
            ticket = self._next_ticket
            self._next_ticket += 1
            self._in_flight[ticket] = estimate
        return ticket

    def release(self, ticket: int) -> None:
        """Give an estimate back when the call failed before the API reported any usage."""
        with self._lock:
            self._in_flight.pop(ticket, None)

    def record(self, ticket: int, run: str, purpose: str, model: str, usage: Usage, stop_reason: str) -> float:
        """Write the real cost of a finished call to the ledger and drop its estimate."""
        cost = cost_usd(usage, self.prices.price(model))
        entry = LedgerEntry(
            at=datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            run=run,
            purpose=purpose,
            model=model,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_creation_input_tokens=usage.cache_creation_input_tokens,
            cache_read_input_tokens=usage.cache_read_input_tokens,
            cost_usd=round(cost, 6),
            stop_reason=stop_reason,
        )
        with self._lock:
            self.ledger.append(entry)
            self._in_flight.pop(ticket, None)
        return entry.cost_usd
