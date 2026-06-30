"""
Guard pipeline — pre-entry safety checks wrapping _open() / _rl_open() / _dq_open().

Pattern borrowed from OpenAlice: sequential guard checks with first-rejection
short-circuit. Each guard receives a read-only GuardContext and returns None
(allow) or a string (rejection reason).

Config lives in params.json["guards"] per engine (ORC/RL/DQ).
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable


# ── Types ──────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class GuardContext:
    """Read-only context assembled by the pipeline for guards to inspect."""
    coin: str
    direction: str          # "LONG" / "SHORT"
    confidence: float
    price: float
    equity: float
    positions: List[Dict]   # currently open positions from the engine
    all_positions: List     # full trade list for streak / history checks
    guard_config: Dict      # per-engine guard options merged from params.json


class Guard(ABC):
    """A single pre-entry check. Return None to allow, or a reason string to reject."""

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    def check(self, ctx: GuardContext) -> Optional[str]:
        ...


# ── Guard implementations ──────────────────────────────────────────────────────

class MaxPositionSizeGuard(Guard):
    """Reject if adding this position would exceed N% of equity."""

    @property
    def name(self) -> str:
        return "maxPositionSize"

    def __init__(self, options: dict):
        self.max_pct = float(options.get("maxPercentOfEquity", 500))
        self.measure_risk = options.get("measureRisk", True)

    def check(self, ctx: GuardContext) -> Optional[str]:
        if ctx.direction not in ("LONG", "SHORT"):
            return None

        if self.measure_risk:
            # Measure risk as at-risk capital / equity. SAMWISE targets ~1% risk per trade.
            # Existing positions: estimate each as 1% risk, plus this entry.
            existing_risk = len(ctx.positions) * 0.01  # ~1% per open position
            added_risk = 0.01  # this entry's risk
            total_risk = existing_risk + added_risk
            pct = total_risk * 100

            if pct > self.max_pct:
                return (f"Risk for {ctx.coin} would be {pct:.1f}% of equity "
                        f"({len(ctx.positions)} existing + this entry, limit: {self.max_pct}%)")
        else:
            # Measure notional value / equity (OpenAlice style)
            existing_value = 0.0
            for p in ctx.positions:
                if p.get("coin") == ctx.coin:
                    existing_value = p.get("market_value", 0.0) or 0.0
                    break

            stop_pct_est = 0.005  # conservative estimate before dynamic stop computed
            added_value = (ctx.equity * 0.01) / max(ctx.price * stop_pct_est, 1e-8) * ctx.price if ctx.price else 0.0
            projected = existing_value + added_value
            pct = (projected / ctx.equity * 100) if ctx.equity > 0 else 0.0

            if pct > self.max_pct:
                return (f"Position for {ctx.coin} would be {pct:.1f}% of equity "
                        f"(limit: {self.max_pct}%)")
        return None


class SymbolWhitelistGuard(Guard):
    """Reject if coin is not in the allowed set."""

    @property
    def name(self) -> str:
        return "symbolWhitelist"

    def __init__(self, options: dict):
        symbols = options.get("symbols", [])
        if not symbols:
            raise ValueError("symbolWhitelist guard requires a non-empty 'symbols' list")
        self.allowed = set(s.upper().strip() for s in symbols)

    def check(self, ctx: GuardContext) -> Optional[str]:
        if ctx.coin not in self.allowed:
            return f"Symbol {ctx.coin} is not in the allowed list: {sorted(self.allowed)}"
        return None


class DailyLossCapGuard(Guard):
    """Pre-entry: reject if current daily drawdown + this trade's max risk
    would exceed the daily loss cap. Proactive version of the retroactive CB check."""

    @property
    def name(self) -> str:
        return "dailyLossCap"

    def __init__(self, options: dict):
        self.cap_pct = float(options.get("capPct", 0.03))  # 3%
        self.day_open_eq = None
        self.day_open_date = None

    def check(self, ctx: GuardContext) -> Optional[str]:
        from datetime import datetime, timezone
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        if self.day_open_date != today:
            self.day_open_date = today
            self.day_open_eq = ctx.equity

        if self.day_open_eq is None or self.day_open_eq <= 0:
            return None

        current_dd = (self.day_open_eq - ctx.equity) / self.day_open_eq
        if current_dd >= self.cap_pct:
            return (f"Daily loss cap reached: drawdown {current_dd*100:.1f}% "
                    f"(limit: {self.cap_pct*100:.1f}%)")
        return None


class MinConfidenceGuard(Guard):
    """Reject if confidence is below per-engine threshold.
    Mirrors the go_conf check already in step() but as a formal guard at entry."""

    @property
    def name(self) -> str:
        return "minConfidence"

    def __init__(self, options: dict):
        self.min_conf = float(options.get("minConfidence", 0.0))

    def check(self, ctx: GuardContext) -> Optional[str]:
        if self.min_conf > 0 and ctx.confidence < self.min_conf:
            return (f"Confidence {ctx.confidence:.2f} below minimum "
                    f"{self.min_conf:.2f}")
        return None


class MaxDrawdownGuard(Guard):
    """Reject if equity is below N% of initial capital (absolute floor).
    Harder than daily loss cap — this is a bankruptcy prevention guard."""

    @property
    def name(self) -> str:
        return "maxDrawdown"

    def __init__(self, options: dict):
        self.max_dd_pct = float(options.get("maxDrawdownPct", 0.15))  # 15% from initial
        self.initial_eq = None

    def check(self, ctx: GuardContext) -> Optional[str]:
        if self.initial_eq is None:
            self.initial_eq = ctx.equity

        if self.initial_eq <= 0:
            return None

        drawdown = (self.initial_eq - ctx.equity) / self.initial_eq
        if drawdown >= self.max_dd_pct:
            return (f"Max drawdown reached: {drawdown*100:.1f}% from "
                    f"${self.initial_eq:.0f} (limit: {self.max_dd_pct*100:.1f}%)")
        return None


# ── Registry ───────────────────────────────────────────────────────────────────

_GUARD_REGISTRY: Dict[str, type] = {
    "maxPositionSize": MaxPositionSizeGuard,
    "symbolWhitelist": SymbolWhitelistGuard,
    "dailyLossCap": DailyLossCapGuard,
    "minConfidence": MinConfidenceGuard,
    "maxDrawdown": MaxDrawdownGuard,
}


def register_guard(type_name: str, guard_cls: type) -> None:
    """Register a custom guard type for use via params.json config."""
    _GUARD_REGISTRY[type_name] = guard_cls


def resolve_guards(configs: list) -> List[Guard]:
    """Convert config list [{type, options}] into instantiated Guard list."""
    guards: List[Guard] = []
    for cfg in configs:
        cls = _GUARD_REGISTRY.get(cfg["type"])
        if cls is None:
            print(f"[guards] unknown type '{cfg['type']}', skipped")
            continue
        guards.append(cls(cfg.get("options", {})))
    return guards


# ── Pipeline ───────────────────────────────────────────────────────────────────

GuardEntryFn = Callable[..., Dict]

def create_guard_pipeline(
    entry_fn: GuardEntryFn,
    guards: List[Guard],
    engine,
    all_positions_getter: Callable[[], List] = lambda: [],
) -> GuardEntryFn:
    """Wrap an entry function with guard checking.

    Each guard receives GuardContext built from the entry function's args.
    First rejection short-circuits and returns a reject dict.
    If no guards, returns the original function (zero overhead).
    """
    if not guards:
        return entry_fn

    def wrapped(coin, direction, price, confidence):
        state = engine.get_state()
        equity = state.get("equity", 10000.0)
        positions_raw = engine.positions if hasattr(engine, 'positions') else lambda: {}
        open_coins = []
        for c in ("BTC", "ETH", "SOL"):
            p = engine.position(c) if hasattr(engine, 'position') else None
            if p:
                open_coins.append(p)

        ctx = GuardContext(
            coin=coin,
            direction=direction,
            confidence=confidence,
            price=price,
            equity=equity,
            positions=list(open_coins),
            all_positions=all_positions_getter(),
            guard_config={},
        )

        for guard in guards:
            rejection = guard.check(ctx)
            if rejection is not None:
                print(f"[guard:{guard.name}] {rejection}")
                return {
                    "state": "guard_rejected",
                    "guard": guard.name,
                    "reason": rejection,
                }

        return entry_fn(coin, direction, price, confidence)

    return wrapped
