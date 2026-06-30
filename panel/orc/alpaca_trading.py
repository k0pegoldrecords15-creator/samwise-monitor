"""Paper trading engine for shadow mode execution.

Shadow mode = trade on LIVE data, simulate fills locally (slippage + fees),
NEVER hit a real broker, and PERSIST every trade to disk so we can analyse
where to fine-tune. Persistence is the whole point: a restart must not wipe
the dataset.

Trade records carry the full statistical-validation schema (regime, realised
slippage, time-to-fill, maker/taker, cancel/reject reason, funding settlement
timestamp, modelled-vs-actual PnL) so the log is analysis-ready from day one.
See orc/VALIDATION_FRAMEWORK.md for the field rationale and the pre-live gates.
"""

import os
import json
from datetime import datetime, timezone
from typing import Dict, Optional
import logging

logger = logging.getLogger(__name__)

_DEFAULT_LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shadow_trades.jsonl")


# Validation-framework fields captured per trade (None until the feeder supplies them).
_META_FIELDS = (
    "regime",                 # point-in-time regime label (e.g. risk_on / trending / high_vol)
    "regime_confidence",      # classifier confidence 0..1
    "signal_confidence",      # strategy signal confidence 0..1
    "intended_price",         # price the signal wanted (for slippage measurement)
    "order_type",             # market | limit
    "maker_taker",            # maker | taker
    "time_to_fill_s",         # seconds from submit to fill (limit realism)
    "cancel_replace_count",   # cancel/replace attempts before fill
    "cancel_reject_reason",   # timeout | queue | price_moved | insufficient_* | None
    "funding_settlement_ts",  # funding period boundary this trade sat against
    "modeled_pnl",            # PnL the backtest/model expected for this trade
)


class PaperTradingEngine:
    """
    Simulates order execution locally without hitting any broker API.

    Tracks cash, positions, and session P&L with a realistic fee + slippage
    model, and appends every trade to a JSONL log for durable analysis.
    """

    def __init__(self, initial_capital: float, fee_rate: float = 0.001,
                 slippage_bps: int = 5, log_path: Optional[str] = None):
        self.cash = initial_capital
        self.initial_capital = initial_capital
        self.positions: Dict[str, Dict] = {}  # symbol -> {size, entry_price}
        self.equity = initial_capital
        self.trades = []                       # this-session trades (in-memory)
        self.fee_rate = fee_rate
        self.slippage_bps = slippage_bps
        self.daily_pnl = 0.0
        self.peak_equity = initial_capital
        self.log_path = log_path or _DEFAULT_LOG
        # Durable lifetime stats rebuilt from disk (retained across restarts).
        self.lifetime_trades = 0
        self.lifetime_realized_pnl = 0.0
        self._load_lifetime()


    # ── persistence ──────────────────────────────────────────────────────────
    def _load_lifetime(self) -> None:
        """Replay persisted trades into memory so get_state() shows the full
        historical picture across restarts.

        Closed trades (with PnL) are appended to self.trades so equity,
        win_rate, max_drawdown etc. survive server restarts. Open positions
        are NOT replayed — without a live price at restart we cannot know
        whether they were filled/stopped/expired while the server was down.
        """
        try:
            if not os.path.exists(self.log_path):
                return
            with open(self.log_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # skip corrupt lines, keep loading the rest
                    self.lifetime_trades += 1
                    # Replay closed trades into in-memory list so get_state()
                    # can compute equity / win_rate / max_dd from them.
                    # Open (entry) records are NOT replayed since we can't
                    # know their exit state without live price context.
                    if rec.get("is_close") and rec.get("pnl") is not None:
                        self.trades.append(rec)
                        self.lifetime_realized_pnl += float(rec["pnl"])
        except Exception as e:  # never let a bad log block startup
            logger.warning(f"Shadow log load skipped: {e}")

    def _persist(self, record: Dict) -> None:
        """Append one trade record as a JSON line. Best-effort, never raises."""
        try:
            os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            self.lifetime_trades += 1
            if record.get("pnl") is not None:
                self.lifetime_realized_pnl += float(record["pnl"])
        except Exception as e:
            logger.error(f"Shadow trade NOT persisted: {e}")


    # ── execution ────────────────────────────────────────────────────────────
    def submit_order(self, symbol: str, side: str, size: float,
                     current_price: float, is_close: bool = False, **meta) -> Dict:
        """Submit a simulated order with slippage + fees, then persist it.

        `meta` may carry any of _META_FIELDS (regime, intended_price, maker_taker,
        time_to_fill_s, cancel_reject_reason, funding_settlement_ts, modeled_pnl,
        confidences). Whatever is supplied is stored on the trade record.
        """
        if side == "buy":
            exec_price = current_price * (1 + self.slippage_bps / 10000)
        else:
            exec_price = current_price * (1 - self.slippage_bps / 10000)

        notional = size * exec_price
        fee = notional * self.fee_rate
        intended = meta.get("intended_price") or current_price
        realized_slippage_bps = (
            (exec_price - intended) / intended * 10000 if intended else 0.0
        )

        record = {
            "symbol": symbol, "side": side, "size": size,
            "price": round(exec_price, 6), "fee": round(fee, 6),
            "current_price": current_price,
            "realized_slippage_bps": round(realized_slippage_bps, 2),
            "modeled_slippage_bps": self.slippage_bps,
            "is_close": is_close, "pnl": None,
            "timestamp": datetime.now(timezone.utc).isoformat() + "Z",
        }
        for k in _META_FIELDS:
            record[k] = meta.get(k)


        # ── update position + realised PnL (simple one-way shadow ledger) ─────
        if not is_close:
            self.positions[symbol] = {
                "side": side, "size": size, "entry_price": exec_price,
                "entry_fee": fee, "opened": record["timestamp"],
            }
        else:
            pos = self.positions.get(symbol)
            if pos:
                entry = pos["entry_price"]
                gross = ((exec_price - entry) if pos["side"] == "buy"
                         else (entry - exec_price)) * size
                realized_pnl = round(gross - fee - pos.get("entry_fee", 0.0), 6)
                record["pnl"] = realized_pnl
                self.daily_pnl += realized_pnl

                # Partial scale-out support: reduce size instead of popping full position
                if meta.get("partial_close"):
                    remaining = max(0.0, pos["size"] - size)
                    if remaining > 1e-9:
                        pos["size"] = remaining
                        # keep original entry for remaining (correct accounting)
                    else:
                        self.positions.pop(symbol, None)
                else:
                    self.positions.pop(symbol, None)

        self.trades.append(record)
        self._persist(record)
        return record

    # ── position / state ──────────────────────────────────────────────────────
    def reset(self, initial_capital: float = None) -> None:
        """Reset engine to factory-fresh state: clear trades, positions, cash.
        Optionally override initial_capital. Does NOT delete the JSONL log."""
        self.initial_capital = initial_capital or self.initial_capital
        self.cash = self.initial_capital
        self.equity = self.initial_capital
        self.positions: Dict[str, Dict] = {}
        self.trades = []
        self.daily_pnl = 0.0
        self.peak_equity = self.initial_capital
        self.lifetime_trades = 0
        self.lifetime_realized_pnl = 0.0

    def position(self, symbol: str) -> Optional[Dict]:
        return self.positions.get(symbol)

    def get_state(self) -> Dict:
        closed = [t for t in self.trades
                  if t.get("is_close") and t.get("pnl") is not None]
        wins = sum(1 for t in closed if t["pnl"] > 0)
        session_pnl = round(sum(t["pnl"] for t in closed), 6)
        self.equity = self.initial_capital + session_pnl
        # Profit factor
        gross_wins   = sum(t["pnl"] for t in closed if t["pnl"] > 0)
        gross_losses = abs(sum(t["pnl"] for t in closed if t["pnl"] < 0))
        profit_factor = round(gross_wins / gross_losses, 2) if gross_losses > 0 else None
        # Max drawdown
        running, peak, max_dd = self.initial_capital, self.initial_capital, 0.0
        for t in closed:
            running += t["pnl"]
            if running > peak: peak = running
            dd = (peak - running) / peak if peak > 0 else 0.0
            if dd > max_dd: max_dd = dd
        return {
            "initial_capital": self.initial_capital,
            "equity": round(self.equity, 2),
            "session_pnl": session_pnl,
            "session_closed": len(closed),
            "session_wins": wins,
            "win_rate": round(wins / len(closed), 3) if closed else None,
            "profit_factor": profit_factor,
            "max_drawdown": round(max_dd * 100, 2),
            "open_positions": self.positions,
            "lifetime_trades": self.lifetime_trades,
            "lifetime_realized_pnl": round(self.lifetime_realized_pnl, 2),
        }
