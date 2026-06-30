"""
Shadow feeder — turns live Samwise reads into hypothetical (paper) trades.
Also runs the orc RL on its own shadow book (rl_step / rl_shadow) driven by
live RL policy reads on live candles. Both are paper-only (no real fills).

# TEMP TEST MODE 2026-06-26 - force scale/trail for data collection
# Revert after 25+ trades with new exits (scale_out, deep_trail, deep_full_close).

NO broker, NO real money, NO Alpaca. It consumes the SAME direction/confidence
the coin cards already show, opens a simulated position when conviction is
strong, and exits by an EXPLICIT rule set (Alex's spec):

    1. opposing read   — direction flips against the position
    2. profit guard     — moves stop to breakeven+0.05% when profit reaches threshold
    3. hard stop loss   — price moves STOP_PCT against entry
    4. take profit      — price moves TP_PCT (= STOP_PCT * RR) in favour
    5. time limit        — position older than TIME_LIMIT_MIN

Every close records realised PnL to:
  - orc/shadow_trades.jsonl       (engine log, durable across restarts)
  - orc/shadow_trades.csv         (flat scoreboard for the tab + weight calc)
  - ~/.hermes/memory/episodes/    (Hermes memory, with outcome + PnL)
"""
import os, csv
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, Optional

# Graceful import: if alpaca_trading or tunables fail, we'll see a clear error
try:
    from orc.alpaca_trading import PaperTradingEngine
except ImportError:
    # Fallback for when running from inside orc/ directory
    from alpaca_trading import PaperTradingEngine

import tunables   # live-editable params (go_conf, cooldown, vol gate) -- no restart needed
import market_data   # OHLCV cache for ATR-based stop widening (Session 36)

_DEBUG = False   # safe-debloat: gate for diagnostic prints (set True to re-enable). 2026-06-19.

# ── tunables (all explicit, change freely) ────────────────────────────────────
GO_CONF         = 0.55      # tightened 0.45→0.55 (2026-06-23): 44-trade audit showed 9.1% win rate at 0.45;
                            #   signals are noisy at low confidence. PAPER ONLY.
OPPOSE_MIN_CONF = 0.70      # raised 0.55→0.70 (2026-06-23): 82% of exits were opposing closes at 0.55;
                            #   weak opposing signals were flip-flopping trades before price moved
COOLDOWN_MIN    = 10        # minutes before re-entering same coin after a close (was 20)
STOP_PCT        = 0.005     # 0.5% hard stop
RR              = 2.0       # reward:risk  → TP = 1.0%
TP_PCT          = STOP_PCT * RR
TIME_LIMIT_MIN  = 90        # 1.5h max hold (tightened 2026-06-23: was 180, was sitting idle too long)
PROFIT_GUARD    = 0.004     # 0.4% — move stop to breakeven when profit reaches this (prevents green→red reversals)
RISK_PCT        = 0.01      # risk 1% of equity per trade
INITIAL_CAPITAL = 10000.0
MAX_CONCURRENT  = 2         # max open positions at once (caps correlated exposure)

# Volatility gate — ATR(20) / price must exceed this fraction to allow entry
# 0.0008 = 0.08% per bar; below this TP is unreachable without paying more than you make
VOL_THRESHOLD   = 0.0005
VOL_WINDOW      = 20        # bars of price_history to measure vol

# Correlation cap — ETH+SOL treated as same group; only 1 of the pair can be open at a time
CORR_GROUP      = {"ETH", "SOL"}   # these share ~0.7 BTC-beta

# Time-of-day gate (UTC hours, inclusive). Outside these windows = no new entries.
# 06:00–22:00 UTC covers London open → NY close + Asia morning. Avoids thin overnight.
ALLOWED_HOURS_UTC = set(range(0, 24))   # 24/7 — HL is liquid enough at this scale

_CSV      = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shadow_trades.csv")
_EPISODES = Path.home() / ".hermes" / "memory" / "episodes"

# Canonical CSV fieldnames — must stay in sync with csv_row builders below
_MAIN_FIELDS = ["ts", "close_ts", "coin", "direction", "entry", "exit", "pnl", "pnl_pct",
                "reason", "confidence", "win", "partial"]
_RL_FIELDS   = ["ts", "close_ts", "coin", "direction", "entry", "exit", "pnl", "pnl_pct",
                "reason", "confidence", "win", "partial", "source"]

_engine = PaperTradingEngine(initial_capital=INITIAL_CAPITAL)
_open_ctx: Dict[str, Dict] = {}   # per-coin entry context for exit logic
_last_close: Dict[str, datetime] = {}  # per-coin cooldown tracker

# BTC gate — updated by server.py each poll before ETH/SOL are processed
_btc_direction: str = "WAIT"
_btc_confidence: float = 0.0

# ── Circuit breaker ────────────────────────────────────────────────────────────
CONSEC_LOSS_LIMIT  = 3          # pause after this many consecutive losses
CB_PAUSE_MIN       = 15         # auto-resume after N minutes (0 = manual only)
DAILY_LOSS_CAP_PCT = 0.03       # pause for the day if equity drops 3% from day-open

_cb_paused:      bool = False
_cb_pause_until: Optional[datetime] = None  # None = manual-only re-enable
_cb_reason:      str = ""
_day_open_equity: Optional[float] = None    # set on first step() call each UTC day
_day_open_date:   Optional[str]  = None

# ── RL Shadow separate Circuit Breaker (overseer will manage both processes) ─
_rl_cb_paused: bool = False
_rl_cb_pause_until: Optional[datetime] = None
_rl_cb_reason: str = ""
RL_CONSEC_LOSS_LIMIT = 4   # RL gets a bit more rope as experimental process
RL_CB_PAUSE_MIN = 30       # auto resume after 30m for RL pauses
_rl_day_open_equity: Optional[float] = None
_rl_day_open_date: Optional[str] = None

# ── DQ Shadow separate Circuit Breaker ─────────────────────────────────────
_dq_cb_paused: bool = False
_dq_cb_pause_until: Optional[datetime] = None
_dq_cb_reason: str = ""
DQ_CONSEC_LOSS_LIMIT = 4
DQ_CB_PAUSE_MIN = 30
_dq_day_open_equity: Optional[float] = None
_dq_day_open_date: Optional[str] = None

def update_btc_signal(direction: str, confidence: float) -> None:
    """Called by server.py after computing BTC's direction. ETH/SOL step() reads this."""
    global _btc_direction, _btc_confidence
    _btc_direction = direction
    _btc_confidence = confidence


# ── Circuit breaker helpers ────────────────────────────────────────────────────
def _check_circuit_breaker() -> None:
    """Called after every close. Trips the breaker if conditions are met."""
    global _cb_paused, _cb_pause_until, _cb_reason
    if _cb_paused:
        return  # already paused

    closed = [t for t in _engine.trades if t.get("is_close") and t.get("pnl") is not None]
    # Consecutive loss check
    streak = 0
    for t in reversed(closed):
        if t["pnl"] < 0:
            streak += 1
        else:
            break
    if streak >= CONSEC_LOSS_LIMIT:
        _cb_paused = True
        _cb_pause_until = (_now() + timedelta(minutes=CB_PAUSE_MIN)) if CB_PAUSE_MIN > 0 else None
        _cb_reason = f"{streak} consecutive losses"
        print(f"[ORC] ⚡ Circuit breaker tripped: {_cb_reason}. "
              f"{'Auto-resume in ' + str(CB_PAUSE_MIN) + 'min' if _cb_pause_until else 'Manual re-enable required'}.")
        return

    # Daily loss cap check
    eq = _engine.get_state().get("equity", INITIAL_CAPITAL)
    if _day_open_equity and _day_open_equity > 0:
        daily_drawdown = (_day_open_equity - eq) / _day_open_equity
        if daily_drawdown >= DAILY_LOSS_CAP_PCT:
            _cb_paused = True
            _cb_pause_until = None  # manual re-enable for daily cap
            _cb_reason = f"daily loss cap hit ({daily_drawdown*100:.1f}%)"
            print(f"[ORC] ⚡ Circuit breaker tripped: {_cb_reason}. Manual re-enable required.")


def resume_trading() -> Dict:
    """Called by /orc/resume endpoint. Clears the circuit breaker."""
    global _cb_paused, _cb_pause_until, _cb_reason
    was_paused = _cb_paused
    _cb_paused = False
    _cb_pause_until = None
    _cb_reason = ""
    return {"resumed": was_paused, "state": "active"}


def get_cb_state() -> Dict:
    """Current circuit breaker status for the ORC tab."""
    if not _cb_paused:
        return {"paused": False}
    remaining = None
    if _cb_pause_until:
        secs = int((_cb_pause_until - _now()).total_seconds())
        remaining = max(0, secs)
        if secs <= 0:  # auto-expire
            resume_trading()
            return {"paused": False}
    return {"paused": True, "reason": _cb_reason, "remaining_s": remaining}


# ── RL Shadow CB controls (separate process, for overseer to manage) ──────────
def _check_rl_circuit_breaker() -> None:
    global _rl_cb_paused, _rl_cb_pause_until, _rl_cb_reason, _rl_day_open_equity, _rl_day_open_date
    if not tunables.get("RL_AUTO_PAUSE_ENABLED", True):
        return  # auto-pause disabled — let it run for data collection
    if _rl_cb_paused:
        return
    closed = [t for t in _rl_engine.trades if t.get("is_close") and t.get("pnl") is not None]
    streak = 0
    for t in reversed(closed):
        if t["pnl"] < 0:
            streak += 1
        else:
            break
    if streak >= RL_CONSEC_LOSS_LIMIT:
        _rl_cb_paused = True
        _rl_cb_pause_until = (_now() + timedelta(minutes=RL_CB_PAUSE_MIN)) if RL_CB_PAUSE_MIN > 0 else None
        _rl_cb_reason = f"rl {streak} consecutive losses"
        print(f"[ORC-RL] ⚡ Circuit breaker tripped: {_rl_cb_reason}")
        return
    eq = _rl_engine.get_state().get("equity", INITIAL_CAPITAL)
    today = _now().strftime("%Y-%m-%d")
    if _rl_day_open_date != today:
        _rl_day_open_date = today
        _rl_day_open_equity = eq
    if _rl_day_open_equity and _rl_day_open_equity > 0:
        dd = (_rl_day_open_equity - eq) / _rl_day_open_equity
        if dd >= 0.05:  # 5% daily for RL (tighter tolerance than main)
            _rl_cb_paused = True
            _rl_cb_pause_until = None
            _rl_cb_reason = f"rl daily loss cap ({dd*100:.1f}%)"
            print(f"[ORC-RL] ⚡ Circuit breaker tripped: {_rl_cb_reason}")


def pause_rl_shadow(reason: str = "manual") -> Dict:
    """Overseer or external can pause the RL shadow process."""
    global _rl_cb_paused, _rl_cb_pause_until, _rl_cb_reason
    _rl_cb_paused = True
    _rl_cb_pause_until = None
    _rl_cb_reason = reason
    print(f"[ORC-RL] paused by overseer/external: {reason}")
    return {"paused": True, "reason": reason, "process": "rl"}


def resume_rl_shadow() -> Dict:
    """Clear RL shadow circuit breaker / pause."""
    global _rl_cb_paused, _rl_cb_pause_until, _rl_cb_reason
    was = _rl_cb_paused
    _rl_cb_paused = False
    _rl_cb_pause_until = None
    _rl_cb_reason = ""
    print("[ORC-RL] resumed")
    return {"resumed": was, "state": "active", "process": "rl"}


def get_rl_cb_state() -> Dict:
    if not _rl_cb_paused:
        return {"paused": False, "process": "rl"}
    remaining = None
    if _rl_cb_pause_until:
        secs = int((_rl_cb_pause_until - _now()).total_seconds())
        remaining = max(0, secs)
        if secs <= 0:
            resume_rl_shadow()
            return {"paused": False, "process": "rl"}
    return {"paused": True, "reason": _rl_cb_reason, "remaining_s": remaining, "process": "rl"}


# ── DQ Shadow CB controls ──────────────────────────────────────────────────
def _check_dq_circuit_breaker() -> None:
    global _dq_cb_paused, _dq_cb_pause_until, _dq_cb_reason, _dq_day_open_equity, _dq_day_open_date
    if not tunables.get("DQ_AUTO_PAUSE_ENABLED", True):
        return
    if _dq_cb_paused:
        return
    closed = [t for t in _dq_engine.trades if t.get("is_close") and t.get("pnl") is not None]
    streak = 0
    for t in reversed(closed):
        if t["pnl"] < 0:
            streak += 1
        else:
            break
    if streak >= DQ_CONSEC_LOSS_LIMIT:
        _dq_cb_paused = True
        _dq_cb_pause_until = (_now() + timedelta(minutes=DQ_CB_PAUSE_MIN)) if DQ_CB_PAUSE_MIN > 0 else None
        _dq_cb_reason = f"dq {streak} consecutive losses"
        print(f"[ORC-DQ] Circuit breaker tripped: {_dq_cb_reason}")
        return
    eq = _dq_engine.get_state().get("equity", INITIAL_CAPITAL)
    today = _now().strftime("%Y-%m-%d")
    if _dq_day_open_date != today:
        _dq_day_open_date = today
        _dq_day_open_equity = eq
    if _dq_day_open_equity and _dq_day_open_equity > 0:
        dd = (_dq_day_open_equity - eq) / _dq_day_open_equity
        if dd >= 0.05:
            _dq_cb_paused = True
            _dq_cb_pause_until = None
            _dq_cb_reason = f"dq daily loss cap ({dd*100:.1f}%)"
            print(f"[ORC-DQ] Circuit breaker tripped: {_dq_cb_reason}")


def pause_dq_shadow(reason: str = "manual") -> Dict:
    global _dq_cb_paused, _dq_cb_pause_until, _dq_cb_reason
    _dq_cb_paused = True
    _dq_cb_pause_until = None
    _dq_cb_reason = reason
    print(f"[ORC-DQ] paused by overseer/external: {reason}")
    return {"paused": True, "reason": reason, "process": "dq"}


def resume_dq_shadow() -> Dict:
    global _dq_cb_paused, _dq_cb_pause_until, _dq_cb_reason
    was = _dq_cb_paused
    _dq_cb_paused = False
    _dq_cb_pause_until = None
    _dq_cb_reason = ""
    print("[ORC-DQ] resumed")
    return {"resumed": was, "state": "active", "process": "dq"}


def get_dq_cb_state() -> Dict:
    if not _dq_cb_paused:
        return {"paused": False, "process": "dq"}
    remaining = None
    if _dq_cb_pause_until:
        secs = int((_dq_cb_pause_until - _now()).total_seconds())
        remaining = max(0, secs)
        if secs <= 0:
            resume_dq_shadow()
            return {"paused": False, "process": "dq"}
    return {"paused": True, "reason": _dq_cb_reason, "remaining_s": remaining, "process": "dq"}


def reset_all(initial_capital: float = 10000.0) -> Dict:
    """Reset ALL shadow accounts to $10k fresh state.
    Clears engines, open contexts, circuit breakers, and deletes old CSV/JSONL files.
    Call this via /shadow/reset before starting a new evaluation run."""
    global _engine, _rl_engine, _dq_engine
    global _open_ctx, _last_close
    global _rl_open_ctx, _rl_last_close
    global _dq_open_ctx, _dq_last_close
    global _cb_paused, _cb_pause_until, _cb_reason, _day_open_equity, _day_open_date
    global _rl_cb_paused, _rl_cb_pause_until, _rl_cb_reason, _rl_day_open_equity, _rl_day_open_date
    global _dq_cb_paused, _dq_cb_pause_until, _dq_cb_reason, _dq_day_open_equity, _dq_day_open_date
    global _btc_direction, _btc_confidence
    from datetime import datetime, timezone

    now_str = _now().strftime("%Y%m%d_%H%M%S")

    # 1) Nuke CSV files (rename to .bak so we don't lose data entirely)
    for csv_path in [_CSV, _RL_CSV, _DQ_CSV]:
        if os.path.exists(csv_path):
            bak = csv_path.replace(".csv", f"_{now_str}.bak")
            try:
                os.rename(csv_path, bak)
                print(f"[RESET] archived {csv_path} -> {bak}")
            except Exception as e:
                print(f"[RESET] could not archive {csv_path}: {e}")

    # 2) Nuke JSONL files
    for log_path in [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "shadow_trades.jsonl"),
        _RL_LOG,
        _DQ_LOG,
    ]:
        if os.path.exists(log_path):
            bak = log_path.replace(".jsonl", f"_{now_str}.bak")
            try:
                os.rename(log_path, bak)
                print(f"[RESET] archived {log_path} -> {bak}")
            except Exception as e:
                print(f"[RESET] could not archive {log_path}: {e}")

    # 3) Replace engines with fresh instances
    _engine = PaperTradingEngine(initial_capital=initial_capital)
    _rl_engine = PaperTradingEngine(initial_capital=initial_capital, log_path=_RL_LOG)
    _dq_engine = PaperTradingEngine(initial_capital=initial_capital, log_path=_DQ_LOG)

    # 4) Clear open contexts & cooldown trackers
    _open_ctx.clear()
    _last_close.clear()
    _rl_open_ctx.clear()
    _rl_last_close.clear()
    _dq_open_ctx.clear()
    _dq_last_close.clear()

    # 5) Clear circuit breakers
    _cb_paused = False
    _cb_pause_until = None
    _cb_reason = ""
    _day_open_equity = None
    _day_open_date = None

    _rl_cb_paused = False
    _rl_cb_pause_until = None
    _rl_cb_reason = ""
    _rl_day_open_equity = None
    _rl_day_open_date = None

    _dq_cb_paused = False
    _dq_cb_pause_until = None
    _dq_cb_reason = ""
    _dq_day_open_equity = None
    _dq_day_open_date = None

    # 6) Reset BTC gate
    _btc_direction = "WAIT"
    _btc_confidence = 0.0

    # 7) Wipe SQLite shadow_trades table
    try:
        import db
        db.queue_write("DELETE FROM shadow_trades")
        print(f"[RESET] SQLite shadow_trades table cleared")
    except Exception as e:
        print(f"[RESET] could not clear SQLite: {e}")

    # 8) Archive timestamped CSV archives into a dated subfolder
    orc_dir = os.path.dirname(os.path.abspath(__file__))
    archive_dir = os.path.join(orc_dir, "archived_csv")
    import glob as _glob
    for old_csv in _glob.glob(os.path.join(orc_dir, "shadow_trades_*.csv")):
        try:
            os.makedirs(archive_dir, exist_ok=True)
            dest = os.path.join(archive_dir, os.path.basename(old_csv))
            os.rename(old_csv, dest)
            print(f"[RESET] archived {old_csv} -> {dest}")
        except Exception as e:
            print(f"[RESET] could not archive {old_csv}: {e}")

    print(f"[RESET] All shadow accounts reset to ${initial_capital:,.0f}")
    return {
        "status": "ok",
        "initial_capital": initial_capital,
        "orc_engine": _engine.get_state(),
        "rl_engine": _rl_engine.get_state(),
        "dq_engine": _dq_engine.get_state(),
    }


def _now():
    return datetime.now(timezone.utc)


def _verification_block() -> Dict:
    """Attach rule verification status (math-olympiad verifier) to shadow state.

    Loader is lazy and tolerant — verify/ may be absent, stale, or only
    partially populated. The returned shape matches performance_metrics.py
    so callers (Overseer, /shadow/state) can read it the same way.

    No web, no tools, no solver context — only persisted results.json.
    """
    out: Dict = {"backend": "unknown", "rules": {}, "last_run": None}
    try:
        from verify import store as _vstore
        results = _vstore.load_results()
        out["backend"] = _vstore.current_backend_name()
        out["last_run"] = results.get("last_run")
        for rid in results.get("rules", {}):
            out["rules"][rid] = _vstore.rule_status(rid)
    except Exception as e:
        out["status"] = "verify_unavailable"
        out["error"] = str(e)
    return out


def _append_csv(row: Dict):
    new = not os.path.exists(_CSV)
    try:
        with open(_CSV, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=_MAIN_FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)
    except Exception:
        pass


def _write_episode(coin, direction, pnl, pnl_pct, reason, confidence):
    try:
        _EPISODES.mkdir(parents=True, exist_ok=True)
        ts = _now()
        outcome = "win" if pnl > 0 else "loss"
        f = _EPISODES / (ts.strftime("%Y%m%d_%H%M%S_") + f"{ts.microsecond:06d}_" + coin + ".md")
        f.write_text(
            f"# Episode {ts.isoformat()}\n"
            f"Coin: {coin}\n"
            f"Action: SHADOW {direction} (closed: {reason})\n"
            f"PnL: {pnl_pct:+.3f}%  ({pnl:+.2f} sim)\n"
            f"Signal Confidence: {confidence}\n"
            f"Outcome: {outcome}\n"
            f"Tags: #coin:{coin} #outcome:{outcome} #exit:{reason} #type:shadow_trade\n"
        )
    except Exception:
        pass


def _fear_factor() -> float:
    """Reduce position size after consecutive losses. Never blocks trading.
    -15% per loss streak, floor at 40%. Resets immediately on a win."""
    closed = [t for t in _engine.trades if t.get("is_close") and t.get("pnl") is not None]
    if len(closed) < 2:
        return 1.0
    streak = 0
    for t in reversed(closed):
        if t["pnl"] < 0:
            streak += 1
        else:
            break
    return max(0.4, 1.0 - streak * 0.15)


def _open(coin, direction, price, confidence):
    eq = _engine.get_state()["equity"]
    stop_pct = _dynamic_stop_pct(coin, price)
    # Confidence no longer gates sizing. Flat 1% risk, fear factor still active.
    size = (eq * RISK_PCT * _fear_factor()) / (price * stop_pct) if price else 0.0
    # Coin-specific size reductions (Session 36)
    if direction == "SHORT":
        if coin == "ETH":
            size *= tunables.get("eth_short_size_reduction", 0.7)
        elif coin == "SOL":
            size *= tunables.get("sol_short_size_reduction", 0.7)
    side = "buy" if direction == "LONG" else "sell"
    _engine.submit_order(coin, side, size, price, is_close=False,
                         signal_confidence=confidence, intended_price=price)
    if direction == "LONG":
        stop, tp = price * (1 - stop_pct), price * (1 + TP_PCT)
    else:
        stop, tp = price * (1 + stop_pct), price * (1 - TP_PCT)
    # Scale-out target at 1.5:1 R:R based on widened stop
    scale_rr = tunables.get("scale_out_rr", 1.5)
    scale_target = stop_pct * scale_rr
    _open_ctx[coin] = {"direction": direction, "entry": price, "stop": stop,
                       "tp": tp, "opened": _now().isoformat(), "confidence": confidence,
                       "stop_pct": stop_pct, "scale_target": scale_target}
    return {"state": "opened", "direction": direction, "entry": round(price, 4),
            "stop": round(stop, 4), "tp": round(tp, 4), "size": round(size, 6),
            "stop_pct": round(stop_pct, 4)}


def _close(coin, price, reason, confidence, close_fraction: float = 1.0):
    """Close (or partially scale out) a position. close_fraction=0.5 leaves remainder open (with updated stop in caller)."""
    pos = _engine.position(coin)
    ctx = _open_ctx.get(coin, {})
    if not pos:
        return {"state": "flat"}
    full_size = pos["size"]
    close_size = max(0.0, full_size * float(close_fraction))
    if close_size < 1e-9:
        return {"state": "holding"}
    side = "sell" if pos["side"] == "buy" else "buy"
    rec = _engine.submit_order(coin, side, close_size, price,
                               is_close=True, signal_confidence=confidence,
                               intended_price=price, partial_close=(close_fraction < 0.999))
    pnl = rec.get("pnl") or 0.0
    entry = pos["entry_price"]
    direction = ctx.get("direction", "?")
    # pnl_pct relative to the closed slice
    pnl_pct = (pnl / (entry * close_size) * 100) if entry and close_size else 0.0
    csv_row = {"ts": rec["timestamp"], "close_ts": _now().isoformat() + "Z",
               "coin": coin, "direction": direction,
               "entry": round(entry, 4), "exit": round(rec["price"], 4),
               "pnl": round(pnl, 4), "pnl_pct": round(pnl_pct, 4),
               "reason": reason, "confidence": confidence,
               "win": 1 if pnl > 0 else 0}
    if close_fraction < 0.999:
        csv_row["partial"] = round(close_fraction, 2)
    _append_csv(csv_row)
    try:
        import db
        db.insert_shadow_trade(csv_row)
    except Exception as _dbe:
        if _DEBUG: print(f"[shadow_db] {coin}: {_dbe}")
    is_full = close_fraction >= 0.999
    if is_full:
        _write_episode(coin, direction, pnl, pnl_pct, reason, confidence)
        _open_ctx.pop(coin, None)
        _last_close[coin] = _now()
        _check_circuit_breaker()
        return {"state": "closed", "reason": reason, "direction": direction,
                "pnl": round(pnl, 4), "pnl_pct": round(pnl_pct, 4)}
    else:
        # partial scale: keep ctx, caller will tighten stop for remainder
        return {"state": "scaled", "reason": reason, "pnl": round(pnl, 4), "pnl_pct": round(pnl_pct, 4), "fraction": round(close_fraction, 2)}


def _compute_atr_14(coin: str) -> float:
    """14-period ATR from market_data OHLCV cache. Returns 0.0 if unavailable."""
    try:
        candles = market_data.get_cached_candles(coin, interval="5m", count=15)
        if not candles or len(candles) < 2:
            return 0.0
        trs = []
        prev_c = candles[0]['c']
        for c in candles[1:]:
            h, l, pc = c['h'], c['l'], prev_c
            tr = max(h - l, abs(h - pc), abs(l - pc))
            trs.append(tr)
            prev_c = c['c']
        n = min(14, len(trs))
        return sum(trs[-n:]) / n if n > 0 else 0.0
    except Exception:
        return 0.0


def _dynamic_stop_pct(coin: str, price: float) -> float:
    """Compute widened stop % for a coin: max(2x ATR(14)/price, STOP_PCT), capped at max_risk_pct."""
    atr14 = _compute_atr_14(coin)
    atr_stop_multiple = tunables.get("atr_stop_multiple", 2.0)
    max_risk = tunables.get("max_risk_pct", 0.015)
    stop_pct = max(atr_stop_multiple * atr14 / price if atr14 > 0 else STOP_PCT, STOP_PCT)
    return min(stop_pct, max_risk)


def _realized_vol(prices: list) -> float:
    """Fractional ATR proxy: mean of abs(bar-to-bar % moves) over last VOL_WINDOW bars."""
    import math
    pts = prices[-VOL_WINDOW:] if len(prices) >= 2 else []
    if len(pts) < 2:
        return 1.0   # unknown → don't block
    moves = [abs((pts[i] - pts[i-1]) / pts[i-1]) for i in range(1, len(pts)) if pts[i-1]]
    return sum(moves) / len(moves) if moves else 0.0


def step(coin: str, direction: str, confidence: float,
         price: Optional[float], price_hist: list = None) -> Dict:
    """Drive one shadow cycle for one coin. Call once per signal refresh.

    `direction` LONG/SHORT/WAIT, `confidence` 0..1, `price` live mid (or proxy).
    `price_hist` optional list of recent prices for volatility gate.
    Returns this coin's shadow state for the tab.
    """
    global _day_open_equity, _day_open_date
    if not price or price <= 0:
        return {"state": "no_price"}

    # Live-tunable params (editable from the dashboard, no restart)
    go_conf         = tunables.get("go_conf", GO_CONF)
    cooldown_min    = tunables.get("cooldown_min", COOLDOWN_MIN)
    vol_threshold   = tunables.get("vol_threshold", VOL_THRESHOLD)
    oppose_min_conf = tunables.get("oppose_min_conf", OPPOSE_MIN_CONF)
    profit_guard    = tunables.get("profit_guard_pct", PROFIT_GUARD)

    # Track day-open equity for daily loss cap
    today = _now().strftime("%Y-%m-%d")
    if _day_open_date != today:
        _day_open_date = today
        _day_open_equity = _engine.get_state().get("equity", INITIAL_CAPITAL)

    # Circuit breaker check — auto-expire if time-limited pause has elapsed
    cb = get_cb_state()
    if cb["paused"]:
        return {"state": "circuit_break", "reason": cb.get("reason", ""),
                "remaining_s": cb.get("remaining_s")}

    pos = _engine.position(coin)
    if pos:
        ctx = _open_ctx.get(coin, {})
        d = ctx.get("direction")
        # 1. opposing read — only close if opposing signal meets minimum confidence (now 0.55)
        if direction in ("LONG", "SHORT") and direction != d and confidence >= oppose_min_conf:
            return _close(coin, price, "opposing", confidence)
        # 2. profit guard — move stop to breakeven+0.05% once profit reaches threshold
        pg_active = ctx.get("profit_guard_active", False)
        if not pg_active:
            pnl_pct = ((price - ctx["entry"]) / ctx["entry"]) if d == "LONG" else ((ctx["entry"] - price) / ctx["entry"])
            if pnl_pct >= profit_guard:
                buffer = 1.0005 if d == "LONG" else 0.9995  # 0.05% buffer for fees
                ctx["stop"] = ctx["entry"] * buffer
                ctx["profit_guard_active"] = True

        # 2b. Scale-out at 1.5:1 R:R based on widened stop (Session 36), then deep trail
        # Bank early on runners: scale partial at dynamic target, trail remainder.
        # Goal: maximize realized $ right now instead of waiting for TP.
        pnl_pct = ((price - ctx["entry"]) / ctx["entry"]) if d == "LONG" else ((ctx["entry"] - price) / ctx["entry"])
        scale_level = ctx.get("scale_target", tunables.get("scale_out_level_pct", 0.02))
        scale_frac = tunables.get("scale_out_fraction", 0.5)
        deep_full = tunables.get("deep_full_close_pct", 0.06)

        # Scale out once (bank 50% at dynamic target) then trail the rest
        if not ctx.get("scaled_out") and pnl_pct >= scale_level:
            print(f"[MONEY-GREEDY] {coin} scale_out at pnl_pct={pnl_pct:.4f} (target={scale_level:.4f})")
            res = _close(coin, price, "scale_out", ctx.get("confidence"), close_fraction=scale_frac)
            if res.get("state") == "scaled":
                ctx["scaled_out"] = True
                # tighten stop for remainder aggressively
                buffer = 1.0008 if d == "LONG" else 0.9992
                ctx["stop"] = ctx["entry"] * buffer
            # continue to trail check below for remainder in this tick or next

        # Deep trail (activates on guard or 3%+; tighter deeper)
        if pg_active or pnl_pct > 0.03:
            trail = tunables.get("deep_profit_trail_pct", 0.003)
            effective_trail = max(0.001, trail - (pnl_pct - 0.03) * 0.05) if pnl_pct > 0.05 else trail
            if d == "LONG":
                trailed_stop = price * (1 - effective_trail)
                ctx["stop"] = max(ctx.get("stop", 0), trailed_stop)
            else:
                trailed_stop = price * (1 + effective_trail)
                ctx["stop"] = min(ctx.get("stop", 999999), trailed_stop)

        # Hard greedy full close on monster runner (optional param)
        if deep_full > 0 and pnl_pct >= deep_full:
            print(f"[MONEY-GREEDY] {coin} deep_full_close at pnl_pct={pnl_pct:.4f}")
            return _close(coin, price, "deep_full_close", ctx.get("confidence"))

        # 3. hard stop (trail/guard-adjusted) with widened ATR override (Session 36)
        current_stop_hit = (d == "LONG" and price <= ctx.get("stop", price)) or \
                           (d == "SHORT" and price >= ctx.get("stop", price))
        if current_stop_hit:
            widened_stop_pct = ctx.get("stop_pct", STOP_PCT)
            widened_breach = (d == "LONG" and price <= ctx["entry"] * (1 - widened_stop_pct)) or \
                             (d == "SHORT" and price >= ctx["entry"] * (1 + widened_stop_pct))
            # Stop hit — close immediately
            print(f"[EXIT] {coin} stop at pnl_pct={pnl_pct:.4f}")
            return _close(coin, price, "stop", ctx.get("confidence"))
        # 4. take profit
        if (d == "LONG" and price >= ctx["tp"]) or (d == "SHORT" and price <= ctx["tp"]):
            return _close(coin, price, "take_profit", ctx.get("confidence"))
        # 5. time limit
        try:
            opened = datetime.fromisoformat(ctx["opened"].replace('Z', '+00:00'))
            if (_now() - opened).total_seconds() >= TIME_LIMIT_MIN * 60:
                return _close(coin, price, "time_limit", ctx.get("confidence"))
        except Exception:
            pass
        # else hold
        unreal = ((price - ctx["entry"]) if d == "LONG" else (ctx["entry"] - price)) * pos["size"]
        return {"state": "holding", "direction": d, "entry": round(ctx["entry"], 4),
                "stop": round(ctx["stop"], 4), "tp": round(ctx["tp"], 4),
                "unrealized": round(unreal, 4),
                "scaled_out": bool(ctx.get("scaled_out"))}

    # ── Entry gates (flat only) ──────────────────────────────────────────────

    # Cooldown
    last = _last_close.get(coin)
    if last and (_now() - last).total_seconds() < cooldown_min * 60:
        return {"state": "cooldown", "remaining_s": int(cooldown_min * 60 - (_now() - last).total_seconds())}

    # Time-of-day gate — block entries during thin overnight hours
    utc_hour = _now().hour
    if utc_hour not in ALLOWED_HOURS_UTC:
        return {"state": "time_gate", "utc_hour": utc_hour}

    # Max concurrent positions gate
    open_count = sum(1 for c in ("BTC", "ETH", "SOL") if _engine.position(c))
    if open_count >= MAX_CONCURRENT:
        return {"state": "max_pos", "open": open_count, "max": MAX_CONCURRENT}

    # Correlation cap — only 1 of ETH/SOL can be open at a time
    if coin in CORR_GROUP:
        for peer in CORR_GROUP:
            if peer != coin and _engine.position(peer):
                return {"state": "corr_gate", "blocked_by": peer}

    # BTC gate: block ETH/SOL entries when BTC has no clear direction
    if coin in ("ETH", "SOL") and _btc_direction == "WAIT":
        return {"state": "btc_gate", "btc_dir": _btc_direction, "btc_conf": round(_btc_confidence, 3)}

    # Volatility gate — block if market too flat to reach TP
    if price_hist and len(price_hist) >= 4:
        rvol = _realized_vol(price_hist)
        if rvol < vol_threshold:
            return {"state": "vol_gate", "rvol": round(rvol, 6), "threshold": vol_threshold}

    if direction in ("LONG", "SHORT") and confidence >= go_conf:
        return _open(coin, direction, price, confidence)
    return {"state": "flat"}


def get_state() -> Dict:
    """Full shadow snapshot for /shadow/state and the monitor tab."""
    st = _engine.get_state()
    st["open_context"] = _open_ctx
    # consecutive loss streak + current fear factor
    closed = [t for t in _engine.trades if t.get("is_close") and t.get("pnl") is not None]
    streak = 0
    for t in reversed(closed):
        if t["pnl"] < 0:
            streak += 1
        else:
            break
    st["consec_losses"] = streak
    st["fear_factor"] = round(_fear_factor(), 2)
    st["circuit_breaker"] = get_cb_state()
    st["rules"] = {"go_conf": GO_CONF, "oppose_min_conf": tunables.get("oppose_min_conf", OPPOSE_MIN_CONF),
                   "stop_pct": "dynamic (ATR(14)*2, cap 1.5%)",
                   "tp_pct": TP_PCT,
                   "time_limit_min": TIME_LIMIT_MIN, "risk_pct": RISK_PCT,
                   "max_concurrent": MAX_CONCURRENT, "vol_threshold": VOL_THRESHOLD,
                   "allowed_hours_utc": sorted(ALLOWED_HOURS_UTC),
                   "profit_guard_pct": tunables.get("profit_guard_pct", PROFIT_GUARD),
                   "deep_profit_trail_pct": tunables.get("deep_profit_trail_pct", 0.003),
                   "scale_out_rr": tunables.get("scale_out_rr", 1.5),
                   "scale_out_level_pct": tunables.get("scale_out_level_pct", 0.02),
                   "scale_out_fraction": tunables.get("scale_out_fraction", 0.5),
                   "deep_full_close_pct": tunables.get("deep_full_close_pct", 0.06),
                   "atr_stop_multiple": tunables.get("atr_stop_multiple", 2.0),
                   "max_risk_pct": tunables.get("max_risk_pct", 0.015),
                   "time_exit_hours": tunables.get("time_exit_hours", 4),
                   "time_exit_min_profit": tunables.get("time_exit_min_profit", 0.003),
                   "coin_size_reductions": {"ETH_SHORT": tunables.get("eth_short_size_reduction", 0.7), "SOL_SHORT": tunables.get("sol_short_size_reduction", 0.7)},
                   "verification_status": _verification_block(),
                   "note": "Session 36: Dynamic ATR-based stops (2x ATR14, cap 1.5%). Scale-out at 1.5:1 R:R. rl_wait killed, replaced by time-based exit. rl_policy demoted to advisory (no close on profit). Confidence removed from sizing. ETH/SOL shorts -30% size."}
    st["positions"] = [
        {"coin": c, **ctx}
        for c, ctx in _open_ctx.items()
    ]
    # Money-greedy metrics snapshot (live in /shadow/state)
    try:
        from orc import performance_metrics as _pm
        st["money_metrics"] = _pm.money_metrics(rl=False)
        st["recent_perf"] = _pm.recent_performance(30)
    except Exception:
        pass
    # Placeholders for Dir 1 (game) + Dir 2 (verify) — will be filled when delegates deliver or by direct work below
    st.setdefault("game_state", None)
    st.setdefault("verification_status", None)
    return st


# =============================================================================
# RL SHADOW PROGRAMME (orc RL on live candles, NO real execution)
# Separate book so the RL policy can generate shadow trades + experience
# on live market data for training / evaluation. Respects its own reads.
# =============================================================================

_RL_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rl_shadow_trades.csv")
_RL_LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rl_shadow_trades.jsonl")

_rl_engine = PaperTradingEngine(initial_capital=INITIAL_CAPITAL, log_path=_RL_LOG)
_rl_open_ctx: Dict[str, Dict] = {}
_rl_last_close: Dict[str, datetime] = {}

# =============================================================================
# DQ SHADOW PROGRAMME (DiffQuant on 15-min candles, NO real execution)
# Separate book from PPO RL so DiffQuant can be evaluated independently.
# BTC-only (model trained on BTC-centric features).
# =============================================================================

_DQ_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dq_shadow_trades.csv")
_DQ_LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dq_shadow_trades.jsonl")

_dq_engine = PaperTradingEngine(initial_capital=INITIAL_CAPITAL, log_path=_DQ_LOG)
_dq_open_ctx: Dict[str, Dict] = {}
_dq_last_close: Dict[str, datetime] = {}
_dq_cb_paused = False
_dq_cb_pause_until: Optional[datetime] = None
_dq_cb_reason = ""
_dq_day_open_equity = 0.0


def _rl_fear_factor() -> float:
    """Simple fear for RL book (based on its own closed trades)."""
    closed = [t for t in _rl_engine.trades if t.get("is_close") and t.get("pnl") is not None]
    if len(closed) < 2:
        return 1.0
    streak = 0
    for t in reversed(closed):
        if t["pnl"] < 0:
            streak += 1
        else:
            break
    return max(0.4, 1.0 - streak * 0.15)


def _dq_fear_factor() -> float:
    """Simple fear for DQ book (based on its own closed trades)."""
    closed = [t for t in _dq_engine.trades if t.get("is_close") and t.get("pnl") is not None]
    if len(closed) < 2:
        return 1.0
    streak = 0
    for t in reversed(closed):
        if t["pnl"] < 0:
            streak += 1
        else:
            break
    return max(0.4, 1.0 - streak * 0.15)


def _rl_append_csv(row: Dict):
    new = not os.path.exists(_RL_CSV)
    try:
        with open(_RL_CSV, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=_RL_FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)
    except Exception:
        pass


def _dq_append_csv(row: Dict):
    new = not os.path.exists(_DQ_CSV)
    try:
        with open(_DQ_CSV, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=_RL_FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)
    except Exception:
        pass


def _rl_open(coin, direction, price, confidence):
    eq = _rl_engine.get_state()["equity"]
    stop_pct = _dynamic_stop_pct(coin, price)
    size = (eq * RISK_PCT * _rl_fear_factor()) / (price * stop_pct) if price and price > 0 else 0.0
    if direction == "SHORT":
        if coin == "ETH":
            size *= tunables.get("eth_short_size_reduction", 0.7)
        elif coin == "SOL":
            size *= tunables.get("sol_short_size_reduction", 0.7)
    side = "buy" if direction == "LONG" else "sell"
    _rl_engine.submit_order(coin, side, size, price, is_close=False,
                            signal_confidence=confidence, intended_price=price, source="rl")
    if direction == "LONG":
        stop, tp = price * (1 - stop_pct), price * (1 + TP_PCT)
    else:
        stop, tp = price * (1 + stop_pct), price * (1 - TP_PCT)
    scale_rr = tunables.get("scale_out_rr", 1.5)
    scale_target = stop_pct * scale_rr
    _rl_open_ctx[coin] = {"direction": direction, "entry": price, "stop": stop,
                          "tp": tp, "opened": _now().isoformat(), "confidence": confidence,
                          "stop_pct": stop_pct, "scale_target": scale_target}
    return {"state": "opened", "direction": direction, "entry": round(price, 4),
            "stop": round(stop, 4), "tp": round(tp, 4), "size": round(size, 6),
            "stop_pct": round(stop_pct, 4), "source": "rl"}


def _rl_close(coin, price, reason, confidence, close_fraction: float = 1.0):
    """RL book partial/full close (same partial support for scale)."""
    pos = _rl_engine.position(coin)
    ctx = _rl_open_ctx.get(coin, {})
    if not pos:
        return {"state": "flat", "source": "rl"}
    full_size = pos["size"]
    close_size = max(0.0, full_size * float(close_fraction))
    if close_size < 1e-9:
        return {"state": "holding", "source": "rl"}
    side = "sell" if pos["side"] == "buy" else "buy"
    rec = _rl_engine.submit_order(coin, side, close_size, price,
                                  is_close=True, signal_confidence=confidence,
                                  intended_price=price, source="rl", partial_close=(close_fraction < 0.999))
    pnl = rec.get("pnl") or 0.0
    entry = pos["entry_price"]
    direction = ctx.get("direction", "?")
    pnl_pct = (pnl / (entry * close_size) * 100) if entry and close_size else 0.0
    csv_row = {"ts": rec["timestamp"], "close_ts": _now().isoformat() + "Z",
               "coin": coin, "direction": direction,
               "entry": round(entry, 4), "exit": round(rec["price"], 4),
               "pnl": round(pnl, 4), "pnl_pct": round(pnl_pct, 4),
               "reason": reason, "confidence": confidence,
               "win": 1 if pnl > 0 else 0, "source": "rl"}
    if close_fraction < 0.999:
        csv_row["partial"] = round(close_fraction, 2)
    _rl_append_csv(csv_row)
    try:
        import db
        db.insert_shadow_trade(csv_row)
    except Exception:
        pass
    is_full = close_fraction >= 0.999
    if is_full:
        _write_episode(coin, direction, pnl, pnl_pct, "rl_" + reason, confidence)
        _rl_open_ctx.pop(coin, None)
        _rl_last_close[coin] = _now()
        _check_rl_circuit_breaker()
        return {"state": "closed", "reason": reason, "direction": direction,
                "pnl": round(pnl, 4), "pnl_pct": round(pnl_pct, 4), "source": "rl"}
    else:
        return {"state": "scaled", "reason": reason, "pnl": round(pnl, 4), "pnl_pct": round(pnl_pct, 4), "fraction": round(close_fraction, 2), "source": "rl"}


def rl_step(coin: str, direction: str, confidence: float,
            price: Optional[float], price_hist: list = None) -> Dict:
    """Drive one shadow cycle using the orc RL policy's live read on live price.

    The RL policy decides direction from live 1h candles (via rl_reader).
    This feeds it into paper execution (no Alpaca, no real money).
    Exits: policy flip to WAIT/opposite, or shared risk exits (stop/tp/time/profit_guard).
    Separate ledger: rl_shadow_trades.* so we can analyse RL live performance independently.
    Respects its own circuit breaker (overseer can pause this process).
    """
    if not price or price <= 0:
        return {"state": "no_price", "source": "rl"}

    # RL-specific circuit breaker (separate from main orc)
    cb = get_rl_cb_state()
    if cb["paused"]:
        return {"state": "circuit_break", "reason": cb.get("reason", ""), "source": "rl", "process": "rl"}

    go_conf = tunables.get("rl_go_conf", 0.40)
    cooldown_min = tunables.get("cooldown_min", COOLDOWN_MIN)
    profit_guard = tunables.get("profit_guard_pct", PROFIT_GUARD)

    # cooldown per-coin for RL book
    last = _rl_last_close.get(coin)
    if last and (_now() - last).total_seconds() < cooldown_min * 60:
        return {"state": "cooldown", "remaining_s": int(cooldown_min * 60 - (_now() - last).total_seconds()), "source": "rl"}

    pos = _rl_engine.position(coin)
    if pos:
        ctx = _rl_open_ctx.get(coin, {})
        d = ctx.get("direction")
        current_pnl_pct = ((price - ctx["entry"]) / ctx["entry"]) if d == "LONG" else ((ctx["entry"] - price) / ctx["entry"]) if ctx else 0.0

        # === RL POLICY EXIT OVERRIDES (Session 36) ===
        # Rule: rl_wait is DEAD. Replace with time-based exit.
        # Rule: rl_policy is ADVISORY. Do not close profitable positions.
        if direction in ("LONG", "SHORT", "WAIT") and direction != d:
            if direction == "WAIT":
                # rl_wait is dead. Use time-based rule instead.
                try:
                    opened = datetime.fromisoformat(ctx["opened"])
                    hours_open = (_now() - opened).total_seconds() / 3600.0
                    time_exit_hours = tunables.get("time_exit_hours", 4)
                    time_exit_min_profit = tunables.get("time_exit_min_profit", 0.003)
                    if hours_open >= time_exit_hours and current_pnl_pct < time_exit_min_profit:
                        print(f"[S36] {coin} time_exit at {hours_open:.1f}h pnl={current_pnl_pct:.4f} (replaced rl_wait)")
                        return _rl_close(coin, price, "time_exit", confidence)
                except Exception:
                    pass
                # Otherwise: rl_wait is ignored. Let the position run.
                print(f"[S36] {coin} rl_wait suppressed (pnl={current_pnl_pct:.4f}, using trail)")
            else:
                # rl_policy flipped to opposite side.
                if current_pnl_pct > 0:
                    # Position is profitable: override with rl_deep_trail, do NOT close.
                    print(f"[S36] {coin} rl_policy suppressed (profitable pnl={current_pnl_pct:.4f}, using trail)")
                else:
                    # Losing position: only close if at widened stop. Otherwise let trail handle.
                    stop_level = ctx.get("stop", 0)
                    widened_stop_hit = (d == "LONG" and price <= stop_level) or (d == "SHORT" and price >= stop_level)
                    if widened_stop_hit:
                        print(f"[S36] {coin} rl_policy exit at widened stop (pnl={current_pnl_pct:.4f})")
                        return _rl_close(coin, price, "rl_policy", confidence)
                    else:
                        print(f"[S36] {coin} rl_policy suppressed (losing but inside widened stop, pnl={current_pnl_pct:.4f})")

        # risk management exits + money-greedy scale/trail (RL book)
        if ctx:
            pg_active = ctx.get("profit_guard_active", False)
            if not pg_active:
                pnl_pct = ((price - ctx["entry"]) / ctx["entry"]) if d == "LONG" else ((ctx["entry"] - price) / ctx["entry"])
                if pnl_pct >= profit_guard:
                    buffer = 1.0005 if d == "LONG" else 0.9995
                    ctx["stop"] = ctx["entry"] * buffer
                    ctx["profit_guard_active"] = True

            pnl_pct = ((price - ctx["entry"]) / ctx["entry"]) if d == "LONG" else ((ctx["entry"] - price) / ctx["entry"])
            scale_level = ctx.get("scale_target", tunables.get("scale_out_level_pct", 0.02))
            scale_frac = tunables.get("scale_out_fraction", 0.5)
            deep_full = tunables.get("deep_full_close_pct", 0.06)

            if not ctx.get("scaled_out") and pnl_pct >= scale_level:
                print(f"[MONEY-GREEDY] {coin} rl_scale_out at pnl_pct={pnl_pct:.4f} (target={scale_level:.4f})")
                res = _rl_close(coin, price, "rl_scale_out", ctx.get("confidence", confidence), close_fraction=scale_frac)
                if res.get("state") == "scaled":
                    ctx["scaled_out"] = True
                    buffer = 1.0008 if d == "LONG" else 0.9992
                    ctx["stop"] = ctx["entry"] * buffer

            # Deep trail (RL book)
            if pg_active or pnl_pct > 0.03:
                trail = tunables.get("deep_profit_trail_pct", 0.003)
                if d == "LONG":
                    trailed_stop = price * (1 - trail)
                    ctx["stop"] = max(ctx.get("stop", 0), trailed_stop)
                else:
                    trailed_stop = price * (1 + trail)
                    ctx["stop"] = min(ctx.get("stop", 999999), trailed_stop)

            if deep_full > 0 and pnl_pct >= deep_full:
                print(f"[MONEY-GREEDY] {coin} rl_deep_full_close at pnl_pct={pnl_pct:.4f}")
                return _rl_close(coin, price, "rl_deep_full_close", ctx.get("confidence", confidence))

            # Stop check with widened ATR override (Session 36)
            widened_stop_pct = ctx.get("stop_pct", STOP_PCT)
            widened_breach = (d == "LONG" and price <= ctx["entry"] * (1 - widened_stop_pct)) or \
                             (d == "SHORT" and price >= ctx["entry"] * (1 + widened_stop_pct))
            current_stop_hit = (d == "LONG" and price <= ctx.get("stop", price)) or \
                               (d == "SHORT" and price >= ctx.get("stop", price))
            if current_stop_hit:
                # If price is still inside the widened ATR stop, override to deep_trail
                # RL stop hit - close immediately
                print(f"[EXIT] {coin} rl_stop at pnl_pct={pnl_pct:.4f}")
                return _rl_close(coin, price, "rl_stop", ctx.get("confidence", confidence))
            if (d == "LONG" and price >= ctx.get("tp", price)) or (d == "SHORT" and price <= ctx.get("tp", price)):
                return _rl_close(coin, price, "take_profit", ctx.get("confidence", confidence))
            try:
                opened = datetime.fromisoformat(ctx["opened"])
                if (_now() - opened).total_seconds() >= TIME_LIMIT_MIN * 60:
                    return _rl_close(coin, price, "time_limit", ctx.get("confidence", confidence))
            except Exception:
                pass

        unreal = ((price - ctx["entry"]) if d == "LONG" else (ctx["entry"] - price)) * pos.get("size", 0)
        return {"state": "holding", "direction": d, "entry": round(ctx["entry"], 4),
                "stop": round(ctx.get("stop", 0), 4), "tp": round(ctx.get("tp", 0), 4),
                "unrealized": round(unreal, 4), "source": "rl", "scaled_out": bool(ctx.get("scaled_out"))}

    # Entry: only on RL non-WAIT above its go_conf
    if direction in ("LONG", "SHORT") and confidence >= go_conf:
        return _rl_open(coin, direction, price, confidence)
    return {"state": "flat", "source": "rl"}


def get_rl_shadow_state() -> Dict:
    """RL shadow snapshot (separate from main Samwise shadow)."""
    st = _rl_engine.get_state()
    st["open_context"] = _rl_open_ctx
    st["source"] = "rl"
    closed = [t for t in _rl_engine.trades if t.get("is_close") and t.get("pnl") is not None]
    streak = 0
    for t in reversed(closed):
        if t["pnl"] < 0:
            streak += 1
        else:
            break
    st["consec_losses"] = streak
    st["fear_factor"] = round(_rl_fear_factor(), 2)
    st["circuit_breaker"] = get_rl_cb_state()
    st["rules"] = {
        "rl_go_conf": tunables.get("rl_go_conf", 0.40),
        "stop_pct": "dynamic (ATR(14)*2, cap 1.5%)",
        "tp_pct": TP_PCT,
        "time_limit_min": TIME_LIMIT_MIN,
        "deep_profit_trail_pct": tunables.get("deep_profit_trail_pct", 0.003),
        "scale_out_rr": tunables.get("scale_out_rr", 1.5),
        "scale_out_level_pct": tunables.get("scale_out_level_pct", 0.02),
        "scale_out_fraction": tunables.get("scale_out_fraction", 0.5),
        "deep_full_close_pct": tunables.get("deep_full_close_pct", 0.06),
        "atr_stop_multiple": tunables.get("atr_stop_multiple", 2.0),
        "max_risk_pct": tunables.get("max_risk_pct", 0.015),
        "time_exit_hours": tunables.get("time_exit_hours", 4),
        "time_exit_min_profit": tunables.get("time_exit_min_profit", 0.003),
        "coin_size_reductions": {"ETH_SHORT": tunables.get("eth_short_size_reduction", 0.7), "SOL_SHORT": tunables.get("sol_short_size_reduction", 0.7)},
        "note": "Session 36: Dynamic ATR-based stops. Scale-out at 1.5:1 R:R. rl_wait killed -> time_exit. rl_policy advisory (no close on profit). Confidence removed from sizing. ETH/SOL shorts -30%."
    }
    st["positions"] = [{"coin": c, **ctx} for c, ctx in _rl_open_ctx.items()]
    try:
        from orc import performance_metrics as _pm
        st["money_metrics"] = _pm.money_metrics(rl=True)
        st["recent_perf"] = _pm.recent_rl_shadow_performance(20)
    except Exception:
        pass
    # Placeholders for Dir 1 (game) + Dir 2 (verify)
    st.setdefault("game_state", None)
    st.setdefault("verification_status", None)
    return st


# =============================================================================
# DQ SHADOW — open / close / step (mirrors RL but with isolated engine)
# BTC-only: DiffQuant model trained on BTC-centric 15-min features.
# =============================================================================

def _dq_open(coin, direction, price, confidence):
    eq = _dq_engine.get_state()["equity"]
    stop_pct = _dynamic_stop_pct(coin, price)
    size = (eq * RISK_PCT * _dq_fear_factor()) / (price * stop_pct) if price and price > 0 else 0.0
    side = "buy" if direction == "LONG" else "sell"
    _dq_engine.submit_order(coin, side, size, price, is_close=False,
                            signal_confidence=confidence, intended_price=price, source="dq")
    if direction == "LONG":
        stop, tp = price * (1 - stop_pct), price * (1 + TP_PCT)
    else:
        stop, tp = price * (1 + stop_pct), price * (1 - TP_PCT)
    scale_rr = tunables.get("scale_out_rr", 1.5)
    scale_target = stop_pct * scale_rr
    _dq_open_ctx[coin] = {"direction": direction, "entry": price, "stop": stop,
                          "tp": tp, "opened": _now().isoformat(), "confidence": confidence,
                          "stop_pct": stop_pct, "scale_target": scale_target}
    return {"state": "opened", "direction": direction, "entry": round(price, 4),
            "stop": round(stop, 4), "tp": round(tp, 4), "size": round(size, 6),
            "stop_pct": round(stop_pct, 4), "source": "dq"}


def _dq_close(coin, price, reason, confidence, close_fraction: float = 1.0):
    pos = _dq_engine.position(coin)
    ctx = _dq_open_ctx.get(coin, {})
    if not pos:
        return {"state": "flat", "source": "dq"}
    full_size = pos["size"]
    close_size = max(0.0, full_size * float(close_fraction))
    if close_size < 1e-9:
        return {"state": "holding", "source": "dq"}
    side = "sell" if pos["side"] == "buy" else "buy"
    rec = _dq_engine.submit_order(coin, side, close_size, price,
                                  is_close=True, signal_confidence=confidence,
                                  intended_price=price, source="dq", partial_close=(close_fraction < 0.999))
    pnl = rec.get("pnl") or 0.0
    entry = pos["entry_price"]
    direction = ctx.get("direction", "?")
    pnl_pct = (pnl / (entry * close_size) * 100) if entry and close_size else 0.0
    csv_row = {"ts": rec["timestamp"], "close_ts": _now().isoformat() + "Z",
               "coin": coin, "direction": direction,
               "entry": round(entry, 4), "exit": round(rec["price"], 4),
               "pnl": round(pnl, 4), "pnl_pct": round(pnl_pct, 4),
               "reason": reason, "confidence": confidence,
               "win": 1 if pnl > 0 else 0, "source": "dq"}
    if close_fraction < 0.999:
        csv_row["partial"] = round(close_fraction, 2)
    _dq_append_csv(csv_row)
    try:
        import db
        db.insert_shadow_trade(csv_row)
    except Exception:
        pass
    is_full = close_fraction >= 0.999
    if is_full:
        _write_episode(coin, direction, pnl, pnl_pct, "dq_" + reason, confidence)
        _dq_open_ctx.pop(coin, None)
        _dq_last_close[coin] = _now()
        _check_dq_circuit_breaker()
        return {"state": "closed", "reason": reason, "direction": direction,
                "pnl": round(pnl, 4), "pnl_pct": round(pnl_pct, 4), "source": "dq"}
    else:
        return {"state": "scaled", "reason": reason, "pnl": round(pnl, 4), "pnl_pct": round(pnl_pct, 4), "fraction": round(close_fraction, 2), "source": "dq"}


def dq_step(coin: str, direction: str, confidence: float,
            price: Optional[float], price_hist: list = None) -> Dict:
    """Drive one shadow cycle using DiffQuant's live read on 15-min candles.
    BTC-only. Separate ledger: dq_shadow_trades.* for independent evaluation.
    """
    if not price or price <= 0:
        return {"state": "no_price", "source": "dq"}

    cb = get_dq_cb_state()
    if cb["paused"]:
        return {"state": "circuit_break", "reason": cb.get("reason", ""), "source": "dq", "process": "dq"}

    go_conf = tunables.get("dq_go_conf", 0.15)
    cooldown_min = tunables.get("cooldown_min", COOLDOWN_MIN)
    profit_guard = tunables.get("profit_guard_pct", PROFIT_GUARD)

    last = _dq_last_close.get(coin)
    if last and (_now() - last).total_seconds() < cooldown_min * 60:
        return {"state": "cooldown", "remaining_s": int(cooldown_min * 60 - (_now() - last).total_seconds()), "source": "dq"}

    pos = _dq_engine.position(coin)
    if pos:
        ctx = _dq_open_ctx.get(coin, {})
        d = ctx.get("direction")
        current_pnl_pct = ((price - ctx["entry"]) / ctx["entry"]) if d == "LONG" else ((ctx["entry"] - price) / ctx["entry"]) if ctx else 0.0

        if ctx:
            pg_active = ctx.get("profit_guard_active", False)
            if not pg_active:
                pnl_pct = ((price - ctx["entry"]) / ctx["entry"]) if d == "LONG" else ((ctx["entry"] - price) / ctx["entry"])
                if pnl_pct >= profit_guard:
                    buffer = 1.0005 if d == "LONG" else 0.9995
                    ctx["stop"] = ctx["entry"] * buffer
                    ctx["profit_guard_active"] = True

            pnl_pct = ((price - ctx["entry"]) / ctx["entry"]) if d == "LONG" else ((ctx["entry"] - price) / ctx["entry"])
            scale_level = ctx.get("scale_target", tunables.get("scale_out_level_pct", 0.02))
            scale_frac = tunables.get("scale_out_fraction", 0.5)
            deep_full = tunables.get("deep_full_close_pct", 0.06)

            if not ctx.get("scaled_out") and pnl_pct >= scale_level:
                print(f"[MONEY-GREEDY] {coin} dq_scale_out at pnl_pct={pnl_pct:.4f}")
                res = _dq_close(coin, price, "dq_scale_out", ctx.get("confidence", confidence), close_fraction=scale_frac)
                if res.get("state") == "scaled":
                    ctx["scaled_out"] = True
                    buffer = 1.0008 if d == "LONG" else 0.9992
                    ctx["stop"] = ctx["entry"] * buffer

            if pg_active or pnl_pct > 0.03:
                trail = tunables.get("deep_profit_trail_pct", 0.003)
                if d == "LONG":
                    trailed_stop = price * (1 - trail)
                    ctx["stop"] = max(ctx.get("stop", 0), trailed_stop)
                else:
                    trailed_stop = price * (1 + trail)
                    ctx["stop"] = min(ctx.get("stop", 999999), trailed_stop)

            if deep_full > 0 and pnl_pct >= deep_full:
                print(f"[MONEY-GREEDY] {coin} dq_deep_full_close at pnl_pct={pnl_pct:.4f}")
                return _dq_close(coin, price, "dq_deep_full_close", ctx.get("confidence", confidence))

            widened_stop_pct = ctx.get("stop_pct", STOP_PCT)
            widened_breach = (d == "LONG" and price <= ctx["entry"] * (1 - widened_stop_pct)) or \
                             (d == "SHORT" and price >= ctx["entry"] * (1 + widened_stop_pct))
            current_stop_hit = (d == "LONG" and price <= ctx.get("stop", price)) or \
                               (d == "SHORT" and price >= ctx.get("stop", price))
            if current_stop_hit:
                # DQ stop hit - close immediately
                print(f"[EXIT] {coin} dq_stop at pnl_pct={pnl_pct:.4f}")
                return _dq_close(coin, price, "dq_stop", ctx.get("confidence", confidence))
            if (d == "LONG" and price >= ctx.get("tp", price)) or (d == "SHORT" and price <= ctx.get("tp", price)):
                return _dq_close(coin, price, "dq_take_profit", ctx.get("confidence", confidence))
            try:
                opened = datetime.fromisoformat(ctx["opened"])
                if (_now() - opened).total_seconds() >= TIME_LIMIT_MIN * 60:
                    return _dq_close(coin, price, "dq_time_limit", ctx.get("confidence", confidence))
            except Exception:
                pass

        unreal = ((price - ctx["entry"]) if d == "LONG" else (ctx["entry"] - price)) * pos.get("size", 0)
        return {"state": "holding", "direction": d, "entry": round(ctx["entry"], 4),
                "stop": round(ctx.get("stop", 0), 4), "tp": round(ctx.get("tp", 0), 4),
                "unrealized": round(unreal, 4), "source": "dq", "scaled_out": bool(ctx.get("scaled_out"))}

    if direction in ("LONG", "SHORT") and confidence >= go_conf:
        return _dq_open(coin, direction, price, confidence)
    return {"state": "flat", "source": "dq"}


def get_dq_shadow_state() -> Dict:
    """DQ shadow snapshot (separate from RL shadow)."""
    st = _dq_engine.get_state()
    st["open_context"] = _dq_open_ctx
    st["source"] = "dq"
    closed = [t for t in _dq_engine.trades if t.get("is_close") and t.get("pnl") is not None]
    streak = 0
    for t in reversed(closed):
        if t["pnl"] < 0:
            streak += 1
        else:
            break
    st["consec_losses"] = streak
    st["fear_factor"] = round(_dq_fear_factor(), 2)
    st["circuit_breaker"] = get_dq_cb_state()
    st["rules"] = {
        "dq_go_conf": tunables.get("dq_go_conf", 0.15),
        "stop_pct": "dynamic (ATR(14)*2, cap 1.5%)",
        "tp_pct": TP_PCT,
        "time_limit_min": TIME_LIMIT_MIN,
        "deep_profit_trail_pct": tunables.get("deep_profit_trail_pct", 0.003),
        "scale_out_rr": tunables.get("scale_out_rr", 1.5),
        "scale_out_level_pct": tunables.get("scale_out_level_pct", 0.02),
        "scale_out_fraction": tunables.get("scale_out_fraction", 0.5),
        "deep_full_close_pct": tunables.get("deep_full_close_pct", 0.06),
        "atr_stop_multiple": tunables.get("atr_stop_multiple", 2.0),
        "max_risk_pct": tunables.get("max_risk_pct", 0.015),
        "time_exit_hours": tunables.get("time_exit_hours", 4),
        "time_exit_min_profit": tunables.get("time_exit_min_profit", 0.003),
        "note": "DQ shadow: BTC-only, DiffQuant (LSTM32) on 15-min data. go_conf=0.15 (hysteresis lower bound)."
    }
    st["positions"] = [{"coin": c, **ctx} for c, ctx in _dq_open_ctx.items()]
    try:
        from orc import performance_metrics as _pm
        st["money_metrics"] = _pm.money_metrics(rl=False, log_path=_DQ_LOG)
        st["recent_perf"] = _pm.recent_performance(20, log_path=str(_DQ_LOG))
    except Exception:
        pass
    st.setdefault("game_state", None)
    st.setdefault("verification_status", None)
    return st
