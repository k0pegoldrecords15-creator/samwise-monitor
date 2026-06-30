"""
trade_watcher.py — Backend observer for ORC open positions + RL current signals + RL shadow trading.

Now tracks TWO separate shadow books:
- Main "Orc" (Samwise signals driven) via shadow_feeder.get_state()
- RL shadow (PPO policy driven on live candles) via shadow_feeder.get_rl_shadow_state()

Server-side only. Import and call from routes, overseer, or Telegram notifier.

Usage:
    from trade_watcher import get_orc_open, get_rl_signals, get_rl_shadow_open, get_combined_view
"""
from __future__ import annotations
import json
import os
from datetime import datetime, timezone
from typing import Dict, List, Optional

_ROOT = os.path.dirname(os.path.abspath(__file__))
_RL_STATE_PATH = os.path.join(_ROOT, "orc", "rl_training_state.json")
_RL_SHADOW_TRADES = os.path.join(_ROOT, "orc", "rl_shadow_trades.jsonl")


# ── ORC open positions ────────────────────────────────────────────────────────

def get_orc_open() -> List[Dict]:
    """
    Returns list of currently open ORC shadow positions.
    Each dict: {coin, direction, entry_price, size_usd, confidence, open_time, unrealised_pnl_est}
    Empty list if shadow_feeder not initialised yet.
    """
    try:
        from state import shadow_feeder
        state = shadow_feeder.get_state()
        positions = state.get("positions", [])
        result = []
        for p in positions:
            coin = p.get("coin", "?")
            ctx  = {k: v for k, v in p.items() if k != "coin"}
            result.append({
                "coin":            coin,
                "direction":       ctx.get("direction", "?"),
                "entry_price":     ctx.get("entry_price"),
                "size_usd":        ctx.get("size_usd"),
                "confidence":      ctx.get("confidence"),
                "open_time":       ctx.get("open_time"),
                "current_price":   ctx.get("current_price"),
                "unrealised_pnl":  ctx.get("unrealised_pnl"),
            })
        return result
    except Exception as e:
        return [{"error": str(e)}]


def get_orc_stats() -> Dict:
    """
    Returns ORC session stats: equity, win_rate, consec_losses, circuit_breaker.
    (Main Samwise-driven shadow book)
    """
    try:
        from state import shadow_feeder
        state = shadow_feeder.get_state()
        return {
            "equity":          state.get("equity"),
            "consec_losses":   state.get("consec_losses", 0),
            "fear_factor":     state.get("fear_factor", 0),
            "circuit_breaker": state.get("circuit_breaker", False),
            "open_count":      len(state.get("positions", [])),
            "source": "main",
        }
    except Exception as e:
        return {"error": str(e)}


# ── RL SHADOW TRADING (separate book, policy-driven on live candles) ──────────

def get_rl_shadow_open() -> List[Dict]:
    """
    Returns list of currently open RL shadow positions (from its own book).
    Parallel to get_orc_open but for the RL policy's shadow trades.
    """
    try:
        from state import shadow_feeder
        state = shadow_feeder.get_rl_shadow_state()
        positions = state.get("positions", []) or state.get("open_positions", []) or []
        # normalize: sometimes open_context or positions list
        if not positions and isinstance(state.get("open_context"), dict):
            positions = [{"coin": c, **ctx} for c, ctx in state["open_context"].items()]
        result = []
        for p in positions:
            if isinstance(p, dict):
                coin = p.get("coin", "?")
                ctx = {k: v for k, v in p.items() if k != "coin"}
            else:
                continue
            result.append({
                "coin":            coin,
                "direction":       ctx.get("direction", "?"),
                "entry":           ctx.get("entry") or ctx.get("entry_price"),
                "size":            ctx.get("size"),
                "confidence":      ctx.get("confidence"),
                "opened":          ctx.get("opened"),
                "stop":            ctx.get("stop"),
                "tp":              ctx.get("tp"),
                "source": "rl",
            })
        return result
    except Exception as e:
        return [{"error": str(e)}]


def get_rl_shadow_stats() -> Dict:
    """
    Returns RL shadow session stats (separate equity book from RL policy actions).
    Includes equity, closed count, win_rate if derivable, consec losses for RL book.
    """
    try:
        from state import shadow_feeder
        state = shadow_feeder.get_rl_shadow_state()
        closed = state.get("session_closed", 0) or len([t for t in (state.get("trades") or []) if t.get("is_close") and t.get("pnl") is not None])
        wr = state.get("win_rate")
        if wr is None:
            wr = None
        return {
            "equity":          state.get("equity"),
            "session_closed":  closed,
            "session_wins":    state.get("session_wins"),
            "win_rate":        wr or state.get("win_rate"),
            "consec_losses":   state.get("consec_losses", 0),
            "fear_factor":     state.get("fear_factor", 1.0),
            "open_count":      len(state.get("positions", []) or state.get("open_context", {})),
            "lifetime_trades": state.get("lifetime_trades", 0),
            "circuit_breaker": state.get("circuit_breaker", {}),
            "source": "rl",
        }
    except Exception as e:
        return {"error": str(e)}


# ── Trading Process Controls (for Overseer to manage the two processes) ───────
def pause_orc(reason: str = "overseer") -> Dict:
    """Main orc pause is primarily automatic via its internal CB.
    This is a no-op placeholder; overseer influences main via params + lets CB handle.
    For explicit control prefer tuning go_conf etc."""
    return {"note": "main orc uses auto CB; use resume_orc() to clear if needed", "process": "main_orc"}

def resume_orc() -> Dict:
    try:
        from state import shadow_feeder
        return shadow_feeder.resume_trading()
    except Exception as e:
        return {"error": str(e)}

def pause_rl_shadow(reason: str = "overseer") -> Dict:
    """Pause the RL shadow trading process. Overseer uses this for bad performance."""
    try:
        from state import shadow_feeder
        return shadow_feeder.pause_rl_shadow(reason)
    except Exception as e:
        return {"error": str(e)}

def resume_rl_shadow() -> Dict:
    """Resume RL shadow process."""
    try:
        from state import shadow_feeder
        return shadow_feeder.resume_rl_shadow()
    except Exception as e:
        return {"error": str(e)}

def pause_dq_shadow(reason: str = "overseer") -> Dict:
    """Pause the DQ shadow trading process."""
    try:
        from state import shadow_feeder
        return shadow_feeder.pause_dq_shadow(reason)
    except Exception as e:
        return {"error": str(e)}

def resume_dq_shadow() -> Dict:
    """Resume DQ shadow process."""
    try:
        from state import shadow_feeder
        return shadow_feeder.resume_dq_shadow()
    except Exception as e:
        return {"error": str(e)}

def get_dq_shadow_stats() -> Dict:
    """DQ shadow stats for overseer monitoring."""
    try:
        from state import shadow_feeder
        st = shadow_feeder.get_dq_shadow_state()
        closed = st.get("closed_trades", 0)
        equity = st.get("equity", 0)
        wr = st.get("win_rate")
        return {"coin": "BTC", "closed": closed, "equity": equity, "win_rate": wr}
    except Exception as e:
        return {"error": str(e), "coin": "BTC", "closed": 0, "equity": 10000}

def get_trading_processes_status() -> Dict:
    """Snapshot of all three automated trading processes for overseer."""
    try:
        from state import shadow_feeder
        return {
            "main_orc": {
                "stats": get_orc_stats(),
                "cb": shadow_feeder.get_cb_state() if hasattr(shadow_feeder, 'get_cb_state') else {},
            },
            "rl_shadow": {
                "stats": get_rl_shadow_stats(),
                "cb": shadow_feeder.get_rl_cb_state() if hasattr(shadow_feeder, 'get_rl_cb_state') else {},
            },
            "dq_shadow": {
                "stats": get_dq_shadow_stats(),
                "cb": shadow_feeder.get_dq_cb_state() if hasattr(shadow_feeder, 'get_dq_cb_state') else {},
            },
            "ts": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        return {"error": str(e)}


# ── RL current signals ────────────────────────────────────────────────────────

def get_rl_signals() -> Dict[str, Dict]:
    """
    Returns current RL policy read for BTC, ETH, SOL.
    Each dict: {direction, confidence, entropy, promoted, source}
    """
    try:
        import rl_reader
        result = {}
        for coin in ("BTC", "ETH", "SOL"):
            try:
                r = rl_reader.read(coin)
                result[coin] = {
                    "direction":  r.get("direction", "WAIT"),
                    "confidence": r.get("confidence", 0.0),
                    "entropy":    r.get("entropy"),
                    "promoted":   r.get("promoted", False),
                    "source":     "rl_policy",
                }
            except Exception as ce:
                result[coin] = {"error": str(ce)}
        return result
    except Exception as e:
        return {"error": str(e)}


def get_rl_training_state() -> Dict:
    """
    Reads rl_training_state.json — latest eval metrics (updated after each training run).
    """
    try:
        raw = open(_RL_STATE_PATH, "rb").read().rstrip(b"\x00")
        return json.loads(raw)
    except Exception as e:
        return {"error": str(e)}


# ── Combined snapshot ─────────────────────────────────────────────────────────

def get_combined_view() -> Dict:
    """
    Single call returning everything:
    - Main orc shadow (Samwise signals)
    - RL shadow trading book (policy on live candles)
    - Control surface for both automated trading processes (overseer managed)
    - RL inference signals + training state
    Use for Telegram, overseer, or watchers.
    """
    return {
        "ts":               datetime.now(timezone.utc).isoformat(),
        "orc_open":         get_orc_open(),
        "orc_stats":        get_orc_stats(),
        "rl_shadow_open":   get_rl_shadow_open(),
        "rl_shadow_stats":  get_rl_shadow_stats(),
        "processes":        get_trading_processes_status(),
        "rl_signals":       get_rl_signals(),
        "rl_training":      get_rl_training_state(),
    }
