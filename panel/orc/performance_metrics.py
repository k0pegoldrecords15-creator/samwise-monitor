"""
Money-greedy performance metrics for shadow trades (Orc + RL books).

Core goal: maximize total realized $ PnL (not win rate or TP hits).
Metrics now prioritize banked dollars, runner capture via trails/scale-outs,
R-multiples, per-coin edge, and trail vs reversal effectiveness.

Recent window + full-history aggregates. Feeds /shadow/state, Overseer, reports.
"""

import json
import csv
import glob
import os
import threading
import time
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict

_ROOT = Path(__file__).parent.parent
_ORC_DIR = _ROOT / "orc"
_SHADOW_TRADES = _ORC_DIR / "shadow_trades.jsonl"
_RL_SHADOW_TRADES = _ORC_DIR / "rl_shadow_trades.jsonl"
_STOP_PCT = 0.005  # baseline risk for R-multiple calc
_AUDIT_BUILD_LOCK = threading.Lock()
_IN_AUDIT_BUILD = {"flag": False}


# ── Game-Theoretic Incentive Audit (Directive 1, Game Theory Layer) ────────
# Populated alongside the metrics via `game_auditor.compute_game_state`.
# Cached briefly so a busy cycle doesn't recompute on every refresh.
# Defensive: any failure returns a NO_DATA sentinel without breaking metrics.
_GAME_AUDIT_LOCK = threading.Lock()
_GAME_AUDIT_CACHE: dict = {"ts": 0.0, "data": None}
_GAME_AUDIT_TTL_S = 8.0

def _safe_game_audit(
    main_metrics: dict,
    rl_metrics: dict,
    rl_reads: dict,
    overseer_changes: int,
    process_state: dict,
) -> dict:
    """Compute the game audit with short-TTL cache + defensive error envelope."""
    now = time.time()
    with _GAME_AUDIT_LOCK:
        cached = _GAME_AUDIT_CACHE.get("data")
        if cached and (now - _GAME_AUDIT_CACHE.get("ts", 0.0)) < _GAME_AUDIT_TTL_S:
            return cached
    try:
        import game_auditor as _ga
        audit = _ga.compute_game_state(
            main_metrics=main_metrics,
            rl_metrics=rl_metrics,
            rl_reads=rl_reads,
            overseer_recent_applied_changes=overseer_changes,
            process_state=process_state,
        )
    except Exception as _e:
        audit = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "equilibrium": "UNKNOWN",
            "incentive_alignment": "unknown",
            "summary": f"game_auditor unavailable: {type(_e).__name__}",
            "players": {},
            "misalignments": [],
        }
    with _GAME_AUDIT_LOCK:
        _GAME_AUDIT_CACHE["ts"] = now
        _GAME_AUDIT_CACHE["data"] = audit
    return audit


def _count_overseer_recent_decisions(window_min: int = 60) -> int:
    """Count Overseer decisions applied in last `window_min` minutes.

    Best-effort: reads `logs/overseer_decisions.jsonl` (each line an applied-change entry).
    Returns 0 if file missing, unreadable, or any parse error.
    """
    try:
        log_path = _ROOT / "logs" / "overseer_decisions.jsonl"
        if not log_path.exists():
            return 0
        cutoff = time.time() - window_min * 60
        total = 0
        with open(log_path, encoding="utf-8") as _f:
            for _line in _f:
                _line = _line.strip()
                if not _line:
                    continue
                try:
                    _entry = json.loads(_line)
                except json.JSONDecodeError:
                    continue
                _ts_str = _entry.get("ts")
                if not _ts_str:
                    total += 1  # can't parse → conservatively count it
                    continue
                try:
                    _parsed = datetime.fromisoformat(str(_ts_str).replace("Z", "+00:00"))
                    if _parsed.timestamp() >= cutoff:
                        total += 1
                except Exception:
                    total += 1
        return total
    except Exception:
        return 0


def _compute_rl_perf_no_audit(n_trades: int = 30) -> dict:
    """Read RL shadow book metrics WITHOUT triggering an audit build.

    Recursion guard: `_build_audit_for_metrics` calls us. If we in turn
    triggered `_build_audit_for_metrics` (or `recent_rl_shadow_performance`
    which does the same), the call stack would recurse until stack overflow.
    This helper emits the math dict by calling `_compute_stats` directly —
    `_compute_stats` itself no longer populates `game_state`, so we are safe.

    Returns a fully-typed dict (never raises) so the audit build is robust.
    """
    try:
        closed = _load_closed_from_csvs(rl=True)
        if not closed:
            closed = _load_closed_from_jsonl(_RL_SHADOW_TRADES)
        if not closed:
            return {
                "trades_analyzed": 0,
                "total_realized_pnl": 0.0,
                "profit_factor": None,
                "per_coin": {},
                "pct_winners_trail_captured": 0.0,
                "gross_win_usd": 0.0,
                "gross_loss_usd": 0.0,
            }
        recent = closed[-n_trades:] if n_trades else closed
        return _compute_stats(recent)
    except Exception:
        return {
            "trades_analyzed": 0,
            "total_realized_pnl": 0.0,
            "profit_factor": None,
            "per_coin": {},
            "pct_winners_trail_captured": 0.0,
            "gross_win_usd": 0.0,
            "gross_loss_usd": 0.0,
        }


def _build_audit_for_metrics(metrics: dict) -> dict:
    """Build the game_state section that nests into the existing metrics dict.

    Uses the no-audit RL perf loader (`_compute_rl_perf_no_audit`) to avoid
    recursing back through `recent_rl_shadow_performance` → `_compute_stats`
    → `_build_audit_for_metrics`. Every external fetch is wrapped — auditor
    failure must never break metrics.
    """
    with _AUDIT_BUILD_LOCK:
        if _IN_AUDIT_BUILD["flag"]:
            return _GAME_AUDIT_CACHE.get("data") or {
                "equilibrium": "UNKNOWN",
                "summary": "re-entry guard",
                "players": {},
                "misalignments": [],
            }
        _IN_AUDIT_BUILD["flag"] = True
    try:
        rl_reads: dict = {}
        process_state: dict = {}
        try:
            from trade_watcher import get_rl_signals, get_trading_processes_status
            rl_reads = get_rl_signals() or {}
            _ps = get_trading_processes_status() or {}
            process_state = {
                "main_paused": bool((((_ps or {}).get("main_orc") or {}).get("cb") or {}).get("paused")),
                "rl_paused": bool((((_ps or {}).get("rl_shadow") or {}).get("cb") or {}).get("paused")),
                "retrain_active": os.path.exists(str(_ORC_DIR / "rl_retrain_active.json")),
            }
        except Exception:
            pass
        rl_metrics = _compute_rl_perf_no_audit(30)
        overseer_changes = _count_overseer_recent_decisions(60)
        return _safe_game_audit(metrics, rl_metrics, rl_reads, overseer_changes, process_state)
    finally:
        _IN_AUDIT_BUILD["flag"] = False


def _load_closed_from_csvs(rl: bool = False) -> list:
    """Load closed trades preferring the same csvs the /shadow/state UI uses (robust)."""
    pattern = "rl_shadow_trades*.csv" if rl else "shadow_trades*.csv"
    files = sorted(glob.glob(str(_ORC_DIR / pattern)))
    rows = []
    for fp in files:
        try:
            with open(fp, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    try:
                        r2 = {
                            "ts": r.get("ts") or r.get("timestamp"),
                            "coin": r.get("coin") or r.get("symbol"),
                            "pnl": float(r.get("pnl") or 0),
                            "pnl_pct": float(r.get("pnl_pct") or 0),
                            "reason": r.get("reason", "unknown"),
                            "confidence": float(r.get("confidence") or 0),
                            "direction": r.get("direction"),
                        }
                        if r.get("win") is not None:
                            r2["win"] = int(r["win"])
                        rows.append(r2)
                    except Exception:
                        continue
        except Exception:
            continue
    # dedup by ts+coin if duplicates across dated files
    seen = set()
    dedup = []
    for r in rows:
        key = (r.get("ts"), r.get("coin"))
        if key not in seen:
            seen.add(key)
            dedup.append(r)
    # only keep those that look closed (have non-null pnl)
    return [r for r in dedup if r.get("pnl") is not None]


def _load_closed_from_jsonl(path: Path) -> list:
    closed = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    t = json.loads(line)
                    if t.get("is_close") and t.get("pnl") is not None:
                        closed.append({
                            "ts": t.get("timestamp"),
                            "coin": t.get("symbol") or t.get("coin"),
                            "pnl": float(t.get("pnl") or 0),
                            "pnl_pct": float(t.get("pnl_pct") or 0),
                            "reason": t.get("reason") or "unknown",
                            "confidence": float(t.get("signal_confidence") or t.get("confidence") or 0),
                        })
                except Exception:
                    continue
    except Exception:
        pass
    return closed


def _compute_stats(closed: list) -> dict:
    if not closed:
        return {"trades_analyzed": 0, "win_rate": 0.0, "expectancy_bps": 0.0}

    n = len(closed)
    wins = [t for t in closed if t.get("pnl", 0) > 0]
    losses = [t for t in closed if t.get("pnl", 0) < 0]
    total_pnl = sum(t.get("pnl", 0) for t in closed)
    win_rate = round(len(wins) / n, 4) if n else 0.0

    # bps uses pnl_pct when present, else approximate from $ assuming ~$20k notional rough (but prefer pct)
    pnl_pcts = [t.get("pnl_pct", 0) for t in closed]
    exp_bps = round(sum(pnl_pcts) / n * 10000, 2) if n else 0.0

    expectancy_usd = round(total_pnl / n, 4) if n else 0.0

    # Profit factor (gross $)
    gross_win = sum(t["pnl"] for t in wins)
    gross_loss = abs(sum(t["pnl"] for t in losses))
    profit_factor = round(gross_win / gross_loss, 3) if gross_loss > 0 else (None if not gross_loss else float("inf"))

    # R-multiple (realized move / initial risk unit). Approx using baseline STOP 0.5%
    r_mults = []
    for t in closed:
        pct = t.get("pnl_pct", 0)
        if pct:
            r_mults.append(pct / (_STOP_PCT * 100))  # e.g. +1.2% / 0.5% = 2.4R
    avg_r = round(sum(r_mults) / len(r_mults), 3) if r_mults else 0.0

    # Streak
    streak = 0
    for t in reversed(closed):
        if t.get("pnl", 0) < 0:
            streak += 1
        else:
            break

    # Money-greedy specifics
    total_realized = round(total_pnl, 2)
    avg_pnl_usd = round(total_pnl / n, 4) if n else 0.0

    # Trail / scale capture effectiveness: any winner closed on stop/trail/scale (money-greedy lock) counts.
    # "stop" on +pnl == trail engaged and we banked instead of full reversal to BE/neg.
    trail_reasons = {"stop", "trail", "deep_trail", "deep_full_close", "scale_out", "rl_deep_trail", "rl_scale_out"}
    trail_wins = [t for t in wins if (t.get("reason", "") in trail_reasons or "trail" in str(t.get("reason","")).lower() or "scale" in str(t.get("reason","")).lower())]
    pct_winners_on_trail = round(len(trail_wins) / len(wins) * 100, 1) if wins else 0.0

    # Per-coin realized focus
    by_coin = defaultdict(lambda: {"pnl": 0.0, "n": 0, "wins": 0})
    for t in closed:
        c = t.get("coin") or "?"
        by_coin[c]["pnl"] += t.get("pnl", 0)
        by_coin[c]["n"] += 1
        if t.get("pnl", 0) > 0:
            by_coin[c]["wins"] += 1
    per_coin = {k: {"pnl": round(v["pnl"],2), "n": v["n"], "win_rate": round(v["wins"]/v["n"],3) if v["n"] else 0} 
                for k,v in by_coin.items()}

    # Exit reason contribution to PnL
    reason_pnl = defaultdict(float)
    for t in closed:
        reason_pnl[t.get("reason", "unknown")] += t.get("pnl", 0)
    reason_contrib = {k: round(v,2) for k,v in sorted(reason_pnl.items(), key=lambda x:-x[1])[:6]}

    return {
        "trades_analyzed": n,
        "win_rate": win_rate,
        "expectancy_bps": exp_bps,
        "expectancy_usd": expectancy_usd,
        "total_realized_pnl": total_realized,
        "avg_pnl_usd": avg_pnl_usd,
        "profit_factor": profit_factor,
        "avg_r_multiple": avg_r,
        "current_losing_streak": streak,
        "pct_winners_trail_captured": pct_winners_on_trail,
        "per_coin": per_coin,
        "reason_pnl_contrib": reason_contrib,
        "gross_win_usd": round(gross_win, 2),
        "gross_loss_usd": round(gross_loss, 2),
        "last_update": datetime.now(timezone.utc).isoformat(),
        # Directive 1 (game) + Dir 2 (verify) populated by callers after _compute_stats.
        # _compute_stats is recursion-safe (no audit build inside).
        "game_state": None,
        "verification_status": None,
    }


def recent_performance(n_trades: int = 50, log_path: str | Path = None, use_csv: bool = True) -> dict:
    """Return stats for the last N closed shadow trades.

    Now money-oriented: total realized $, profit factor, R-mults, trail capture, per-coin PnL.
    use_csv=True (default) aggregates the same files /shadow/state shows for consistency.
    """
    path = Path(log_path) if log_path else _SHADOW_TRADES
    is_rl = "rl" in str(path).lower() or (log_path and "rl" in str(log_path).lower())

    closed = []
    if use_csv:
        closed = _load_closed_from_csvs(rl=is_rl)
    if not closed:
        closed = _load_closed_from_jsonl(path)

    if not closed:
        empty = {"trades_analyzed": 0, "win_rate": 0.0, "expectancy_bps": 0.0, "total_realized_pnl": 0.0,
                "note": f"no trades yet at {path.name}"}
        empty["game_state"] = _build_audit_for_metrics(empty)
        empty["verification_status"] = _verification_block()
        return empty

    recent = closed[-n_trades:] if n_trades else closed
    base = _compute_stats(recent)
    base["source"] = "rl" if is_rl else "main"
    base["window"] = f"last_{len(recent)}"
    # also attach full for money focus (small data)
    full = _compute_stats(closed)
    base["full_total_realized_pnl"] = full.get("total_realized_pnl")
    base["full_profit_factor"] = full.get("profit_factor")

    # Build audit ONCE for this call (using the primary 'base' we will return).
    # The no-audit RL helper + guard in _build prevent recursion.
    base["game_state"] = _build_audit_for_metrics(base)
    base["verification_status"] = _verification_block()
    return base


def _verification_block() -> dict:
    """Attach rule verification status (from panel/verify) to money_metrics.

    Loads lazily and tolerates verify/ being absent or stale. The block is
    a flat {rule_id: {verdict, action, last_verified, votes, ...}} so callers
    (Overseer, /shadow/state, /verify) can read it without knowing the verify
    internals.

    Dual-context isolation is enforced at the runner level — this loader
    only reads persisted results.json, no solver context.
    """
    out = {"backend": "unknown", "rules": {}, "last_run": None}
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


def money_metrics(rl: bool = False) -> dict:
    """Full-history money-greedy snapshot (all closed). Use for Overseer reward signal."""
    closed = _load_closed_from_csvs(rl=rl)
    if not closed:
        closed = _load_closed_from_jsonl( _RL_SHADOW_TRADES if rl else _SHADOW_TRADES )
    stats = _compute_stats(closed)
    stats["focus"] = "realized_pnl_money_greedy"
    stats["source"] = "rl" if rl else "main"

    # Directive 3 hook: run hybrid validator and merge (stub until full backtest skill integration)
    try:
        from orc import hybrid_validator as _hv
        hybrid = _hv.run_hybrid_validation(rl=rl)
        stats["hybrid_validation"] = hybrid
    except Exception:
        stats["hybrid_validation"] = {"status": "not_available"}

    # Directive 2 hook: rule verification status (math-olympiad verifier).
    stats["verification_status"] = _verification_block()

    # Build the audit ONCE here. Safe from recursion because `_compute_stats`
    # does not call `_build_audit_for_metrics` (recursion guard in place).
    stats["game_state"] = _build_audit_for_metrics(stats)

    return stats


def recent_rl_shadow_performance(n_trades: int = 50) -> dict:
    """Convenience for RL shadow book."""
    return recent_performance(n_trades, log_path=_RL_SHADOW_TRADES, use_csv=True)


if __name__ == "__main__":
    print("MAIN recent:", json.dumps(recent_performance(30), indent=2))
    print("MAIN money :", json.dumps(money_metrics(rl=False), indent=2))
    print("RL   recent:", json.dumps(recent_rl_shadow_performance(20), indent=2))
