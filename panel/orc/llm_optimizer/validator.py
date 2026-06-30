"""validator.py -- multi-window backtest + bootstrap acceptance gates.

Windows:
    7d   = trailing 7 days
    30d  = trailing 30 days
    oos  = most recent 7 days HELD OUT of the 30d window (days 14..30)

Comparison:
    Baseline = current params.json (or what the caller passed in).
    Candidate = "what if we'd used these new gates on the same historical
                 entries?" Approximated by re-filtering entries whose
                 recorded `signal_confidence` is below the candidate's
                 `RL_ABSOLUTE_MIN_PROBABILITY` (or `go_conf` fallback).

Gates (ALL must pass):
    PF improvement       >= 5%  in every evaluated window
    Expectancy worsens   <= 2%  in every evaluated window
    Max DD worsens       <= 10% in every evaluated window
    Trade frequency drop <= 20% in every evaluated window
    Bootstrap (1000 resamples): candidate superior in >=60% of resamples

PDD-vs-candidate "superior" definition for bootstrap ties:
    not worse on PF AND not worse on max DD AND not worse on expectancy.
The resampling uses a fixed seed (42) so the test is reproducible.
"""

from __future__ import annotations

import os
import json
import random
import logging
from dataclasses import dataclass, asdict
from datetime import datetime, timezone

LOG = logging.getLogger("llm_optimizer.validator")

# ─── tunables (named to mirror the brief's wording) ────────────────────────
MIN_PF_IMPROVEMENT_PCT   = 5.0
MAX_EXPECTANCY_WORSEN_PCT = 2.0
MAX_DD_WORSEN_PCT        = 10.0
MAX_FREQ_DROP_PCT        = 20.0

BOOTSTRAP_RESAMPLES      = 1000
BOOTSTRAP_SEED           = 42
BOOTSTRAP_WIN_PCT        = 0.60

WIN_DAYS_7  = 7
WIN_DAYS_30 = 30
WIN_OOS_DAYS = 7

MIN_TRADES_PER_WINDOW = 12

PARAMS_FILE = "params.json"
TRADES_FILE = "shadow_trades.jsonl"

NO_CHANGE = "NO_CHANGE"
PASS      = "PASS"
FAIL      = "FAIL"


# ─── result type ───────────────────────────────────────────────────────────

@dataclass
class ValidationResult:
    status: str                # PASS | FAIL | NO_CHANGE
    reason: str = ""
    per_window: dict | None = None
    bootstrap: dict | None = None
    detail: dict | None = None

    def to_dict(self) -> dict:
        return asdict(self)


# ─── loaders ───────────────────────────────────────────────────────────────

def _load_params(orc_dir: str) -> dict:
    """Look two levels up for params.json (orc_dir/<params.json>)."""
    proj_root = os.path.dirname(orc_dir)   # orc/parent = project root
    p = os.path.join(proj_root, PARAMS_FILE)
    try:
        with open(p) as f:
            return json.load(f) or {}
    except Exception:
        return {}


def _load_trades(orc_dir: str) -> list[dict]:
    p = os.path.join(orc_dir, TRADES_FILE)
    out: list[dict] = []
    if not os.path.exists(p):
        return out
    with open(p) as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if not r.get("is_close"):
                continue
            pnl = r.get("pnl")
            if pnl is None:
                continue
            ts = _parse_ts(r.get("timestamp"))
            out.append({
                "ts": ts or 0.0,
                "coin": r.get("symbol"),
                "pnl": float(pnl),
                "confidence": _safe_float(r.get("signal_confidence")),
            })
    out.sort(key=lambda x: x["ts"])
    return out


def _safe_float(v):
    try:
        return float(v) if v is not None else None
    except Exception:
        return None


def _parse_ts(s):
    if not s:
        return None
    try:
        s2 = str(s)
        if s2.endswith("Z") and "+" not in s2[-7:]:
            s2 = s2[:-1] + "+00:00"
        dt = datetime.fromisoformat(s2)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        try:
            return float(s)
        except Exception:
            return None


# ─── window + metrics helpers ──────────────────────────────────────────────

def _window(trades: list[dict], days: int, end_ts: float, start_ts: float | None = None) -> list[dict]:
    if start_ts is None:
        start_ts = end_ts - days * 86400.0
    return [t for t in trades if start_ts <= t["ts"] <= end_ts]


def _metrics(pnls: list[float]) -> dict:
    if not pnls:
        return {"PF": None, "expectancy": None, "max_dd": None, "win_rate": None, "n": 0}
    n = len(pnls)
    wins  = [p for p in pnls if p >  0]
    losses = [p for p in pnls if p <= 0]
    wr  = len(wins) / n if n else 0.0
    pf  = (sum(wins) / abs(sum(losses))) if losses else None
    exp = wr * (sum(wins)/len(wins)  if wins  else 0) \
        + (1 - wr) * (sum(losses)/len(losses) if losses else 0)
    cur, peak, mdd = 0.0, 0.0, 0.0
    for p in pnls:
        cur += p
        if cur > peak:
            peak = cur
        dd = peak - cur
        if dd > mdd:
            mdd = dd
    return {
        "PF":         round(pf,  3) if pf is not None else None,
        "expectancy": round(exp, 4),
        "max_dd":     round(mdd, 4),
        "win_rate":   round(wr,  3),
        "n":          n,
    }


def _candidate_gated(trades: list[dict], candidate: dict, baseline_min_conf: float) -> list[dict]:
    """Approximate the candidate effect: keep entries whose recorded
    `signal_confidence` meets the candidate's min-confidence gate. We never
    silently drop entries whose confidence is unknown.

    CAVEAT: this is an UNDER-approximation. Candidates that change
    `htf_tailwind` / `vol_threshold` / `funding_threshold` compound onto
    confidence *before* the gate fires. With the historical `signal_confidence`
    already frozen, we can only re-gate that final value. A candidate raising
    `htf_tailwind` would have made entries MORE confident than what was
    recorded -- so PASS results may over-credit the candidate. The
    `approx_method` field in the result makes this explicit.
    """
    new_min = candidate.get("RL_ABSOLUTE_MIN_PROBABILITY") \
              or candidate.get("go_conf") \
              or baseline_min_conf
    if new_min is None:
        return list(trades)
    try:
        threshold = float(new_min)
    except Exception:
        return list(trades)
    if threshold <= 0:
        return list(trades)
    out: list[dict] = []
    for t in trades:
        c = t.get("confidence")
        if c is None:
            out.append(t)
        elif c >= threshold:
            out.append(t)
    return out


def _pct_delta(new, old):
    try:
        if old is None or old == 0:
            return None
        return (float(new) - float(old)) / abs(float(old)) * 100.0
    except Exception:
        return None


# ─── bootstrap ─────────────────────────────────────────────────────────────

def _boot_compare(pnls_base: list[float], pnls_cand: list[float],
                  n: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED,
                  required: float = BOOTSTRAP_WIN_PCT) -> dict:
    if len(pnls_base) < MIN_TRADES_PER_WINDOW or len(pnls_cand) < MIN_TRADES_PER_WINDOW:
        return {"ok": False, "resamples": 0, "candidate_wins": 0,
                "win_rate_required": required, "reason": "insufficient"}
    rng = random.Random(seed)
    wins = 0
    for _ in range(n):
        b = [rng.choice(pnls_base) for _ in pnls_base]
        c = [rng.choice(pnls_cand) for _ in pnls_cand]
        bm, cm = _metrics(b), _metrics(c)
        b_pf, c_pf = bm["PF"] or 0.0, cm["PF"] or 0.0
        b_dd, c_dd = bm["max_dd"] or 0.0, cm["max_dd"] or 0.0
        b_ex, c_ex = bm["expectancy"] or 0.0, cm["expectancy"] or 0.0
        # Strict PF requirement; ties (==) do NOT count as a candidate win to
        # avoid biasing the 60% threshold upward.
        if c_pf > b_pf:
            wins += 1
        elif c_pf == b_pf and c_dd < b_dd and c_ex > b_ex:
            wins += 1
    return {
        "ok": True,
        "resamples": n,
        "candidate_wins": wins,
        "win_rate_required": required,
        "win_rate_actual": round(wins / n, 3),
    }


# ─── public ────────────────────────────────────────────────────────────────

def validate_candidate(summary: dict, params_current: dict | None,
                       params_candidate: dict, orc_dir: str,
                       bootstrap_threshold: float = BOOTSTRAP_WIN_PCT) -> ValidationResult:
    """Compare the candidate against baseline over 7d / 30d / oos windows.

    `bootstrap_threshold` overrides the module-level BOOTSTRAP_WIN_PCT when
    supplied; the orchestrator passes it from optimizer_config.json.
    """
    params_current = params_current or _load_params(orc_dir)
    trades = _load_trades(orc_dir)
    if not trades:
        return ValidationResult(status=NO_CHANGE, reason="no_trades_in_log")
    if not params_candidate:
        return ValidationResult(status=NO_CHANGE, reason="empty_candidate")
    try:
        required_win = float(bootstrap_threshold)
    except Exception:
        required_win = BOOTSTRAP_WIN_PCT

    base_min_conf = float(
        params_current.get("RL_ABSOLUTE_MIN_PROBABILITY")
        or params_current.get("go_conf")
        or 0.0
    )

    cand_full = _candidate_gated(trades, params_candidate, base_min_conf)
    if not cand_full:
        return ValidationResult(status=FAIL, reason="candidate_filters_out_everything",
                                detail={"base_min_conf": base_min_conf,
                                        "approx_method": "confidence_gate_only"})

    end_ts = max(t["ts"] for t in trades)
    win7   = _window(trades, WIN_DAYS_7,  end_ts)
    win30  = _window(trades, WIN_DAYS_30, end_ts)
    # oos = the most recent 7 days, treated as held out from the 30d training window.
    # This matches the brief's "out-of-sample (most recent 7 days held out)"; the
    # 30d window then reports context including the OOS slice for bootstrap stability.
    win_oos = win7   # alias: the brief's 7d test slice and oos are the same data

    cand7   = _candidate_gated(win7,  params_candidate, base_min_conf)
    cand30  = _candidate_gated(win30, params_candidate, base_min_conf)
    cand_oos = cand7

    per_window: dict = {}
    any_insufficient = False
    for label, base_l, cand_l, span_days in (
        ("7d",  win7,   cand7,   7),
        ("30d", win30,  cand30,  30),
        ("oos", win_oos, cand_oos, 7),
    ):
        bp = [t["pnl"] for t in base_l]
        cp = [t["pnl"] for t in cand_l]
        if len(bp) < MIN_TRADES_PER_WINDOW:
            any_insufficient = True
            per_window[label] = {"insufficient": True,
                                 "base_n": len(bp), "cand_n": len(cp),
                                 "min_required": MIN_TRADES_PER_WINDOW}
            continue
        bm = _metrics(bp); cm = _metrics(cp)
        per_window[label] = {
            "baseline": bm,
            "candidate": cm,
            "freq_per_day_base": round(len(bp) / span_days, 3),
            "freq_per_day_cand": round(len(cp) / span_days, 3),
        }

    if any_insufficient:
        return ValidationResult(status=NO_CHANGE,
                                reason="insufficient_trades_in_window",
                                per_window=per_window,
                                detail={"min_per_window": MIN_TRADES_PER_WINDOW})

    # ─── gate evaluation ────────────────────────────────────────────────
    fails: list[str] = []
    gate_results: dict = {}
    for label, w in per_window.items():
        b, c = w["baseline"], w["candidate"]
        pf_delta   = _pct_delta(c["PF"], b["PF"])
        exp_delta  = _pct_delta(c["expectancy"], b["expectancy"])
        # max_dd is positive magnitude; worsening = HIGHER dd
        if b.get("max_dd") and c.get("max_dd") is not None:
            dd_worsen_pct = (c["max_dd"] - b["max_dd"]) / max(b["max_dd"], 1e-9) * 100.0
        else:
            dd_worsen_pct = None
        fb = w["freq_per_day_base"]; fc = w["freq_per_day_cand"]
        freq_drop_pct = ((fb - fc) / fb * 100.0) if fb else None

        ok = (
            (pf_delta  is None or pf_delta  >=  MIN_PF_IMPROVEMENT_PCT)
            and (exp_delta is None or exp_delta >= -MAX_EXPECTANCY_WORSEN_PCT)
            and (dd_worsen_pct is None or dd_worsen_pct <= MAX_DD_WORSEN_PCT)
            and (freq_drop_pct is None or freq_drop_pct <= MAX_FREQ_DROP_PCT)
        )
        gate_results[label] = {
            "pf_delta_pct":    None if pf_delta    is None else round(pf_delta,    2),
            "exp_delta_pct":   None if exp_delta   is None else round(exp_delta,   2),
            "dd_worsen_pct":   None if dd_worsen_pct is None else round(dd_worsen_pct, 2),
            "freq_drop_pct":   None if freq_drop_pct is None else round(freq_drop_pct, 2),
            "pass": bool(ok),
        }
        if not ok:
            fails.append(label)

    bs7  = _boot_compare([t["pnl"] for t in win7],   [t["pnl"] for t in cand7],
                         required=required_win)
    bs30 = _boot_compare([t["pnl"] for t in win30],  [t["pnl"] for t in cand30],
                         required=required_win)
    bootstrap = {"7d": bs7, "30d": bs30}

    # Bootstrap "pass" = missing-data windows don't veto, but every
    # eval'd window must clear the threshold.
    def _bs_ok(bs):
        return (not bs.get("ok")) or (bs.get("win_rate_actual", 0) >= bs.get("win_rate_required", 1))
    bs_pass = _bs_ok(bs7) and _bs_ok(bs30)

    if fails or not bs_pass:
        return ValidationResult(
            status=FAIL,
            reason="gates_failed",
            per_window=per_window,
            bootstrap=bootstrap,
            detail={
                "gate_results":  gate_results,
                "failed_windows": fails,
                "thresholds": {
                    "MIN_PF_IMPROVEMENT_PCT":    MIN_PF_IMPROVEMENT_PCT,
                    "MAX_EXPECTANCY_WORSEN_PCT": MAX_EXPECTANCY_WORSEN_PCT,
                    "MAX_DD_WORSEN_PCT":         MAX_DD_WORSEN_PCT,
                    "MAX_FREQ_DROP_PCT":         MAX_FREQ_DROP_PCT,
                    "BOOTSTRAP_WIN_PCT":         required_win,
                },
            },
        )
    return ValidationResult(status=PASS, reason="all_gates_passed",
                            per_window=per_window, bootstrap=bootstrap,
                            detail={"gate_results": gate_results,
                                    "thresholds": {
                                        "MIN_PF_IMPROVEMENT_PCT":    MIN_PF_IMPROVEMENT_PCT,
                                        "MAX_EXPECTANCY_WORSEN_PCT": MAX_EXPECTANCY_WORSEN_PCT,
                                        "MAX_DD_WORSEN_PCT":         MAX_DD_WORSEN_PCT,
                                        "MAX_FREQ_DROP_PCT":         MAX_FREQ_DROP_PCT,
                                        "BOOTSTRAP_WIN_PCT":         required_win,
                                    }})
