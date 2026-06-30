"""summarizer.py -- read trades + signals + market context, build <=800-token JSON.

Primary inputs (paths relative to orc_dir):
  • shadow_trades.jsonl      -- canonical durable trade log (richer schema)
  • shadow_trades_*.csv      -- per-session CSV exports (deduped w/ JSONL)
  • signal_audit.jsonl       -- per-poll verdicts (16k+ rows)
  • flow_audit.jsonl         -- per-poll CVD/whale/buy-sell (reference only)

Output keys:
  window_days, trades_total, per_coin{coin:{...metrics...}},
  exit_breakdown{reason:{count,expectancy_pnl}},
  confidence_buckets{(0.5,0.6]:{...}, ...},
  baseline{PF,expectancy,max_dd,win_rate,freq_per_day},
  market_context{btc_atr_pct,funding,fng,errors},
  history_meta{min_trades,min_days,ok,span_days,signal_rows}

If history_meta.ok is False the caller will receive an
InsufficientDataError and the cycle is aborted before spending LLM time.
"""

from __future__ import annotations

import os
import sys
import json
import csv
import glob
import logging
from datetime import datetime, timezone
from collections import defaultdict

LOG = logging.getLogger("llm_optimizer.summarizer")

# Hard cap on the JSON size we hand the LLM (~4 chars per token).
TOKENS_HARD_LIMIT = 800
APPROX_CHARS_PER_TOKEN = 3.5


class InsufficientDataError(Exception):
    pass


# ─── helpers ────────────────────────────────────────────────────────────────

def _safe_float(s):
    if s is None or s == "":
        return None
    try:
        return float(s)
    except Exception:
        return None


def _parse_ts(s):
    """Best-effort timestamp parser; returns float epoch seconds or None."""
    if s is None or s == "":
        return None
    if isinstance(s, (int, float)):
        return float(s)
    txt = str(s).strip()
    try:
        # Handle "Z" suffix
        if txt.endswith("Z") and ("+" not in txt[-7:]):
            txt = txt[:-1] + "+00:00"
        dt = datetime.fromisoformat(txt)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        try:
            return float(txt)
        except Exception:
            return None


def _approx_tokens(s: str) -> int:
    return max(1, int(len(s) / APPROX_CHARS_PER_TOKEN))


def _approx_dict_tokens(d: dict) -> int:
    try:
        return _approx_tokens(json.dumps(d, default=str))
    except Exception:
        return 0


# ─── loaders ────────────────────────────────────────────────────────────────

def _load_trades(orc_dir: str) -> list[dict]:
    """Merge trades from canonical JSONL + per-session CSVs (dedup downstream)."""
    trades: list[dict] = []

    p = os.path.join(orc_dir, "shadow_trades.jsonl")
    if os.path.exists(p):
        with open(p) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if not r.get("is_close"):
                    continue
                pnl = r.get("pnl")
                if pnl is None:
                    continue
                trades.append({
                    "ts": _parse_ts(r.get("timestamp")) or 0.0,
                    "coin": r.get("symbol"),
                    "direction": r.get("side"),
                    "entry": r.get("price"),
                    "exit": r.get("current_price"),
                    "pnl": float(pnl),
                    "pnl_pct": None,
                    "reason": "shadow_close",
                    "confidence": _safe_float(r.get("signal_confidence")),
                    "win": float(pnl) > 0,
                    "_src": "jsonl",
                })

    for path in glob.glob(os.path.join(orc_dir, "shadow_trades_*.csv")):
        try:
            with open(path, newline="") as f:
                for row in csv.DictReader(f):
                    trades.append({
                        "ts": _parse_ts(row.get("ts")) or 0.0,
                        "coin": row.get("coin"),
                        "direction": row.get("direction"),
                        "entry": _safe_float(row.get("entry")),
                        "exit": _safe_float(row.get("exit")),
                        "pnl": _safe_float(row.get("pnl")),
                        "pnl_pct": _safe_float(row.get("pnl_pct")),
                        "reason": row.get("reason") or "unknown",
                        "confidence": _safe_float(row.get("confidence")),
                        "win": str(row.get("win", "")).strip().lower()
                              in ("1", "true", "t", "yes"),
                        "_src": os.path.basename(path),
                    })
        except Exception as e:
            LOG.warning("CSV read skipped (%s): %s", path, e)

    return trades


def _load_signal_audit(orc_dir: str) -> list[dict]:
    rows: list[dict] = []
    p = os.path.join(orc_dir, "signal_audit.jsonl")
    if not os.path.exists(p):
        return rows
    with open(p) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                r["_ts"] = _parse_ts(r.get("ts")) or 0.0
                rows.append(r)
            except Exception:
                continue
    rows.sort(key=lambda x: x["_ts"])
    return rows


# ─── metrics ────────────────────────────────────────────────────────────────

def _metric_block(pnls: list[float], times: list[float] | None = None) -> dict | None:
    if not pnls:
        return None
    n = len(pnls)
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    wr = len(wins) / n if n else 0.0
    avg_w = sum(wins) / len(wins) if wins else 0.0
    avg_l = sum(losses) / len(losses) if losses else 0.0
    pf = (sum(wins) / abs(sum(losses))) if losses else None
    exp = wr * avg_w + (1 - wr) * avg_l

    # Max drawdown on cumulative profit curve (always positive magnitude).
    cur, peak, mdd = 0.0, 0.0, 0.0
    for p in pnls:
        cur += p
        if cur > peak:
            peak = cur
        dd = peak - cur
        if dd > mdd:
            mdd = dd

    # Consecutive loss streak.
    streak, max_streak = 0, 0
    for p in pnls:
        if p <= 0:
            streak += 1
            max_streak = max(max_streak, streak)
        else:
            streak = 0

    hold_avg = None
    if times:
        hh = [t for t in times if t is not None and t > 0]
        hold_avg = sum(hh) / len(hh) if hh else None

    return {
        "trades": n,
        "win_rate": round(wr, 3),
        "profit_factor": round(pf, 3) if pf is not None else None,
        "avg_win": round(avg_w, 4),
        "avg_loss": round(avg_l, 4),
        "expectancy": round(exp, 4),
        "max_drawdown": round(mdd, 4),
        "consecutive_losses": max_streak,
        "avg_holding_s": round(hold_avg, 1) if hold_avg else None,
    }


def _by_confidence_buckets(trades: list[dict]) -> dict:
    # Boundary rules: <0.5 in the first bucket, 0.5<=c<0.6 in second, etc.
    # Labels match the brief's "(0.5-0.6] / (0.6-0.7] / 0.7+" wording.
    buckets: dict[str, list[float]] = {
        "[0.0,0.5)": [], "[0.5,0.6]": [], "(0.6,0.7]": [], "(0.7,1.0]": [],
        "unknown": [],
    }
    for t in trades:
        c = t.get("confidence")
        pnl = t.get("pnl") or 0.0
        if c is None:
            buckets["unknown"].append(pnl)
        elif c < 0.5:
            buckets["[0.0,0.5)"].append(pnl)
        elif c <= 0.6:
            buckets["[0.5,0.6]"].append(pnl)
        elif c <= 0.7:
            buckets["(0.6,0.7]"].append(pnl)
        else:
            buckets["(0.7,1.0]"].append(pnl)
    out: dict[str, dict] = {}
    for k, pnls in buckets.items():
        m = _metric_block(pnls)
        if m and m["trades"] > 0:
            out[k] = {kk: m[kk] for kk in ("trades", "win_rate",
                                            "profit_factor", "expectancy")}
    return out


def _exit_breakdown(trades: list[dict]) -> dict:
    counts: dict[str, int] = defaultdict(int)
    pnls: dict[str, list[float]] = defaultdict(list)
    for t in trades:
        r = t.get("reason") or "unknown"
        counts[r] += 1
        if t.get("pnl") is not None:
            pnls[r].append(float(t["pnl"]))
    out: dict[str, dict] = {}
    for r, cnt in counts.items():
        pls = pnls.get(r, [])
        out[r] = {
            "count": cnt,
            "expectancy_pnl": round(sum(pls) / len(pls), 4) if pls else 0.0,
        }
    return out


# ─── market context (best-effort, never raises) ─────────────────────────────

def _market_context(orc_dir: str) -> dict:
    """Best-effort enrichment with BTC ATR, funding rates, FNG; all optional."""
    proj_root = os.path.dirname(orc_dir)
    ctx: dict = {"btc_atr_pct": None, "funding": {}, "fng": None, "errors": []}

    if proj_root not in sys.path:
        sys.path.insert(0, proj_root)

    try:
        from api import hyperliquid as hl  # type: ignore
        candles = hl.fetch_candles("BTC", "1h", 24) or []
        if candles and len(candles) >= 5:
            trs: list[float] = []
            prev_close = candles[0]["c"]
            for c in candles[1:]:
                trs.append(max(
                    c["h"] - c["l"],
                    abs(c["h"] - prev_close),
                    abs(c["l"] - prev_close),
                ))
                prev_close = c["c"]
            if trs:
                atr = sum(trs) / len(trs)
                ctx["btc_atr_pct"] = round(atr / candles[-1]["c"] * 100.0, 4)
        for coin in ("BTC", "ETH", "SOL"):
            try:
                ctx["funding"][coin] = hl.get_funding_rate(coin)
            except Exception:
                ctx["funding"][coin] = None
    except Exception as e:
        ctx["errors"].append(f"hl:{type(e).__name__}")

    try:
        from api import fear_greed as fng_mod  # type: ignore
        f = fng_mod.fetch_fear_greed_index() or {}
        ctx["fng"] = {
            "value": f.get("value"),
            "classification": f.get("classification"),
            "status": f.get("status"),
        }
    except Exception as e:
        ctx["errors"].append(f"fng:{type(e).__name__}")

    return ctx


# ─── trim to token budget ──────────────────────────────────────────────────

def _topn_per_coin(per_coin: dict, n: int = 5) -> dict:
    """Keep the top-n coins by trade count and roll the rest into ``other``."""
    items = sorted(per_coin.items(), key=lambda kv: -(kv[1].get("trades", 0) or 0))
    head = dict(items[:n])
    rest = [v for _, v in items[n:]]
    if not rest:
        return head
    pnls_other = []  # not used; we just merge metric blocks
    # Aggregate trade counts / sums for "other".
    other = {
        "trades": sum(v.get("trades", 0) or 0 for v in rest),
        "win_rate":  None,
        "profit_factor": None,
    }
    head["__other__"] = other
    return head


def _trim(summary: dict, max_tokens: int) -> dict:
    """Shrink per-coin to top-N (with __other__ roll-up) FIRST so we never
    delete the per-coin section entirely. Then cascade-trim the optional
    decorations if still too big."""
    pc = summary.get("per_coin") or {}
    if len(pc) > 6:
        summary["per_coin"] = _topn_per_coin(pc, n=5)
    if _approx_dict_tokens(summary) <= max_tokens:
        return summary
    trim_order = ["market_context", "confidence_buckets", "exit_breakdown"]
    out = dict(summary)
    for k in trim_order:
        if k in out:
            out.pop(k, None)
        if _approx_dict_tokens(out) <= max_tokens:
            break
    return out


# ─── public entry ──────────────────────────────────────────────────────────

def build_summary(orc_dir: str, min_trades: int = 50, min_days: int = 14) -> dict:
    trades = _load_trades(orc_dir)
    signals = _load_signal_audit(orc_dir)   # present but not required

    # De-dupe (CSV + JSONL may overlap when shadow rotates into a CSV).
    seen: set = set()
    deduped: list[dict] = []
    for t in trades:
        key = (round(t["ts"]), t.get("coin"),
               round((t.get("pnl") or 0.0), 4))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(t)
    trades = deduped

    if not trades:
        raise InsufficientDataError("0 trades found in shadow logs")

    timestamps = [t["ts"] for t in trades if t["ts"]]
    span_days = ((max(timestamps) - min(timestamps)) / 86400.0) if timestamps else 0.0
    history_ok = (len(trades) >= min_trades) and \
                 (span_days >= min_days or len(trades) >= 200)

    # Per-coin
    by_coin: dict[str, list[dict]] = defaultdict(list)
    for t in trades:
        if t.get("coin"):
            by_coin[t["coin"]].append(t)
    per_coin: dict[str, dict] = {}
    for coin, ts in by_coin.items():
        pnls = [t["pnl"] for t in ts if t.get("pnl") is not None]
        m = _metric_block(pnls)
        if m:
            per_coin[coin] = m

    all_pnls = [t["pnl"] for t in trades if t.get("pnl") is not None]
    base = _metric_block(all_pnls) or {}
    baseline = {
        "PF": base.get("profit_factor"),
        "expectancy": base.get("expectancy"),
        "max_dd": base.get("max_drawdown"),
        "win_rate": base.get("win_rate"),
        "freq_per_day": round(len(all_pnls) / max(span_days, 1e-9), 3) if span_days else None,
        "trades": len(all_pnls),
    }

    summary: dict = {
        "window_days": round(span_days, 2),
        "trades_total": len(trades),
        "per_coin": {c: per_coin[c] for c in sorted(per_coin)},
        "exit_breakdown": _exit_breakdown(trades),
        "confidence_buckets": _by_confidence_buckets(trades),
        "baseline": baseline,
        "market_context": _market_context(orc_dir),
        "history_meta": {
            "min_trades": min_trades,
            "min_days": min_days,
            "ok": bool(history_ok),
            "span_days": round(span_days, 2),
            "signal_rows": len(signals),
        },
    }

    # Hard-cap to LLM budget so a baseline oversize trade history can't OOM the prompt.
    summary = _trim(summary, TOKENS_HARD_LIMIT)

    if not history_ok:
        raise InsufficientDataError(
            f"history_meta.ok=false (trades={len(trades)}<{min_trades} "
            f"or span_days={span_days:.2f}<{min_days})"
        )
    return summary
