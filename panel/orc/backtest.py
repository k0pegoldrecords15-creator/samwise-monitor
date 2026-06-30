#!/usr/bin/env python3
"""
Backtest replay — reads orc/shadow_trades.csv and computes edge metrics.

Usage:
    python orc/backtest.py                  # full dataset
    python orc/backtest.py --coin BTC       # filter by coin
    python orc/backtest.py --min-conf 0.60  # filter by entry confidence

Applies:
    - 0.04% maker fee per leg (entry + exit = 0.08% round trip)
    - 0.05% slippage per leg (entry + exit = 0.10% round trip)

Outputs:
    Win rate, avg win, avg loss, profit factor, EV, per-setup breakdown,
    per-conviction bucket, per-exit-reason, per-hour-of-day.
"""
import csv, json, math, sys, os, argparse
from collections import defaultdict
from datetime import datetime, timezone

# ── Config ────────────────────────────────────────────────────────────────────
FEE_PCT      = 0.0004   # per leg
SLIP_PCT     = 0.0005   # per leg
ROUND_TRIP   = (FEE_PCT + SLIP_PCT) * 2   # total cost per trade

_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shadow_trades.csv")


def _load(csv_path: str, coin_filter=None, min_conf=None):
    rows = []
    if not os.path.exists(csv_path):
        print(f"[backtest] CSV not found: {csv_path}")
        return rows
    with open(csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                if coin_filter and r.get("coin", "").upper() != coin_filter.upper():
                    continue
                conf = float(r.get("confidence") or 0)
                if min_conf and conf < min_conf:
                    continue
                pnl_pct = float(r.get("pnl_pct") or 0)
                pnl_pct -= ROUND_TRIP * 100   # apply fee+slip (pnl_pct is already %)
                rows.append({
                    "ts":        r.get("ts", ""),
                    "coin":      r.get("coin", "?"),
                    "direction": r.get("direction", "?"),
                    "entry":     float(r.get("entry") or 0),
                    "exit":      float(r.get("exit") or 0),
                    "pnl":       float(r.get("pnl") or 0) - abs(float(r.get("pnl") or 0)) * ROUND_TRIP * 2,
                    "pnl_pct":   round(pnl_pct, 4),
                    "reason":    r.get("reason", "?"),
                    "confidence": conf,
                    "win":        pnl_pct > 0,
                })
            except (ValueError, KeyError):
                continue
    return rows


def _metrics(trades):
    if not trades:
        return None
    wins   = [t for t in trades if t["win"]]
    losses = [t for t in trades if not t["win"]]
    n      = len(trades)
    wr     = len(wins) / n
    avg_w  = sum(t["pnl_pct"] for t in wins)  / len(wins)  if wins   else 0
    avg_l  = sum(t["pnl_pct"] for t in losses) / len(losses) if losses else 0
    ev     = wr * avg_w + (1 - wr) * avg_l
    pf     = (sum(t["pnl_pct"] for t in wins) /
              abs(sum(t["pnl_pct"] for t in losses))) if losses else float("inf")
    total  = sum(t["pnl_pct"] for t in trades)
    return {"n": n, "win_rate": round(wr*100,1), "avg_win": round(avg_w,3),
            "avg_loss": round(avg_l,3), "ev": round(ev,3),
            "profit_factor": round(pf,3), "total_pct": round(total,3)}


def _bootstrap_ev(trades, iters=2000):
    """95% CI on EV via bootstrap."""
    if len(trades) < 5:
        return None, None
    import random
    evs = []
    for _ in range(iters):
        sample = [random.choice(trades) for _ in range(len(trades))]
        m = _metrics(sample)
        if m:
            evs.append(m["ev"])
    evs.sort()
    lo = evs[int(0.025 * len(evs))]
    hi = evs[int(0.975 * len(evs))]
    return round(lo, 3), round(hi, 3)


def _print_block(label, m, ci=None):
    if not m:
        print(f"  {label}: no trades")
        return
    ci_str = f"  CI95=[{ci[0]}, {ci[1]}]" if ci else ""
    live_gate = ""
    if m["n"] >= 50 and m["win_rate"] >= 40 and m["profit_factor"] >= 1.2:
        live_gate = "  [OK] LIVE-GATE MET"
    elif m["n"] >= 10:
        missing = []
        if m["win_rate"] < 40:     missing.append(f"WR {m['win_rate']}% < 40%")
        if m["profit_factor"] < 1.2: missing.append(f"PF {m['profit_factor']} < 1.2")
        if m["n"] < 50:            missing.append(f"N={m['n']} < 50")
        live_gate = "  [FAIL] " + ", ".join(missing)
    print(f"  {label}: N={m['n']}  WR={m['win_rate']}%  AvgW={m['avg_win']}%  "
          f"AvgL={m['avg_loss']}%  EV={m['ev']}%{ci_str}  PF={m['profit_factor']}  "
          f"Total={m['total_pct']}%{live_gate}")


def run(csv_path=_CSV, coin_filter=None, min_conf=None, push_sheets=False):
    trades = _load(csv_path, coin_filter, min_conf)
    if not trades:
        print("[backtest] No trades found. Run ORC overnight and try again.")
        return None

    print(f"\n{'='*70}")
    print(f"  BACKTEST REPLAY — {len(trades)} trades  "
          f"(fee+slip={ROUND_TRIP*100:.2f}% per RT)")
    if coin_filter: print(f"  Filter: coin={coin_filter}")
    if min_conf:    print(f"  Filter: min_conf={min_conf}")
    print(f"{'='*70}")

    # Overall
    m_all = _metrics(trades)
    ci = _bootstrap_ev(trades)
    print("\n── OVERALL ─────────────────────────────────────────────────────")
    _print_block("ALL", m_all, ci)

    # Per coin
    print("\n── BY COIN ──────────────────────────────────────────────────────")
    for coin in ("BTC", "ETH", "SOL"):
        t = [x for x in trades if x["coin"] == coin]
        _print_block(coin, _metrics(t))

    # Per exit reason
    print("\n── BY EXIT REASON ───────────────────────────────────────────────")
    reasons = sorted({x["reason"] for x in trades})
    for r in reasons:
        t = [x for x in trades if x["reason"] == r]
        _print_block(r.ljust(12), _metrics(t))

    # Per conviction bucket
    print("\n── BY CONVICTION BUCKET ─────────────────────────────────────────")
    buckets = [(0, 0.50, "<50%"), (0.50, 0.60, "50-60%"),
               (0.60, 0.70, "60-70%"), (0.70, 1.01, "70%+")]
    for lo, hi, label in buckets:
        t = [x for x in trades if lo <= x["confidence"] < hi]
        _print_block(label, _metrics(t))

    # Per hour of day (UTC) — validates time-of-day gate
    print("\n── BY HOUR (UTC) ────────────────────────────────────────────────")
    by_hour = defaultdict(list)
    for x in trades:
        try:
            h = datetime.fromisoformat(x["ts"].replace("Z","")).hour
        except Exception:
            h = -1
        by_hour[h].append(x)
    for h in sorted(by_hour):
        t = by_hour[h]
        m = _metrics(t)
        if m:
            flag = "  [thin hours]" if h in range(2, 6) else ""
            print(f"  UTC {h:02d}:xx  N={m['n']:3d}  WR={m['win_rate']:5.1f}%  "
                  f"EV={m['ev']:+.3f}%  PF={m['profit_factor']}{flag}")

    # Direction breakdown
    print("\n── BY DIRECTION ─────────────────────────────────────────────────")
    for d in ("LONG", "SHORT"):
        t = [x for x in trades if x["direction"] == d]
        _print_block(d, _metrics(t))

    print(f"\n{'='*70}\n")

    if push_sheets:
        from orc.sheet_writer import push_backtest as _push_backtest
        result = _push_backtest(trades, m_all, book="Main")
        print(f"[push_sheets] {json.dumps(result, indent=2)}\n")

    return {"trades": trades, "metrics": m_all}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Samwise ORC backtest replay")
    ap.add_argument("--coin",       default=None,  help="BTC / ETH / SOL")
    ap.add_argument("--min-conf",   default=None,  type=float, help="e.g. 0.60")
    ap.add_argument("--csv",        default=_CSV,  help="path to shadow_trades.csv")
    ap.add_argument("--push-sheets", action="store_true", help="push results to Google Sheets")
    args = ap.parse_args()
    run(csv_path=args.csv, coin_filter=args.coin, min_conf=args.min_conf, push_sheets=args.push_sheets)
