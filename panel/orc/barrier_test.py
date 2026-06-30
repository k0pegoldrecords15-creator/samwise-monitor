#!/usr/bin/env python3
"""
Barrier test — does a Samwise call hit YOUR take-profit before YOUR stop?
Measures calls against your real exit rules (1% TP / 0.5% SL) and real
economics (+$2.70 per win, -$1.50 per loss). Pure stdlib.

Run:  python orc/barrier_test.py

Compares two strategies on the same logged data:
  CALL    = trade Samwise's combined verdict
  OB-only = trade the order-book signal alone (the only one with measured edge)
so you can see whether leaning on OB beats the blended call.
"""
import json, os
from datetime import datetime
from collections import defaultdict

TP = 0.010      # take-profit: 1.0% in your favour
SL = 0.005      # stop-loss:   0.5% against you
MAX_HOLD = 3600 # seconds to wait for a barrier before calling it a timeout
WIN_USD, LOSS_USD = 2.70, 1.50

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "signal_audit.jsonl")

def parse_ts(s):
    try: return datetime.fromisoformat(s).timestamp()
    except Exception:
        try: return float(s)
        except Exception: return None

def ob_vote(r):
    v = r.get("ob")
    try: v = float(v)
    except (TypeError, ValueError): return None
    if v > 0.2: return "LONG"
    if v < -0.2: return "SHORT"
    return None

def call_vote(r):
    d = str(r.get("direction", "")).upper()
    return d if d in ("LONG", "SHORT") else None

def load():
    rows = []
    with open(PATH) as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try: r = json.loads(line)
            except Exception: continue
            t, p = parse_ts(r.get("ts")), r.get("price")
            if t is None or not p: continue
            rows.append((t, r.get("coin"), float(p), r))
    return rows

def resolve(seq, i, direction):
    """Walk forward from row i; return 'win' / 'loss' / 'timeout'."""
    t0, p0 = seq[i][0], seq[i][1]
    for j in range(i + 1, len(seq)):
        if seq[j][0] - t0 > MAX_HOLD:
            return "timeout"
        ret = (seq[j][1] - p0) / p0
        if direction == "LONG":
            if ret >= TP:  return "win"
            if ret <= -SL: return "loss"
        else:  # SHORT
            if ret <= -TP: return "win"
            if ret >= SL:  return "loss"
    return "timeout"

def run(by_coin, vote_fn, label):
    w = l = to = 0
    # only open a NEW trade when flat (previous resolved) — avoids counting
    # the same move hundreds of times from overlapping polls
    for coin, seq in by_coin.items():
        i, n = 0, len(seq)
        while i < n:
            d = vote_fn(seq[i][3])
            if d is None:
                i += 1; continue
            outcome = resolve(seq, i, d)
            if outcome == "win": w += 1
            elif outcome == "loss": l += 1
            else: to += 1
            # skip ahead past MAX_HOLD so trades don't overlap
            t0 = seq[i][0]
            j = i + 1
            while j < n and seq[j][0] - t0 <= MAX_HOLD:
                j += 1
            i = max(j, i + 1)
    decided = w + l
    wr = (w / decided * 100) if decided else 0.0
    net = w * WIN_USD - l * LOSS_USD
    print(f"--- {label} ---")
    print(f"  trades: {w+l+to}  (wins {w}, losses {l}, timeouts {to})")
    print(f"  win-rate (decided only): {wr:.1f}%")
    print(f"  net P&L est: ${net:+.2f}  over {w+l} resolved trades")
    if decided:
        print(f"  per-trade expectancy: ${net/decided:+.3f}")
    # breakeven win-rate for your payoff = 1.50/(2.70+1.50) = 35.7%
    print(f"  (breakeven win-rate at your 2.70/1.50 payoff = 35.7%)\n")

def main():
    if not os.path.exists(PATH):
        print(f"No audit log at {PATH}"); return
    rows = load()
    by_coin = defaultdict(list)
    for t, coin, p, r in rows:
        by_coin[coin].append((t, p, None, r))
    for c in by_coin: by_coin[c].sort(key=lambda x: x[0])
    print(f"Loaded {len(rows)} rows. TP={TP*100:.1f}% SL={SL*100:.1f}% max_hold={MAX_HOLD}s\n")
    run(by_coin, call_vote, "Samwise CALL")
    run(by_coin, ob_vote,   "OB-only")
    print("Read: win-rate must clear 35.7% to be net positive at your payoff.")
    print("But check net P&L — that's the real number. Compare CALL vs OB-only.")

if __name__ == "__main__":
    main()
