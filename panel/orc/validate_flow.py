#!/usr/bin/env python3
"""
VALIDATE FLOW — does the real order-flow data actually predict price?

Reads orc/flow_audit.jsonl (written by hl_flow_worker.py) and grades whether
CVD and whale-flow direction matched the NEXT price move, at several horizons.
This is the gate: only wire a signal into Samwise if it clears edge here first.

Run:  python orc/validate_flow.py   (after the worker has logged a few hours)
"""
import json, os
from bisect import bisect_left
from collections import defaultdict

HORIZONS  = [30, 60, 300, 900]   # seconds ahead to grade
DEADBAND  = 0.0003               # ignore moves < 0.03% (noise)
CVD_VOTE  = 0.15                 # |cvd_ratio| above this = a directional vote
WHALE_VOTE = 1.0                 # |whale_net| USD above this = a vote

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "flow_audit.jsonl")

def load():
    rows = []
    with open(PATH) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("price"):
                rows.append(r)
    return rows

def votes(r):
    out = {}
    cvd = r.get("cvd_ratio", 0)
    if abs(cvd) >= CVD_VOTE:
        out["cvd"] = "LONG" if cvd > 0 else "SHORT"
    wn = r.get("whale_net", 0)
    if abs(wn) >= WHALE_VOTE:
        out["whale"] = "LONG" if wn > 0 else "SHORT"
    return out

def main():
    if not os.path.exists(PATH):
        print(f"No flow audit yet at {PATH}\nRun hl_flow_worker.py first and let it log.")
        return
    rows = load()
    print(f"Loaded {len(rows)} flow rows\n")
    by_coin = defaultdict(list)
    for r in rows:
        by_coin[r["coin"]].append((r["ts"], float(r["price"]), r))
    for c in by_coin:
        by_coin[c].sort(key=lambda x: x[0])

    for horizon in HORIZONS:
        tally = defaultdict(lambda: [0, 0])  # name -> [hits, total]
        for coin, seq in by_coin.items():
            ts = [x[0] for x in seq]
            for i, (t, p, r) in enumerate(seq):
                j = bisect_left(ts, t + horizon)
                if j >= len(seq):
                    break
                ret = (seq[j][1] - p) / p if p else 0.0
                if abs(ret) < DEADBAND:
                    continue
                actual = "LONG" if ret > 0 else "SHORT"
                for name, v in votes(r).items():
                    tally[name][1] += 1
                    if v == actual:
                        tally[name][0] += 1
        print(f"=== horizon {horizon}s (move > {DEADBAND*100:.2f}%) ===")
        print(f"{'signal':<10}{'n':>8}{'hit%':>8}   verdict")
        for name in ["cvd", "whale"]:
            hits, tot = tally[name]
            if not tot:
                print(f"{name:<10}{0:>8}{'--':>8}"); continue
            hr = hits / tot * 100
            tag = "EDGE <<<" if hr > 55 else ("INVERTED?" if hr < 45 else "coinflip")
            print(f"{name:<10}{tot:>8}{hr:>7.1f}%   {tag}")
        print()

    print("Read: >55% = real edge worth wiring into Samwise. ~50% = no signal.")
    print("<45% = predictive but backwards (flip the sign). Validate before trading.")

if __name__ == "__main__":
    main()
