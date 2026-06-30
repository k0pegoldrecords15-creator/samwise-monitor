"""
Continuous training rotation -- cycles BTC -> ETH -> SOL -> BTC -> ...
until you Ctrl+C. Each pass gives all three coins a fresh 200k-step policy.

Usage:
  python panel\training\rotate_train.py
  python panel\training\rotate_train.py --coins ETH SOL   # skip BTC
  python panel\training\rotate_train.py --passes 3        # stop after 3 full rounds

Overseer will take over auto-retraining on collapse once policies are stable.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PANEL = Path(__file__).parent.parent
TRAIN = Path(__file__).parent / "train.py"

def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S")

def train_coin(coin: str) -> bool:
    """Run train.py for one coin. Returns True on success."""
    print(f"\n[{_ts()}] -- Starting {coin} --------------------------")
    result = subprocess.run(
        [sys.executable, str(TRAIN), "--coin", coin],
        cwd=str(PANEL),
    )
    ok = result.returncode == 0
    status = "[OK] done" if ok else f"[FAIL] failed (rc={result.returncode})"
    print(f"[{_ts()}] {coin}: {status}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coins", nargs="+", default=["BTC", "ETH", "SOL"],
                    choices=["BTC", "ETH", "SOL"])
    ap.add_argument("--passes", type=int, default=0,
                    help="Stop after N full rounds (0 = run forever)")
    args = ap.parse_args()

    coins = args.coins
    max_passes = args.passes
    passed = 0

    print(f"[{_ts()}] Rotation started -- coins: {coins}"
          + (f", passes: {max_passes}" if max_passes else ", infinite (Ctrl+C to stop)"))

    try:
        while True:
            passed += 1
            print(f"\n[{_ts()}] === PASS {passed} ===============================")
            for coin in coins:
                train_coin(coin)
            print(f"\n[{_ts()}] Pass {passed} complete.")
            if max_passes and passed >= max_passes:
                print(f"[{_ts()}] Reached {max_passes} passes -- stopping.")
                break
            print(f"[{_ts()}] Cooling down 30s before next pass...")
            time.sleep(30)
    except KeyboardInterrupt:
        print(f"\n[{_ts()}] Stopped after {passed} pass(es). Overseer handles collapse retrains from here.")


if __name__ == "__main__":
    main()
