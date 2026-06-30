"""trade_trigger.py -- fire-and-forget optimizer cycle trigger on N new closes.

Watches orc/shadow_trades.jsonl (canonical engine durable log per summarizer.py)
and orc/shadow_trades.csv (close events from shadow_feeder) INDEPENDENTLY.
Fires run_optimizer_cycle() when EITHER path's trade count grows by >=
MIN_NEW_TRADES (debounced so we don't re-fire within DEBOUNCE_S).

Run history:
  v1 (buggy): _count_durable_log() returned max(jsonl, csv). On every
              `main.py` start, csv rolls via `os.replace(_CSV, archive)`.
              After rollover, csv has ~1 row while jsonl is at 200+, so
              max()=200 forever and the trigger never fires post-rollover.
  v2 (this):  per-path counters (`last_jsonl`, `last_csv`) tracked
              separately. Rollover on either path is detected (count
              drops) and that specific path is re-seeded. Trigger fires
              when EITHER delta >= MIN_NEW_TRADES.

Cross-process mutex provided by state_machine.O_CREAT|O_EXCL lock means a
trade-trigger cycle and the daily 02:00 UTC scheduler cannot collide --
whichever loses the lock race logs status=SKIPPED reason=busy and retries
on the next poll.
"""
from __future__ import annotations

import os
import json
import time
import threading
import logging

LOG = logging.getLogger("llm_optimizer.trade_trigger")

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ORC_DIR   = os.path.dirname(_THIS_DIR)   # one level up → orc/
JSONL_LOG = os.path.join(ORC_DIR, "shadow_trades.jsonl")
CSV_LOG   = os.path.join(ORC_DIR, "shadow_trades.csv")
STATE_F = os.path.join(_THIS_DIR, ".trade_trigger_state.json")  # stays in llm_optimizer/

MIN_NEW_TRADES = int(os.getenv("ORC_TRIG_MIN_TRADES", "50"))
DEBOUNCE_S = int(os.getenv("ORC_TRIG_DEBOUNCE_S", "1800"))   # 30 min
POLL_S = int(os.getenv("ORC_TRIG_POLL_S", "60"))             # 60s


def _count_both() -> tuple[int, int]:
    """Return (jsonl_closed_count, csv_trade_count) INDEPENDENTLY.

    jsonl: counts lines whose JSON contains `"is_close": true|true` (the
            engine's close-event marker; cheap substring filter).
    csv:   counts non-header rows (anything with 'pnl' as a field name);
            tolerates a header row in fresh CSVs.
    Returns (0, 0) on missing/malformed files -- never raises.
    """
    jsonl_n = 0
    csv_n = 0
    if os.path.exists(JSONL_LOG):
        try:
            with open(JSONL_LOG, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if '"is_close": true' in line or '"is_close":true' in line:
                        jsonl_n += 1
        except Exception as e:
            LOG.warning("jsonl count failed: %s", e)
    if os.path.exists(CSV_LOG):
        try:
            with open(CSV_LOG, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.strip() and "pnl" in line.lower():
                        csv_n += 1
        except Exception as e:
            LOG.warning("csv count failed: %s", e)
    return jsonl_n, csv_n


def _read_state() -> dict:
    try:
        with open(STATE_F) as f: return json.load(f) or {}
    except Exception: return {}


def _write_state(d: dict) -> None:
    try:
        with open(STATE_F, "w") as f: json.dump(d, f)
    except Exception: pass


def _watch_loop() -> None:
    """Single daemon thread. Never raises."""
    state = _read_state()
    last_jsonl = int(state.get("last_jsonl", -1))
    last_csv = int(state.get("last_csv", -1))
    last_fire = float(state.get("last_fire", 0.0))

    if last_jsonl < 0 and last_csv < 0:
        # First boot ever: seed counts to current so we don't fire on old logs.
        last_jsonl, last_csv = _count_both()
        _write_state({"last_jsonl": last_jsonl, "last_csv": last_csv,
                      "last_fire": last_fire})
        LOG.info("trade_trigger: seeded jsonl=%d csv=%d (no fire on first boot)",
                 last_jsonl, last_csv)

    while True:
        try:
            curr_j, curr_c = _count_both()
            state_dirty = False

            # 1. Detect rolls: if EITHER count shrank, that path reset -> re-seed.
            if curr_c < last_csv:
                LOG.info("trade_trigger: csv rotated (was=%d now=%d); re-seed",
                         last_csv, curr_c)
                last_csv = curr_c
                state_dirty = True
            if curr_j < last_jsonl:
                LOG.info("trade_trigger: jsonl rotated (was=%d now=%d); re-seed",
                         last_jsonl, curr_j)
                last_jsonl = curr_j
                state_dirty = True

            # 2. Either-side growth trigger.
            dj = curr_j - last_jsonl
            dc = curr_c - last_csv
            if (dj >= MIN_NEW_TRADES or dc >= MIN_NEW_TRADES) and \
               (time.time() - last_fire) > DEBOUNCE_S:
                # Late import keeps the thread's module globals isolated
                # from orchestrator state.
                from . import run_optimizer_cycle
                result = run_optimizer_cycle(force=False)
                LOG.info("trade_trigger: fired (dj=%d dc=%d) status=%s reason=%s",
                         dj, dc, result.get("status"),
                         (result.get("reason") or "")[:80])
                last_jsonl = curr_j
                last_csv = curr_c
                last_fire = time.time()
                state_dirty = True

            if state_dirty:
                _write_state({"last_jsonl": last_jsonl, "last_csv": last_csv,
                              "last_fire": last_fire})
        except Exception as e:
            LOG.warning("trade_trigger: loop iteration failed: %s", e)
        time.sleep(POLL_S)


def start() -> threading.Thread:
    """Start the watch thread. Returns the thread (test hook)."""
    t = threading.Thread(target=_watch_loop, daemon=True, name="opt-trade-trigger")
    t.start()
    LOG.info("trade_trigger: started (min_new=%d, debounce_s=%d, poll_s=%d)",
             MIN_NEW_TRADES, DEBOUNCE_S, POLL_S)
    return t
