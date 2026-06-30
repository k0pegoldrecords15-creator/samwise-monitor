"""
panel/training/fetch_data.py — Training data pipeline.

Strategy (two-phase):
  1. Bootstrap from archived tier1_binance_v2.db (15m -> aggregate to 1h).
     Gives years of history without hitting any API.
  2. Extend forward with Hyperliquid 1h candles + funding.
     Fills the gap from the archive cutoff to today.

Output: panel/training/data/{COIN}_1h.jsonl
Each line: {"timestamp": <ms>, "open", "high", "low", "close", "volume",
            "funding_rate", "liq_long", "liq_short"}

Usage:
    python -m training.fetch_data --coin BTC
    python -m training.fetch_data --coin all
    python -m training.fetch_data --coin BTC --hl-only   # skip DB bootstrap
"""

import os
import sys
import json
import time
import argparse
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

# Make panel/ importable when run as __main__
_PANEL = Path(__file__).parent.parent
if str(_PANEL) not in sys.path:
    sys.path.insert(0, str(_PANEL))

_DATA_DIR    = Path(__file__).parent / "data"
_ARCHIVE_DB  = (
    Path(r"C:\Users\thugz\Desktop\HXRMES\02 Projects\TRADING ALGORITHM")
    / "_ARCHIVE_cleanup_2026-06-13" / "_ARCHIVE_[Code]" / "tier1_binance_v2.db"
)
COINS        = ["BTC", "ETH", "SOL"]
HL_CANDLE_LIMIT = 5000   # max bars per Hyperliquid request


def _ts_ms_now():
    return int(time.time() * 1000)


def _log(msg):
    print(f"[fetch_data] {datetime.now(timezone.utc).strftime('%H:%M:%S')} {msg}",
          flush=True)


# ── Phase 1: Bootstrap from Binance archive DB ────────────────────────────────

def _agg_15m_to_1h(rows_15m: list) -> list:
    """Aggregate 15m OHLCV rows (sorted by ts) into 1h bars."""
    result = []
    i = 0
    while i + 3 < len(rows_15m):
        group = rows_15m[i:i+4]
        ts, o, h, l, c, v = (
            group[0][0], group[0][1],
            max(r[2] for r in group), min(r[3] for r in group),
            group[3][4], sum(r[5] for r in group),
        )
        result.append({
            "timestamp": ts,          # keep in ms
            "open": o, "high": h, "low": l, "close": c, "volume": v,
            "funding_rate": 0.0,
            "liq_long": 0.0, "liq_short": 0.0,
        })
        i += 4
    return result


def bootstrap_from_db(coin: str) -> list:
    """Pull 15m data from archive DB, aggregate to 1h. Returns list of bar dicts."""
    if not _ARCHIVE_DB.exists():
        _log(f"Archive DB not found: {_ARCHIVE_DB} — skipping bootstrap")
        return []
    try:
        conn = sqlite3.connect(str(_ARCHIVE_DB))
        cur  = conn.cursor()
        cur.execute(
            "SELECT ts, o, h, l, c, v FROM ohlcv WHERE coin = ? ORDER BY ts",
            (coin,)
        )
        rows = cur.fetchall()
        conn.close()
    except Exception as e:
        _log(f"DB read failed for {coin}: {e}")
        return []

    if not rows:
        _log(f"No rows in DB for {coin}")
        return []

    bars = _agg_15m_to_1h(rows)
    _log(f"{coin} DB bootstrap: {len(rows)} 15m rows -> {len(bars)} 1h bars "
         f"(from {_ts_human(bars[0]['timestamp'])} to {_ts_human(bars[-1]['timestamp'])})")
    return bars


def _ts_human(ts_ms):
    return datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")


# ── Phase 2: Extend with Hyperliquid ─────────────────────────────────────────

def fetch_hl_candles(coin: str, since_ms: int = 0) -> list:
    """Pull 1h candles from Hyperliquid from since_ms to now."""
    try:
        from api import hyperliquid as hl
    except ImportError:
        _log("Cannot import api.hyperliquid — run from panel/ directory")
        return []

    bars = []
    end_ms = _ts_ms_now()
    # HL returns newest-first when using endTime, so we page backwards
    cursor_ms = end_ms
    _log(f"{coin} fetching HL candles from {_ts_human(since_ms)} ...")

    while cursor_ms > since_ms:
        try:
            raw = hl.fetch_candles(coin, interval="1h", count=HL_CANDLE_LIMIT,
                                   end_time=cursor_ms)
        except TypeError:
            # older api shim doesn't support end_time
            raw = hl.fetch_candles(coin, interval="1h", count=HL_CANDLE_LIMIT)
            if not raw:
                break
            # can only get the latest batch — take it and stop
            for c in raw:
                ts = int(c.get("t", 0))
                if ts > since_ms:
                    bars.append({
                        "timestamp": ts,
                        "open":   float(c.get("o", 0)),
                        "high":   float(c.get("h", 0)),
                        "low":    float(c.get("l", 0)),
                        "close":  float(c.get("c", 0)),
                        "volume": float(c.get("v", 0)),
                        "funding_rate": 0.0,
                        "liq_long": 0.0, "liq_short": 0.0,
                        "oi_value": 0.0,
                    })
            break

        if not raw:
            break
        for c in raw:
            ts = int(c.get("t", 0))
            if ts > since_ms:
                bars.append({
                    "timestamp": ts,
                    "open":   float(c.get("o", 0)),
                    "high":   float(c.get("h", 0)),
                    "low":    float(c.get("l", 0)),
                    "close":  float(c.get("c", 0)),
                    "volume": float(c.get("v", 0)),
                    "funding_rate": 0.0,
                    "liq_long": 0.0, "liq_short": 0.0,
                })
        oldest = min(int(c.get("t", 0)) for c in raw)
        if oldest <= since_ms or len(raw) < HL_CANDLE_LIMIT:
            break
        cursor_ms = oldest - 1
        time.sleep(0.1)

    bars.sort(key=lambda x: x["timestamp"])
    _log(f"{coin} HL: {len(bars)} new 1h bars")
    return bars


# ── Merge + save ──────────────────────────────────────────────────────────────

def _load_existing(path: Path) -> list:
    bars = []
    if not path.exists():
        return bars
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                bars.append(json.loads(line))
    return bars


def _dedup_sort(bars: list) -> list:
    seen, out = set(), []
    for b in sorted(bars, key=lambda x: x["timestamp"]):
        if b["timestamp"] not in seen:
            seen.add(b["timestamp"])
            out.append(b)
    return out


def fetch_fng_history() -> dict:
    """Fetch up to 1000 days of Fear & Greed history from alternative.me (free).
    Returns {date_str_UTC: int_value} e.g. {"2024-01-15": 72}.
    Neutral (50) used as fallback for any missing dates.
    """
    try:
        import requests as _req
        r = _req.get("https://api.alternative.me/fng/",
                     params={"limit": 1000}, timeout=10)
        r.raise_for_status()
        out = {}
        for entry in r.json().get("data", []):
            ts  = int(entry.get("timestamp", 0))
            val = int(entry.get("value", 50))
            dt  = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
            out[dt] = val
        _log(f"F&G history: {len(out)} days loaded")
        return out
    except Exception as e:
        _log(f"F&G history fetch failed: {e}")
        return {}


def _tag_fng(bars: list, fng: dict) -> list:
    """Attach fear_greed (0-100) to each bar using its UTC date. Default 50."""
    for b in bars:
        ts_ms = b.get("timestamp", 0)
        ts_s  = ts_ms / 1000.0 if ts_ms > 1e12 else ts_ms
        dt    = datetime.fromtimestamp(ts_s, tz=timezone.utc).strftime("%Y-%m-%d")
        b["fear_greed"] = fng.get(dt, 50)
    return bars


def _save(bars: list, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for b in bars:
            f.write(json.dumps(b) + "\n")
    _log(f"Saved {len(bars)} bars -> {path.name}")



def fetch_coin(coin: str, hl_only: bool = False) -> int:
    """Full pipeline for one coin. Returns total bar count."""
    out_path = _DATA_DIR / f"{coin}_1h.jsonl"

    existing = _load_existing(out_path)
    last_ts  = existing[-1]["timestamp"] if existing else 0

    new_bars = []
    if not hl_only and not existing:
        new_bars.extend(bootstrap_from_db(coin))
        last_ts = new_bars[-1]["timestamp"] if new_bars else 0

    hl_bars = fetch_hl_candles(coin, since_ms=last_ts)
    new_bars.extend(hl_bars)

    all_bars = _dedup_sort(existing + new_bars)

    # Tag every bar with Fear & Greed index value for its UTC date
    fng = fetch_fng_history()
    all_bars = _tag_fng(all_bars, fng)

    _save(all_bars, out_path)
    return len(all_bars)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Fetch Samwise RL training data")
    parser.add_argument("--coin", default="BTC",
                        help="BTC | ETH | SOL | all")
    parser.add_argument("--hl-only", action="store_true",
                        help="Skip DB bootstrap, only pull Hyperliquid data")
    args = parser.parse_args()

    coins = COINS if args.coin.lower() == "all" else [args.coin.upper()]
    _DATA_DIR.mkdir(parents=True, exist_ok=True)

    for coin in coins:
        n = fetch_coin(coin, hl_only=args.hl_only)
        _log(f"{coin} done -- {n} total 1h bars in cache")


if __name__ == "__main__":
    main()
