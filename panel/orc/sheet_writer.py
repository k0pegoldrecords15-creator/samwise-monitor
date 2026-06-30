"""
Pushes backtest data to CSV files ready for Google Sheets.
No auth, no Google Cloud, no bullshit. Just CSVs on your desktop.
Open the CSV → Ctrl+A → Ctrl+C → paste into your sheet.

Usage:
    from orc.sheet_writer import push_backtest
    push_backtest(trades, metrics, run_id="run_001")
"""

import csv, json, os
from pathlib import Path
from datetime import datetime, timezone

_DESKTOP = Path(os.environ.get("USERPROFILE", "C:/Users/thugz")) / "Desktop"
_OUT = _DESKTOP / "samwise_backtest_data"

_TRADE_HEADERS = [
    "Timestamp", "Coin", "Direction", "Book",
    "Entry", "Exit", "PnL ($)", "PnL (%)",
    "Exit Reason", "Confidence", "Win", "R-Multiple", "Run ID"
]

_SUMMARY_HEADERS = [
    "Run ID", "Date", "Book", "Trades", "Win Rate %", "Avg Win %", "Avg Loss %",
    "EV %", "Profit Factor", "Total $ PnL", "Total % PnL",
    "Avg R-Multiple", "Losing Streak", "Trail Capture %",
    "Gross Win $", "Gross Loss $"
]

def _r_multiple(pnl_pct: float, stop_pct: float = 0.5) -> float:
    return round(pnl_pct / stop_pct, 2) if stop_pct and pnl_pct else 0.0

def push_trades(trades: list, run_id: str, book: str = "Main"):
    _OUT.mkdir(parents=True, exist_ok=True)
    path = _OUT / "trades.csv"
    exists = path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if not exists:
            w.writerow(_TRADE_HEADERS)
        for t in trades:
            pnl = t.get("pnl", 0)
            pnl_pct = t.get("pnl_pct", 0)
            w.writerow([
                str(t.get("ts", "")), t.get("coin", ""), t.get("direction", ""), book,
                t.get("entry", ""), t.get("exit", ""),
                round(float(pnl), 2) if pnl else 0,
                round(float(pnl_pct), 4) if pnl_pct else 0,
                t.get("reason", ""), t.get("confidence", ""),
                "Yes" if float(pnl) > 0 else "No",
                _r_multiple(float(pnl_pct)) if pnl_pct else 0,
                run_id,
            ])
    return {"status": "ok", "path": str(path), "rows": len(trades)}

def push_summary(metrics: dict, run_id: str, book: str = "Main"):
    _OUT.mkdir(parents=True, exist_ok=True)
    path = _OUT / "summary.csv"
    exists = path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if not exists:
            w.writerow(_SUMMARY_HEADERS)
        w.writerow([
            run_id, datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), book,
            metrics.get("n", metrics.get("trades_analyzed", 0)),
            metrics.get("win_rate", ""), metrics.get("avg_win", ""),
            metrics.get("avg_loss", ""), metrics.get("ev", ""),
            metrics.get("profit_factor", ""), metrics.get("total_realized_pnl", ""),
            metrics.get("total_pct", ""), metrics.get("avg_r_multiple", ""),
            metrics.get("current_losing_streak", ""),
            metrics.get("pct_winners_trail_captured", ""),
            metrics.get("gross_win_usd", ""), metrics.get("gross_loss_usd", ""),
        ])
    return {"status": "ok", "path": str(path)}

def push_backtest(trades: list, metrics: dict, run_id: str = None, book: str = "Main"):
    if run_id is None:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    t = push_trades(trades, run_id, book)
    s = push_summary(metrics, run_id, book)
    return {"trades": t, "summary": s, "run_id": run_id}

def auth_available():
    return True

if __name__ == "__main__":
    test_trades = [
        {"ts": "2026-06-27T12:00:00Z", "coin": "BTC", "direction": "LONG",
         "entry": 50000, "exit": 51000, "pnl": 1000, "pnl_pct": 2.0,
         "reason": "take_profit", "confidence": 0.75},
    ]
    print(json.dumps(push_backtest(test_trades, {"n": 1, "win_rate": 100}, run_id="test"), indent=2))
