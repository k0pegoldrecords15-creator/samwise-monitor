#!/usr/bin/env python3
"""
HL FLOW WORKER — real order-flow from Hyperliquid's websocket.

Streams every trade for BTC/ETH/SOL, computes REAL CVD (taker buy vs sell),
whale flow (large prints), and trade velocity over a rolling window.

Writes two files (in this same orc/ folder):
  flow_feed.json    — latest snapshot Samwise can read live
  flow_audit.jsonl  — timestamped flow + price, for validate_flow.py to grade

Standalone. Touches nothing in Samwise. Safe to run alongside everything.

Run:  pip install websockets   (once, in Samwise's python env)
      python orc/hl_flow_worker.py     (leave it running)
Stop: Ctrl+C
"""
import asyncio, json, time, sys
from collections import deque
from pathlib import Path

try:
    import websockets
except ImportError:
    sys.exit("Missing dep. Run:  pip install websockets")

WS_URL    = "wss://api.hyperliquid.xyz/ws"
COINS     = ["BTC", "ETH", "SOL"]
WHALE_USD = 50_000      # a print >= this notional counts as a whale
WINDOW_S  = 60          # rolling aggregation window
FLUSH_S   = 2           # how often to write the feed/audit
PING_S    = 30          # HL closes idle sockets ~60s; heartbeat keeps it open

HERE       = Path(__file__).parent
FEED_PATH  = HERE / "flow_feed.json"
AUDIT_PATH = HERE / "flow_audit.jsonl"

# coin -> deque of (ts, notional_usd, is_buy)
trades  = {c: deque() for c in COINS}
last_px = {c: None for c in COINS}

def record(coin, side, px, sz):
    if coin not in trades:
        return
    notional = px * sz
    is_buy = (side == "B")          # HL: B = taker buy (bullish), A = taker sell
    trades[coin].append((time.time(), notional, is_buy))
    last_px[coin] = px

def snapshot():
    now = time.time()
    feed = {}
    for c, dq in trades.items():
        while dq and now - dq[0][0] > WINDOW_S:
            dq.popleft()
        buy  = sum(n for _, n, b in dq if b)
        sell = sum(n for _, n, b in dq if not b)
        whale_net = sum((n if b else -n) for _, n, b in dq if n >= WHALE_USD)
        tot = buy + sell
        feed[c] = {
            "cvd_ratio": round((buy - sell) / tot, 4) if tot else 0.0,  # -1..+1
            "whale_net": round(whale_net, 1),                            # +buy / -sell USD
            "buy_vol":   round(buy, 1),
            "sell_vol":  round(sell, 1),
            "n":         len(dq),
            "price":     last_px[c],
            "ts":        now,
        }
    FEED_PATH.write_text(json.dumps(feed))
    # audit row per coin for offline edge-grading
    with open(AUDIT_PATH, "a") as f:
        for c, d in feed.items():
            if d["price"]:
                f.write(json.dumps({"ts": now, "coin": c, **d}) + "\n")

async def heartbeat(ws):
    while True:
        await asyncio.sleep(PING_S)
        try:
            await ws.send(json.dumps({"method": "ping"}))
        except Exception:
            return

async def flusher():
    while True:
        await asyncio.sleep(FLUSH_S)
        try:
            snapshot()
        except Exception as e:
            print(f"[flow] snapshot error: {e}")

async def consume():
    backoff = 1
    while True:
        try:
            async with websockets.connect(WS_URL, ping_interval=None) as ws:
                for c in COINS:
                    await ws.send(json.dumps({
                        "method": "subscribe",
                        "subscription": {"type": "trades", "coin": c},
                    }))
                print(f"[flow] connected, subscribed: {', '.join(COINS)}")
                backoff = 1
                hb = asyncio.create_task(heartbeat(ws))
                try:
                    async for raw in ws:
                        msg = json.loads(raw)
                        if msg.get("channel") == "trades":
                            for t in msg.get("data", []):
                                try:
                                    record(t["coin"], t["side"],
                                           float(t["px"]), float(t["sz"]))
                                except (KeyError, ValueError):
                                    continue
                finally:
                    hb.cancel()
        except Exception as e:
            print(f"[flow] disconnected ({e}); reconnecting in {backoff}s")
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 60)

async def main():
    print("[flow] starting HL flow worker. Ctrl+C to stop.")
    await asyncio.gather(consume(), flusher())

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n[flow] stopped.")
