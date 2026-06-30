import requests
from typing import Dict, Any, List

BASE_URL = "https://api.hyperliquid.xyz/info"
HL_WALLET = "0x485d148217ed52472164650143AFbE10999abA04"

def fetch_meta_and_contexts() -> Dict[str, Any]:
    """Fetch metadata and asset contexts (includes funding rates)."""
    payload = {"type": "metaAndAssetCtxs"}
    response = requests.post(BASE_URL, json=payload, timeout=10)
    response.raise_for_status()
    return response.json()

def fetch_orderbook(coin: str) -> Dict[str, Any]:
    """Fetch L2 orderbook for a coin."""
    payload = {"type": "l2Book", "coin": coin}
    response = requests.post(BASE_URL, json=payload, timeout=10)
    response.raise_for_status()
    return response.json()

def fetch_recent_trades(coin: str) -> List[Dict[str, Any]]:
    """Fetch recent trades/liquidations for a coin."""
    payload = {"type": "recentTrades", "coin": coin}
    response = requests.post(BASE_URL, json=payload, timeout=10)
    response.raise_for_status()
    return response.json()

def fetch_candles(coin: str, interval: str = "1m", count: int = 20) -> List[Dict[str, Any]]:
    """
    Fetch OHLCV candles from Hyperliquid.
    interval: "1m", "5m", "15m", "1h", etc.
    Returns list of dicts: {t, o, h, l, c, v} (ms timestamp, OHLCV floats).
    Empty list on any error.
    """
    import time as _time
    now_ms = int(_time.time() * 1000)
    interval_ms = {"1m": 60_000, "5m": 300_000, "15m": 900_000,
                   "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}.get(interval, 60_000)
    start_ms = now_ms - interval_ms * count
    payload = {
        "type": "candleSnapshot",
        "req": {"coin": coin, "interval": interval, "startTime": start_ms, "endTime": now_ms}
    }
    try:
        response = requests.post(BASE_URL, json=payload, timeout=8)
        response.raise_for_status()
        raw = response.json()
        candles = []
        for c in raw:
            candles.append({
                "t": c.get("t") or c.get("T"),
                "o": float(c.get("o") or c.get("open", 0)),
                "h": float(c.get("h") or c.get("high", 0)),
                "l": float(c.get("l") or c.get("low", 0)),
                "c": float(c.get("c") or c.get("close", 0)),
                "v": float(c.get("v") or c.get("volume", 0)),
            })
        return candles
    except Exception as e:
        print(f"[hyperliquid] candle fetch error ({coin} {interval}): {e}")
        return []


def fetch_account_state(address: str = HL_WALLET) -> Dict[str, Any]:
    """Real equity, margin, and open positions for a HL address (read-only, no auth)."""
    try:
        r = requests.post(BASE_URL, json={"type": "clearinghouseState", "user": address}, timeout=8)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        print(f"[hl] account state error: {e}")
        return {}

def fetch_user_fills(address: str = HL_WALLET, limit: int = 20) -> List[Dict[str, Any]]:
    """Recent closed fills for a HL address."""
    try:
        r = requests.post(BASE_URL, json={"type": "userFills", "user": address}, timeout=8)
        r.raise_for_status()
        fills = r.json() or []
        return fills[-limit:]
    except Exception as e:
        print(f"[hl] user fills error: {e}")
        return []

def get_funding_rate(coin: str) -> float:
    """Extract funding rate for a coin (0-indexed from metaAndAssetCtxs)."""
    try:
        data = fetch_meta_and_contexts()
        metadata = data[0]
        asset_ctxs = data[1]
        universe = metadata.get("universe", [])
        for idx, asset_info in enumerate(universe):
            if asset_info.get("name") == coin:
                ctx = asset_ctxs[idx]
                funding_raw = ctx.get("funding", 0)
                return float(funding_raw)
        return 0.0
    except Exception as e:
        print(f"Error fetching funding for {coin}: {e}")
        return 0.0

def get_oi(coin: str) -> float:
    """Extract open interest (USD-denominated) for a coin from metaAndAssetCtxs.
    openInterest is returned as a string by HL (e.g. "12345.6").
    """
    try:
        data = fetch_meta_and_contexts()
        universe = data[0].get("universe", [])
        ctxs     = data[1]
        for idx, asset in enumerate(universe):
            if asset.get("name") == coin:
                oi = ctxs[idx].get("openInterest", "0") or "0"
                return float(oi)
        return 0.0
    except Exception as e:
        print(f"Error fetching OI for {coin}: {e}")
        return 0.0
