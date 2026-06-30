"""CVD signal — Cumulative Volume Delta from OHLCV candles.

Extracted from state.py. Uses market_data for candles, state._cached_get/set for caching.
"""

from state import _cached_get, _cached_set
import market_data


def get_cvd_signal(coin: str) -> dict:
    """Original CVD function — maintained for import compatibility.
    Calls generate() internally.
    """
    return generate(coin)


def generate(coin: str) -> dict:
    """CVD from OHLCV: bull candle = buy vol, bear candle = sell vol. Net ratio -> verdict.
    Fetches 20x5m candles from HL, 30s cache.

    Uses explicit cache.get/set so transient API errors are never cached.
    """
    cache_key = f"cvd_{coin}"
    cached = _cached_get(cache_key)
    if cached is not None:
        return cached
    try:
        candles = market_data.get_cached_candles(coin, interval='5m', count=20)
        if len(candles) < 3:
            raise ValueError("insufficient candles")
        net_cvd = 0.0
        total_vol = 0.0
        for c in candles:
            v = float(c.get('v', 0))
            delta = float(c.get('c', 0)) - float(c.get('o', 0))
            net_cvd += v if delta > 0 else (-v if delta < 0 else 0)
            total_vol += v
        if total_vol == 0:
            raise ValueError("zero volume")
        ratio = net_cvd / total_vol
        if ratio > 0.08:
            verdict = "LONG";  conf = round(min(ratio * 2.5, 0.80), 3)
        elif ratio < -0.08:
            verdict = "SHORT"; conf = round(min(abs(ratio) * 2.5, 0.80), 3)
        else:
            verdict = "NEUTRAL"; conf = 0.0
        sig = {"signal": verdict, "value": round(ratio, 4), "label": "CVD",
               "verdict": verdict, "confidence": conf}
        _cached_set(cache_key, sig, timeout=60)
        return sig
    except Exception as e:
        print(f"[CVD] {coin}: {e}")
        return {"signal": "NEUTRAL", "value": 0.0, "label": "CVD", "verdict": "NEUTRAL", "confidence": 0.0}
