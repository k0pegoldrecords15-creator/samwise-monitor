"""MTF signal — Multi-timeframe momentum analysis.

Extracted from state.py. Uses market_data for candles, state._cached_get/set for caching.
"""

from state import _cached_get, _cached_set
import market_data


def compute_mtf_signal(coin: str) -> dict:
    """Original MTF function — maintained for import compatibility.
    Calls generate() internally.
    """
    return generate(coin)


def generate(coin: str) -> dict:
    """Real multi-timeframe: 1mx5 (fast) vs 5mx6 (slow) candles from HL. 30s cache.

    Uses explicit cache.get/set so transient API errors are never cached.
    Returns dict with signal/verdict/value/label/fast/slow/confidence.
    """
    cache_key = f"mtf_{coin}"
    cached = _cached_get(cache_key)
    if cached is not None:
        return cached
    try:
        fast_candles = market_data.get_cached_candles(coin, interval='1m', count=5)
        slow_candles = market_data.get_cached_candles(coin, interval='5m', count=6)

        def _dir(candles):
            if len(candles) < 2:
                return "NEUTRAL"
            first, last = candles[0]['c'], candles[-1]['c']
            if last > first * 1.0001:
                return "LONG"
            if last < first * 0.9999:
                return "SHORT"
            return "NEUTRAL"

        fast_dir = _dir(fast_candles)
        slow_dir = _dir(slow_candles)
        if fast_dir == slow_dir and fast_dir != "NEUTRAL":
            val = (fast_candles[-1]['c'] - fast_candles[0]['c']) / fast_candles[0]['c'] if fast_candles else 0.0
            result = {"signal": fast_dir, "value": round(val, 6), "label": "MTF",
                      "fast": fast_dir, "slow": slow_dir, "verdict": fast_dir,
                      "confidence": 0.65}
        else:
            result = {"signal": "NEUTRAL", "value": 0.0, "label": "MTF",
                      "fast": fast_dir, "slow": slow_dir, "verdict": "NEUTRAL",
                      "confidence": 0.0}
        _cached_set(cache_key, result, timeout=60)
        return result
    except Exception as e:
        print(f"[MTF] {coin}: {e}")
        return {"signal": "NEUTRAL", "value": 0.0, "label": "MTF", "verdict": "NEUTRAL", "confidence": 0.0}
