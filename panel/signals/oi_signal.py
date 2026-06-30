"""
Open-Interest Change Signal for ORC.

Rationale
---------
OI rising  + price rising  → new longs entering  → LONG signal
OI rising  + price falling → new shorts entering  → SHORT signal
OI falling                 → positions unwinding  → NEUTRAL (ambiguous)

We compare OI snapshots taken at least OI_WINDOW_SEC apart so a 10-second
poll doesn't compare to itself. First call after startup always returns
NEUTRAL (no prior snapshot).

Threshold: 1.5% OI change in the window is notable on HL perps.
Extreme:   3.0% = high conviction.
2026-06-23: initial implementation.
"""
import time
from typing import Dict, Any

from api import hyperliquid

# ── Tunables ──────────────────────────────────────────────────────────────────
OI_CHANGE_THRESHOLD = 0.015   # 1.5% OI change in window → directional vote
OI_EXTREME          = 0.030   # 3.0% → max confidence
OI_WINDOW_SEC       = 300     # 5-minute lookback window

# in-memory snapshot: coin → {"oi": float, "price": float, "ts": float}
_snapshot: Dict[str, Dict] = {}


def generate_oi_signal(coin: str, current_price: float = None) -> Dict[str, Any]:
    """
    Compare current OI to a 5-min-old snapshot and vote directionally.
    current_price: pass ob.get("support_level") from the already-fetched OB signal.
    """
    _neutral = {
        "coin": coin, "signal_type": "oi",
        "verdict": "NEUTRAL", "confidence": 0.0,
        "raw_value": 0.0, "oi_change_pct": 0.0,
    }
    try:
        oi_now = hyperliquid.get_oi(coin)
        if not oi_now or oi_now <= 0:
            return _neutral

        now  = time.time()
        prev = _snapshot.get(coin)

        # First call — seed snapshot, return NEUTRAL
        if prev is None:
            _snapshot[coin] = {"oi": oi_now, "price": current_price or 0.0, "ts": now}
            return _neutral

        elapsed = now - prev["ts"]
        if elapsed < OI_WINDOW_SEC:
            # Window hasn't elapsed — report last-known direction without updating
            return _neutral

        oi_prev    = prev["oi"]
        change_pct = (oi_now - oi_prev) / (oi_prev + 1e-12)
        abs_chg    = abs(change_pct)

        # Update snapshot for next window
        _snapshot[coin] = {"oi": oi_now, "price": current_price or 0.0, "ts": now}

        if abs_chg < OI_CHANGE_THRESHOLD:
            return {**_neutral, "raw_value": round(change_pct, 6),
                    "oi_change_pct": round(change_pct * 100, 3)}

        # Confidence: 0→1 as change moves from threshold to extreme
        conf = min(1.0, abs_chg / OI_EXTREME)

        # Direction needs price context
        price_prev = prev.get("price") or 0.0
        cp         = current_price or 0.0
        if price_prev > 0 and cp > 0:
            price_up = cp > price_prev
        else:
            price_up = None

        if change_pct > 0:
            # OI rising — new positions building
            if price_up is True:
                verdict = "LONG"
            elif price_up is False:
                verdict = "SHORT"
            else:
                verdict = "NEUTRAL"   # no price reference, skip
        else:
            # OI falling — positions closing, ambiguous direction
            verdict = "NEUTRAL"

        return {
            "coin":          coin,
            "signal_type":   "oi",
            "verdict":       verdict,
            "confidence":    round(conf, 3),
            "raw_value":     round(change_pct, 6),
            "oi_change_pct": round(change_pct * 100, 3),
        }

    except Exception as e:
        print(f"[oi_signal] {coin}: {e}")
        return _neutral
