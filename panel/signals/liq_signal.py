from typing import Dict
from api import liquidations

def generate_liq_signal(coin: str) -> Dict[str, any]:
    """
    Analyze liquidation flow direction.

    Signals:
    - majority long liq: DOWN (price continuing down)
    - majority short liq: UP (price continuing up)
    - mixed: NEUTRAL
    """
    try:
        long_liq, short_liq, bias = liquidations.analyze_liq_flow(coin)

        total = long_liq + short_liq
        if total == 0:
            signal = "NEUTRAL"
            pct = 0.0
        else:
            pct = max(long_liq, short_liq) / total
            if bias == "DOWN":
                signal = "SHORT"
            elif bias == "UP":
                signal = "LONG"
            else:
                signal = "NEUTRAL"

        return {
            "coin": coin,
            "signal_type": "liquidations",
            "verdict": signal,
            "long_liq_count": long_liq,
            "short_liq_count": short_liq,
            "dominant_pct": pct,
            "raw_value": pct if bias != "NEUTRAL" else 0.0
        }
    except Exception as e:
        print(f"Error generating liq signal for {coin}: {e}")
        return {
            "coin": coin,
            "signal_type": "liquidations",
            "verdict": "UNKNOWN",
            "long_liq_count": 0,
            "short_liq_count": 0,
            "dominant_pct": 0.0,
            "raw_value": 0.0
        }
