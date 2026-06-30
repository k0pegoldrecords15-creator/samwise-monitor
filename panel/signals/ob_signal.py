from typing import Dict, Any
from api import orderbook, hyperliquid

def get_nearest_support(coin: str) -> float:
    """Extract nearest support level (highest bid price) from OB."""
    try:
        ob = hyperliquid.fetch_orderbook(coin)
        levels = ob.get("levels", [])
        bids = levels[0] if len(levels) > 0 else []
        if bids:
            return float(bids[0]['px'])
        return None
    except Exception:
        return None

def generate_ob_signal(coin: str) -> Dict[str, Any]:
    """
    Analyze orderbook imbalance.

    Signals:
    - imbalance > +0.2: BID HEAVY (buying pressure)
    - imbalance < -0.2: ASK HEAVY (selling pressure)
    - between: NEUTRAL
    """
    try:
        imbalance = orderbook.compute_ob_imbalance(coin)
        support_level = get_nearest_support(coin)

        if imbalance > 0.2:
            signal = "LONG"
            reason = "bid_heavy"
        elif imbalance < -0.2:
            signal = "SHORT"
            reason = "ask_heavy"
        else:
            signal = "NEUTRAL"
            reason = "balanced"

        return {
            "coin": coin,
            "signal_type": "orderbook",
            "verdict": signal,
            "imbalance": imbalance,
            "reason": reason,
            "raw_value": imbalance,
            "support_level": support_level
        }
    except Exception as e:
        print(f"Error generating OB signal for {coin}: {e}")
        return {
            "coin": coin,
            "signal_type": "orderbook",
            "verdict": "UNKNOWN",
            "imbalance": 0.0,
            "reason": "error",
            "raw_value": 0.0,
            "support_level": None
        }
