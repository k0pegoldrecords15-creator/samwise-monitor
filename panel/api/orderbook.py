from typing import Dict, Any
from . import hyperliquid

def compute_ob_imbalance(coin: str) -> float:
    """
    Fetch orderbook and compute bid/ask imbalance.
    imbalance = (bid_volume - ask_volume) / (bid_volume + ask_volume)
    Range: -1.0 (ask heavy) to +1.0 (bid heavy)
    """
    try:
        ob = hyperliquid.fetch_orderbook(coin)
        levels = ob.get("levels", [])

        bids = levels[0] if len(levels) > 0 else []
        asks = levels[1] if len(levels) > 1 else []

        # Sum top 10 levels
        bid_volume = sum(float(level['sz']) for level in bids[:10])
        ask_volume = sum(float(level['sz']) for level in asks[:10])

        if bid_volume + ask_volume == 0:
            return 0.0

        imbalance = (bid_volume - ask_volume) / (bid_volume + ask_volume)
        return imbalance
    except Exception as e:
        print(f"Error computing OB imbalance for {coin}: {e}")
        return 0.0
