from typing import Dict, Tuple
from . import hyperliquid

def analyze_liq_flow(coin: str, lookback_trades: int = 50) -> Tuple[int, int, str]:
    """
    Analyze recent liquidation flow.
    Returns: (long_liq_count, short_liq_count, direction_bias)
    Bias: "UP" (shorts liq'd), "DOWN" (longs liq'd), "NEUTRAL"
    """
    try:
        trades = hyperliquid.fetch_recent_trades(coin)

        # Filter to recent trades and estimate liq flow
        recent = trades[-lookback_trades:] if len(trades) > lookback_trades else trades

        long_liq = 0
        short_liq = 0

        for trade in recent:
            # Estimate liquidation by trade size (>0.5 BTC likely includes liq)
            size = float(trade.get("sz", 0))
            side = trade.get("side", "")

            # Heuristic: larger trades (>0.5) likely include liquidations
            if size > 0.5:
                if side == "B":  # Aggressive buyer (short liquidated)
                    short_liq += 1
                elif side == "A":  # Aggressive seller (long liquidated)
                    long_liq += 1

        if long_liq + short_liq == 0:
            return 0, 0, "NEUTRAL"

        total = long_liq + short_liq
        long_pct = long_liq / total
        short_pct = short_liq / total

        if long_pct > 0.65:
            bias = "DOWN"  # Longs being liquidated → price going down
        elif short_pct > 0.65:
            bias = "UP"  # Shorts being liquidated → price going up
        else:
            bias = "NEUTRAL"

        return long_liq, short_liq, bias
    except Exception as e:
        print(f"Error analyzing liq flow for {coin}: {e}")
        return 0, 0, "NEUTRAL"
