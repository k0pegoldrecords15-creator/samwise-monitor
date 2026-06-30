import requests
import os
from typing import Dict, Any, Optional

COINGLASS_URL = "https://open-api.coinglass.com/public/v2/liquidation_map"

def fetch_liq_clusters(coin: str) -> Dict[str, Any]:
    """
    Fetch nearest liquidation clusters above/below current price.
    Returns: {
        "coin": str,
        "above": {"price": float, "pct_away": float},
        "below": {"price": float, "pct_away": float},
        "status": "ok" | "error"
    }
    """
    # Coinglass paid API — disabled until key is active
    api_key = os.getenv("COINGLASS_API_KEY")
    if not api_key:
        return {"coin": coin, "status": "disabled"}
    try:
        headers = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        params = {"symbol": f"{coin}USDT"}
        response = requests.get(COINGLASS_URL, params=params, headers=headers, timeout=5)
        response.raise_for_status()
        data = response.json()

        if data.get("code") != 0:
            return {"coin": coin, "status": "error", "message": "API error"}

        result_data = data.get("data", {})
        current_price = float(result_data.get("currentPrice", 0))

        if current_price == 0:
            return {"coin": coin, "status": "no_data"}

        # Extract nearest clusters
        above = None
        below = None

        liquidations = result_data.get("liquidations", [])
        for liq in liquidations:
            price = float(liq.get("price", 0))
            if price > current_price and (above is None or price < above["price"]):
                pct_away = ((price - current_price) / current_price) * 100
                above = {"price": price, "pct_away": pct_away}
            elif price < current_price and (below is None or price > below["price"]):
                pct_away = ((current_price - price) / current_price) * 100
                below = {"price": price, "pct_away": pct_away}

        return {
            "coin": coin,
            "current_price": current_price,
            "above": above,
            "below": below,
            "status": "ok"
        }
    except Exception as e:
        print(f"Error fetching Coinglass liq for {coin}: {e}")
        return {"coin": coin, "status": "error"}

def is_proximity_warning(clusters: Dict[str, Any]) -> bool:
    """Check if any cluster is within 0.5% of current price."""
    if clusters.get("status") != "ok":
        return False

    above = clusters.get("above")
    below = clusters.get("below")

    if above and above.get("pct_away", 100) <= 0.5:
        return True
    if below and below.get("pct_away", 100) <= 0.5:
        return True

    return False
