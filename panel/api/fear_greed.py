import requests
from typing import Dict, Any

FNG_URL = "https://api.alternative.me/fng/"

def fetch_fear_greed_index() -> Dict[str, Any]:
    """
    Fetch Fear & Greed Index from alternative.me.
    Returns: {
        "value": int (0-100),
        "value_classification": str (e.g., "Greed"),
        "timestamp": str
    }
    """
    try:
        response = requests.get(FNG_URL, params={"limit": 1}, timeout=5)
        response.raise_for_status()
        data = response.json()

        if data.get("data") and len(data["data"]) > 0:
            entry = data["data"][0]
            return {
                "value": int(entry.get("value", 0)),
                "classification": entry.get("value_classification", "Unknown"),
                "timestamp": entry.get("timestamp"),
                "status": "ok"
            }
        return {"value": 0, "classification": "Unknown", "status": "no_data"}
    except Exception as e:
        print(f"Error fetching Fear & Greed Index: {e}")
        return {"value": 0, "classification": "Unknown", "status": "error"}

def get_fng_color(value: int) -> str:
    """Return color class for FNG value."""
    if value <= 25:
        return "red"
    elif value <= 45:
        return "orange"
    elif value <= 55:
        return "grey"
    elif value <= 75:
        return "green"
    else:
        return "dark_green"
