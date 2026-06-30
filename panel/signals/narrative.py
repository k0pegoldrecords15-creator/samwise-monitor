"""Narrative signal — generates user-facing trade narrative text.

Extracted from state.py. Uses get_llama_narrative() and coinglass for liq cluster display.
"""

from state import get_llama_narrative
from api import coinglass


def generate_narrative(verdict: str, bias: str, signals_dict: dict, liq_clusters: dict = None, coin: str = None, edge_fade: bool = False) -> tuple:
    """Original narrative function — maintained for import compatibility.
    Calls generate() internally.
    """
    return generate(verdict, bias, signals_dict, liq_clusters, coin, edge_fade)


def generate(verdict: str, bias: str, signals_dict: dict, liq_clusters: dict = None, coin: str = None, edge_fade: bool = False) -> tuple:
    """Generate narrative text from signals + liquidation clusters.

    Args:
        verdict: aggregated verdict string
        bias: bias direction
        signals_dict: full signals dict
        liq_clusters: optional liq cluster dict from coinglass
        coin: asset symbol (passed through for caching)
        edge_fade: edge fade flag

    Returns:
        (narrative_string, edge_fade_flag) tuple
    """
    llama_text = get_llama_narrative(coin, verdict, bias, signals_dict, edge_fade)
    try:
        if liq_clusters and coinglass.is_proximity_warning(liq_clusters):
            liq_price = None
            if liq_clusters.get("above", {}).get("pct_away", 100) <= 0.5:
                liq_price = liq_clusters["above"]["price"]
            elif liq_clusters.get("below", {}).get("pct_away", 100) <= 0.5:
                liq_price = liq_clusters["below"]["price"]
            if liq_price:
                llama_text += f" \u26a0\ufe0f Liq magnet at ${liq_price:,.2f}"
    except AttributeError:
        pass
    if edge_fade:
        llama_text += " \u26a0\ufe0f Edge fading \u2014 reassess or tighten TP"
    return llama_text, edge_fade
