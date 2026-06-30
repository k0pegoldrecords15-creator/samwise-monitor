"""Timing signal — timing verdict for entry readiness.

Extracted from state.py. Pure computation — no external API calls.
"""


def generate_timing_verdict(coin: str, bias_verdict: str, liq_count: int, avg_liq: float, momentum: tuple) -> tuple:
    """Original timing function — maintained for import compatibility.
    Calls generate() internally.
    """
    return generate(coin, bias_verdict, liq_count, avg_liq, momentum)


def generate(coin: str, bias_verdict: str, liq_count: int, avg_liq: float, momentum: tuple) -> tuple:
    """Determine entry timing readiness.

    Args:
        coin: asset symbol
        bias_verdict: GREEN/RED/other
        liq_count: current liquidation count
        avg_liq: session average liquidation count
        momentum: (direction_str, magnitude_float) tuple

    Returns:
        (verdict, emoji, pulse) tuple
    """
    momentum_dir, momentum_mag = momentum
    if momentum_dir == "INSUFFICIENT":
        return ("WAIT", "\u23f8", False)
    bias_dir = "UP" if bias_verdict == "GREEN" else "DOWN" if bias_verdict == "RED" else None
    avg_liq_val = avg_liq if avg_liq and avg_liq > 0 else liq_count
    volume_ratio = (liq_count / avg_liq_val) * 100 if avg_liq_val > 0 else 0
    if bias_dir and momentum_dir in ["UP", "DOWN"]:
        if (bias_dir == "UP" and momentum_dir == "DOWN") or (bias_dir == "DOWN" and momentum_dir == "UP"):
            return ("AGAINST", "\u26a0\ufe0f", True)
    if momentum_dir == "FLAT":
        return ("WAIT", "\u23f8", False)
    if bias_dir and momentum_dir == bias_dir and volume_ratio >= 120:
        return ("READY", "\u26a1", False)
    return ("WAIT", "\u23f8", False)
