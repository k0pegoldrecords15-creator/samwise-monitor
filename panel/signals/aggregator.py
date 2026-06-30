from typing import Dict, List, Tuple

def aggregate_signals(signals: List[Dict]) -> Tuple[str, str, float]:
    """
    Combine signals (funding, OB, liq, cvd, mtf, …) into verdict + confidence.

    Signals can carry an optional 'confidence' key (0–1). Signals without it
    default to 1.0 (full vote weight). This lets weak signals contribute less.

    GREEN: 2+ aligned votes, 0 opposing — highest confidence possible
    AMBER: directional lean but incomplete alignment
    RED: direct contradiction (longs vs shorts both voted)

    Returns: (verdict, bias, agg_confidence)
    """
    verdicts: Dict[str, str] = {}
    confidences: Dict[str, float] = {}

    for signal in signals:
        signal_type = signal.get("signal_type")
        verdict = signal.get("verdict")
        conf = float(signal.get("confidence", 1.0))
        if signal_type and verdict and verdict not in ("UNKNOWN", "ERROR"):
            verdicts[signal_type] = verdict
            confidences[signal_type] = conf

    long_votes   = sum(1   for k, v in verdicts.items() if v == "LONG")
    short_votes  = sum(1   for k, v in verdicts.items() if v == "SHORT")
    neutral_votes= sum(1   for k, v in verdicts.items() if v == "NEUTRAL")
    long_weight  = sum(confidences[k] for k, v in verdicts.items() if v == "LONG")
    short_weight = sum(confidences[k] for k, v in verdicts.items() if v == "SHORT")
    total        = len(verdicts)
    total_weight = sum(confidences.values()) or 1.0

    if total < 2:
        return "AMBER", "NEUTRAL", 0.0

    def _conf(weight: float) -> float:
        return round(weight / total_weight, 3)

    # Decision tree
    if long_votes >= 2 and short_votes == 0:
        return "GREEN", "LONG", _conf(long_weight)
    elif short_votes >= 2 and long_votes == 0:
        return "GREEN", "SHORT", _conf(short_weight)
    elif long_votes > 0 and short_votes > 0:
        # Direct contradiction — more weight wins but label RED
        bias = "LONG" if long_weight >= short_weight else "SHORT"
        return "RED", "NEUTRAL", 0.0
    elif neutral_votes == total:
        return "AMBER", "NEUTRAL", 0.0
    else:
        if long_votes > short_votes:
            return "AMBER", "LONG", _conf(long_weight)
        elif short_votes > long_votes:
            return "AMBER", "SHORT", _conf(short_weight)
        else:
            return "AMBER", "NEUTRAL", 0.0
