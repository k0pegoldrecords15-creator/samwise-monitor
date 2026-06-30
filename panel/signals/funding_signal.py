from typing import Dict, Tuple
from api import hyperliquid
import tunables   # live-editable funding_threshold (no restart)

# HL pays funding hourly. Typical hourly rates: 0.0000005 – 0.000008.
# OLD threshold (0.000008) was sized for 8h convention → voted NEUTRAL ~100% of polls.
# NEW: vote directionally when rate exceeds 0.0000025 (~0.00025%/hr).
# WARNING fires at 0.000010 (~extreme for HL hourly, ~3× normal).
# Confidence is normalized to rate magnitude so weak signals carry less weight.
# 2026-06-16: raised threshold 0.0000025 → 0.000010. The old bar treated baseline
# perp funding (mildly positive at rest) as a SHORT signal, so funding voted SHORT on
# noise nearly 100% of polls — biasing every coin bearish (shorting into up-days) and
# muddying conviction. Funding only carries a contrarian edge when it's STRETCHED, so it
# now stays NEUTRAL until the rate is genuinely elevated. Validate against Orc's win rate.
FUNDING_THRESHOLD   = 0.000010    # below this = NEUTRAL (only vote when funding is stretched)
FUNDING_WARNING     = 0.000020    # above this = EXTREME / mean-reversion risk
FUNDING_CONF_SCALE  = 0.000020    # rate at this level = 1.0 confidence

def generate_funding_signal(coin: str) -> Dict[str, any]:
    """
    Analyze funding rate with HL-hourly-calibrated thresholds.

    Positive funding → longs paying shorts → bearish (SHORT signal).
    Negative funding → shorts paying longs → bullish (LONG signal).
    Confidence is proportional to rate magnitude.
    """
    try:
        funding = hyperliquid.get_funding_rate(coin)

        thr = tunables.get("funding_threshold", FUNDING_THRESHOLD)
        warning = abs(funding) > FUNDING_WARNING
        # Confidence: 0–1 based on how far rate is from threshold
        raw_conf = min(1.0, abs(funding) / FUNDING_CONF_SCALE) if abs(funding) > thr else 0.0

        if funding > thr:
            signal = "SHORT"
            level = "EXTREME" if warning else "NORMAL"
        elif funding < -thr:
            signal = "LONG"
            level = "EXTREME" if warning else "NORMAL"
        else:
            signal = "NEUTRAL"
            level = "NORMAL"

        return {
            "coin": coin,
            "signal_type": "funding",
            "funding_rate": funding,
            "verdict": signal,
            "confidence": round(raw_conf, 3),
            "level": level,
            "raw_value": funding
        }
    except Exception as e:
        print(f"Error generating funding signal for {coin}: {e}")
        return {
            "coin": coin,
            "signal_type": "funding",
            "verdict": "UNKNOWN",
            "confidence": 0.0,
            "level": "ERROR",
            "funding_rate": 0.0,
            "raw_value": 0.0
        }
