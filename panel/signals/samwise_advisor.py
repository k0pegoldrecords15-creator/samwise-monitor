"""
samwise_advisor.py — turns the live market_feed.json into Samwise advisory output.

Consumes the worker's feed (flow_bias, whale_bias, whale_alerts, etc.) and emits:
  - per-coin composite call (bias + confidence + one-line reasoning)
  - interrupt-worthy whale alerts as ready-to-speak strings
  - a compact summary block for the Copilot UI / voice

Dependency-free, Python 3.6+. Use either:
    from signals.samwise_advisor import advise, load_feed
    advice = advise(load_feed())                 # reads market_feed.json
    advice = advise(state["market"])             # or pass already-synced dict
"""

import json
import os


# --- Locate _shared/market_feed.json by walking up from this file ---
def _find_feed():
    here = os.path.dirname(os.path.abspath(__file__))
    d = here
    while True:
        cand = os.path.join(d, "_shared", "market_feed.json")
        if os.path.exists(cand):
            return cand
        parent = os.path.dirname(d)
        if parent == d:  # reached drive root
            return None
        d = parent


def load_feed(path=None):
    p = path or _find_feed()
    if not p or not os.path.exists(p):
        return {}
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except (ValueError, OSError):
        return {}


# --- Scoring ---
_FLOW = {"strong_bullish": 2, "bullish": 1, "neutral": 0, "bearish": -1}
_WHALE = {"bullish": 1, "neutral": 0, "bearish": -1}


def _composite(flow_bias, whale_bias, sample):
    """Combine order-flow and whale direction into one call + confidence."""
    f = _FLOW.get(flow_bias, 0)
    w = _WHALE.get(whale_bias, 0)
    score = f + w

    if score >= 2:
        call = "bullish"
    elif score <= -1:
        call = "bearish"
    else:
        call = "neutral"

    agree = (f > 0 and w > 0) or (f < 0 and w < 0)
    conflict = (f > 0 and w < 0) or (f < 0 and w > 0)
    conf = 0.5 + (0.2 if agree else 0.0) - (0.2 if conflict else 0.0)
    conf += min(sample or 0, 20) / 20.0 * 0.3
    conf = round(max(0.0, min(1.0, conf)), 2)

    if conflict:
        call = "conflicting"

    return {"call": call, "confidence": conf, "flow": flow_bias, "whale": whale_bias}


def advise(feed):
    """Main entry. Returns structured advice + human-readable summary lines."""
    if not feed:
        return {"ok": False, "reason": "no feed", "coins": {}, "alerts": [],
                "summary": ["No market feed available."]}

    coins = {}
    summary = []

    for t in feed.get("trending", []):
        coin = t.get("coin")
        if not coin:
            continue
        c = _composite(t.get("flow_bias", "neutral"),
                       t.get("whale_bias", "neutral"),
                       t.get("whale_sample_size", 0))
        c["flow_ratio"] = t.get("flow_ratio")
        c["whale_buy_pct"] = t.get("whale_buy_pct")
        c["trade_count"] = t.get("trade_count")
        coins[coin] = c
        summary.append(
            "{coin}: {call} ({conf}%) - flow {flow} ({ratio}x), "
            "whales {whale} ({buy}% buy)".format(
                coin=coin, call=c["call"].upper(), conf=int(c["confidence"] * 100),
                flow=c["flow"], ratio=c["flow_ratio"], whale=c["whale"],
                buy=c["whale_buy_pct"],
            )
        )

    alerts = []
    for a in feed.get("whale_alerts", []):
        notional = a.get("notional", 0) or 0
        msg = "{sev} whale: {coin} ${amt:,.0f} aggressive {side}".format(
            sev=str(a.get("severity", "")).upper(), coin=a.get("coin"),
            amt=notional, side=a.get("side_label", ""),
        )
        alerts.append({"coin": a.get("coin"), "severity": a.get("severity"),
                       "message": msg, "should_interrupt": bool(a.get("should_interrupt"))})

    return {
        "ok": True,
        "asof": feed.get("asof"),
        "coins": coins,
        "alerts": alerts,
        "summary": summary or ["No active coins yet - waiting for trades."],
    }


if __name__ == "__main__":
    try:
        out = advise(load_feed())
        print("as of {}".format(out.get("asof")))
        for line in out["summary"]:
            print("  " + line)
        for a in out["alerts"]:
            flag = " <-- INTERRUPT" if a["should_interrupt"] else ""
            print("  ! " + a["message"] + flag)
    except Exception as e:  # never crash opaquely
        import traceback
        print("samwise_advisor error: {}: {}".format(type(e).__name__, e))
        traceback.print_exc()
