"""
risk_metrics.py — Backend computation of risk metrics for active positions.

Directive 1: Calculate all math, thresholds, and time-decay functions in Python
before building the LLM payload. No logic in prompts.

Directive 2: Standardise the injectable data block with key-value layout.

Computes:
  • Time-decayed confidence (exponential decay based on signal age)
  • Adverse velocity (% price change against position over last 3 candles)
  • TP distance relative to current ATR
  • Composite risk score 0–10
"""

import math
import market_data

# ---- Constants -------------------------------------------------------------
_SIGNAL_HALF_LIFE_S = 120         # 2-minute half-life for confidence time-decay
_DEFAULT_TP_PCT = 0.01            # default TP = 1% from entry (matches shadow feeder)
_CANDLE_INTERVAL = '5m'           # scalping timeframe for velocity / ATR
_ATR_PERIODS = 20                 # true-range periods for ATR (fetches periods+1 candles)
_VELOCITY_COUNT = 3               # bars for adverse velocity


# =============================================================================
# ATR
# =============================================================================

def compute_atr(coin: str, interval: str = _CANDLE_INTERVAL,
                count: int = _ATR_PERIODS) -> float:
    """Average True Range from OHLCV candles (true-range method).

    Returns 0.0 on failure or insufficient data — callers treat 0 as "unknown".
    """
    candles = market_data.get_cached_candles(coin, interval=interval, count=count + 1)
    if not candles or len(candles) < 2:
        return 0.0
    trs = []
    prev_c = candles[0]['c']
    for c in candles[1:]:
        h, l, pc = c['h'], c['l'], prev_c
        tr = max(h - l, abs(h - pc), abs(l - pc))
        trs.append(tr)
        prev_c = c['c']
    return sum(trs) / len(trs) if trs else 0.0


# =============================================================================
# ADVERSE VELOCITY
# =============================================================================

def compute_adverse_velocity(
    coin: str,
    side: str,
    entry_price: float,
    current_price: float,
    candle_count: int = _VELOCITY_COUNT,
) -> float:
    """% price change per candle *adverse* to the position over the last N candles.

    For LONG:  adverse = price going DOWN  (negative % per candle → positive return)
    For SHORT: adverse = price going UP    (positive % per candle → positive return)

    Returns 0.0 if insufficient candle data.
    """
    candles = market_data.get_cached_candles(
        coin, interval=_CANDLE_INTERVAL, count=candle_count + 1,
    )
    if not candles or len(candles) < 2:
        return 0.0

    closes = [c['c'] for c in candles[-candle_count:]]
    total_adverse = 0.0

    prev = float(entry_price) if entry_price > 0 else closes[0]
    for close in closes:
        if prev <= 0:
            prev = close
            continue
        pct = (close - prev) / prev * 100.0
        if side.upper() == 'LONG' and pct < 0:
            total_adverse += abs(pct)
        elif side.upper() == 'SHORT' and pct > 0:
            total_adverse += pct
        prev = close

    return round(total_adverse / candle_count, 4) if candle_count > 0 else 0.0


# =============================================================================
# TIME-DECAYED CONFIDENCE
# =============================================================================

def compute_decayed_confidence(
    original_confidence: float,
    signal_age_seconds: float = None,
    half_life_s: float = _SIGNAL_HALF_LIFE_S,
) -> float:
    """Exponential time-decay of a confidence score.

        decayed = original × e^(-age / half_life)

    After `half_life_s` the score is ~37% of original.
    Returns `original_confidence` unchanged when age is None or ≤ 0.
    """
    if signal_age_seconds is None or signal_age_seconds <= 0:
        return float(original_confidence or 0)
    decay = math.exp(-float(signal_age_seconds) / half_life_s)
    return round(float(original_confidence or 0) * decay, 4)


# =============================================================================
# TP DISTANCE (ATR-NORMALISED)
# =============================================================================

def compute_tp_distance_atr(
    entry_price: float,
    current_price: float,
    side: str,
    atr: float,
    tp_pct: float = _DEFAULT_TP_PCT,
) -> float:
    """How far current price is from the take-profit target, expressed in ATR multiples.

    A smaller number = closer to TP (good).  Returns 0.0 when ATR is unavailable.
    """
    if atr <= 0 or entry_price <= 0:
        return 0.0
    if side.upper() == 'LONG':
        tp_price = entry_price * (1.0 + tp_pct)
    else:
        tp_price = entry_price * (1.0 - tp_pct)
    return round(abs(tp_price - current_price) / atr, 2)


# =============================================================================
# LIQUIDATION DISTANCE
# =============================================================================

def compute_liq_distance_pct(current_price: float, liq_price: float = None) -> float:
    """% distance from current price to liquidation price.

    Returns -1.0 when liquidation price is unknown. Callers check for this sentinel.
    """
    if not liq_price or liq_price <= 0 or current_price <= 0:
        return -1.0
    return round(abs(current_price - liq_price) / current_price * 100.0, 1)


# =============================================================================
# RISK SCORE
# =============================================================================

def compute_risk_score(
    decayed_confidence: float,
    adverse_velocity_pct: float,
    tp_distance_atr: float,
    liq_distance_pct: float,
) -> int:
    """Compile final risk score 0–10 from weighted sub-metrics.

    Higher score = higher risk to the position.

    Weights:
      • Low decayed confidence     → up to 4 pts
      • High adverse velocity      → up to 3 pts
      • Large TP distance (no cushion) → up to 2 pts
      • Close to liquidation       → up to 1 pt
    """
    score = 0.0

    # ── confidence decay risk (0-4) ──
    if decayed_confidence < 0.20:
        score += 4
    elif decayed_confidence < 0.40:
        score += 3
    elif decayed_confidence < 0.60:
        score += 2
    elif decayed_confidence < 0.80:
        score += 1

    # ── adverse velocity risk (0-3) ──
    if adverse_velocity_pct > 1.0:
        score += 3
    elif adverse_velocity_pct > 0.5:
        score += 2
    elif adverse_velocity_pct > 0.2:
        score += 1

    # ── TP distance risk (0-2): far from TP = no profit cushion ──
    if tp_distance_atr > 3.0:
        score += 2
    elif tp_distance_atr > 1.5:
        score += 1

    # ── liquidation proximity risk (0-1) ──
    if liq_distance_pct < 3.0:
        score += 1

    return max(0, min(10, int(round(score))))


# =============================================================================
# PUBLIC -- FORMATTED BLOCK BUILDER
# =============================================================================

def format_risk_metrics_block(
    positions: list,
    signal_state: dict,
    signal_age_seconds: float = None,
) -> str:
    """Build the ``[ACTIVE POSITION RISK METRICS]`` block for LLM prompt injection.

    Args:
        positions: List of position dicts from HL API.
                   Each must have ``coin``, ``side``, ``entry_price``,
                   ``liquidation_price``.
        signal_state: The ``chat_signal_state`` dict keyed by coin with
                      ``mid_price``, ``confidence``, etc.
        signal_age_seconds: Age of the signal snapshot in seconds.

    Returns:
        Multi-paragraph string (empty string when there are no positions).
    """
    if not positions:
        return ""

    blocks = []
    for pos in positions:
        coin = pos.get('coin', '?')
        side = pos.get('side', '?').upper()
        entry_price = float(pos.get('entry_price', 0) or 0)
        liq_price = float(pos.get('liquidation_price', 0) or 0)

        ss = signal_state.get(coin, {})
        if not isinstance(ss, dict):
            continue

        current_price = ss.get('mid_price') or ss.get('price', 0.0)
        if not current_price or current_price <= 0 or not isinstance(current_price, (int, float)):
            continue
        current_price = float(current_price)

        # ── PnL % ──
        if entry_price > 0:
            if side == 'LONG':
                pnl_pct = (current_price - entry_price) / entry_price * 100.0
            else:
                pnl_pct = (entry_price - current_price) / entry_price * 100.0
        else:
            pnl_pct = 0.0

        # ── signal confidence (0-1) ──
        signal_conf = float(ss.get('confidence', 0) or 0)

        # ── time-decayed confidence ──
        signal_age_min = (signal_age_seconds / 60.0) if signal_age_seconds else 0.0
        decayed_conf = compute_decayed_confidence(signal_conf, signal_age_seconds)
        decayed_conf_pct = round(decayed_conf * 100.0, 1)

        # ── ATR ──
        atr = compute_atr(coin)

        # ── adverse velocity ──
        adverse_vel = compute_adverse_velocity(coin, side, entry_price, current_price)

        # ── TP distance (ATR-normalised) ──
        tp_dist_atr = compute_tp_distance_atr(entry_price, current_price, side, atr)

        # ── liquidation distance ──
        liq_dist_pct = compute_liq_distance_pct(current_price, liq_price)

        # ── risk score ──
        risk = compute_risk_score(decayed_conf, adverse_vel, tp_dist_atr, liq_dist_pct)

        # ── format strings with sensible fallbacks ──
        entry_str = f"${entry_price:,.2f}" if entry_price > 0 else "unknown"
        liq_str = (
            f"${liq_price:,.2f} ({liq_dist_pct:.1f}% away)"
            if liq_price > 0 and liq_dist_pct >= 0
            else "N/A"
        )

        block = (
            f"[ACTIVE POSITION RISK METRICS]\n"
            f"Asset: {coin}\n"
            f"Side: {side}\n"
            f"Entry Price: {entry_str}\n"
            f"Current Price: ${current_price:,.2f} ({pnl_pct:+.2f}% against position)\n"
            f"Adverse Velocity: {adverse_vel:.2f}% per candle\n"
            f"Decayed Confidence: {decayed_conf_pct}% (Signal Age: {signal_age_min:.1f}m)\n"
            f"TP Distance: {tp_dist_atr}x ATR\n"
            f"Liquidation Price: {liq_str}\n"
            f"Risk Score: {risk}/10"
        )
        blocks.append(block)

    return "\n\n".join(blocks)
