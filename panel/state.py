"""Shared state and signal helpers for Samwise.

Holds all mutable signal state, caches, helper functions, and the
samwise_advisor reference. Both server.py and route modules import
from here instead of crossing the server module boundary.

This decouples the route modules from the Flask app object.
"""

import os
import json
import time
import hashlib
import threading
import requests
from flask_caching import Cache
import importlib.util as _ilu
from collections import deque

import market_data
import state_io
from api import coinglass
from orc import shadow_feeder

# =============================================================================
# SAMWISE ADVISOR (loaded once at import time)
# =============================================================================
_adv_path = os.path.join(os.path.dirname(__file__), '..', 'signals', 'samwise_advisor.py')
_adv_spec = _ilu.spec_from_file_location('samwise_advisor', _adv_path)
_adv_mod = _ilu.module_from_spec(_adv_spec)
_adv_spec.loader.exec_module(_adv_mod)
_advise = _adv_mod.advise

# =============================================================================
# LLAMA HELPERS
# =============================================================================
cache = Cache()  # lazy — initialized by server.py

# Thread-safe fallback cache (used when flask cache fails e.g. in ThreadPoolExecutor workers without app context)
_fallback_cache: dict = {}
_fallback_lock = threading.Lock()

def _fallback_get(key: str):
    now = time.time()
    with _fallback_lock:
        entry = _fallback_cache.get(key)
        if entry and entry[1] > now:
            return entry[0]
        if entry:
            _fallback_cache.pop(key, None)
    return None

def _fallback_set(key: str, value, timeout: int = None):
    ttl = timeout or 60
    with _fallback_lock:
        _fallback_cache[key] = (value, time.time() + ttl)
    return True

# =============================================================================
# CACHE TELEMETRY — per-key hit/miss/set counters (thread-safe)
# =============================================================================
_cache_stats_lock = threading.Lock()
_cache_stats = {"hits": 0, "misses": 0, "sets": 0, "keys": {}}

def _cached_get(key: str):
    """cache.get() wrapper with hit/miss counting. Falls back to plain TTL cache for threads without Flask app context."""
    try:
        result = cache.get(key)
    except Exception:
        result = _fallback_get(key)
    with _cache_stats_lock:
        if result is not None:
            _cache_stats["hits"] += 1
            _cache_stats["keys"].setdefault(key, {"hits": 0, "misses": 0, "sets": 0, "last_ttl": None})
            _cache_stats["keys"][key]["hits"] += 1
        else:
            _cache_stats["misses"] += 1
            _cache_stats["keys"].setdefault(key, {"hits": 0, "misses": 0, "sets": 0, "last_ttl": None})
            _cache_stats["keys"][key]["misses"] += 1
    return result

def _cached_set(key: str, value, timeout: int = None):
    """cache.set() wrapper with write counting. Falls back to plain TTL cache for threads without Flask app context."""
    try:
        res = cache.set(key, value, timeout=timeout)
    except Exception:
        res = _fallback_set(key, value, timeout)
    with _cache_stats_lock:
        _cache_stats["sets"] += 1
        _cache_stats["keys"].setdefault(key, {"hits": 0, "misses": 0, "sets": 0, "last_ttl": None})
        _cache_stats["keys"][key]["sets"] += 1
        if timeout is not None:
            _cache_stats["keys"][key]["last_ttl"] = timeout
    return res

def get_cache_stats() -> dict:
    """Return a snapshot of cache hit/miss/set counters. Thread-safe."""
    with _cache_stats_lock:
        return {
            "hits": _cache_stats["hits"],
            "misses": _cache_stats["misses"],
            "sets": _cache_stats["sets"],
            "hit_ratio": round(_cache_stats["hits"] / max(_cache_stats["hits"] + _cache_stats["misses"], 1), 4),
            "total_gets": _cache_stats["hits"] + _cache_stats["misses"],
            "key_count": len(_cache_stats["keys"]),
        }

OLLAMA_BASE = "http://127.0.0.1:11434"

def _call_llama(prompt: str, model: str = "qwen2.5:7b-q8_0") -> str:
    try:
        r = requests.post(f"{OLLAMA_BASE}/api/generate",
                         json={"model": model, "prompt": prompt, "stream": False},
                         timeout=15)
        if r.status_code == 200:
            return r.json().get("response", "").strip()
        return ""
    except Exception:
        return ""

def get_llama_narrative(coin: str, verdict: str, bias: str, signals_dict: dict, edge_fade: bool) -> str:
    sig = signals_dict
    key_data = f"{coin}|{verdict}|{bias}|{edge_fade}|{sig.get('orderbook',{}).get('raw_value',0)}|{sig.get('funding',{}).get('raw_value',0)}|{sig.get('liquidations',{}).get('dominant_pct',0)}"
    key = hashlib.md5(key_data.encode()).hexdigest()
    cached = _cached_get(key)
    if cached is not None:
        return cached
    ob = sig.get('orderbook', {})
    funding = sig.get('funding', {})
    liq = sig.get('liquidations', {})
    ob_val = ob.get('raw_value', 0)
    funding_val = funding.get('raw_value', 0) * 10000
    liq_val = liq.get('dominant_pct', 0) * 100
    prompt = f"You are Samwise. Coin {coin} Verdict {verdict} ({bias}) OB {ob_val:.3f} Funding {funding_val:.2f}% Liq {liq_val:.1f}% Edge fade {'yes' if edge_fade else 'no'}. One short sentence insight (max 20 words)."
    response = _call_llama(prompt)
    if not response:
        response = f"{verdict} signal. {'Caution: edge fading' if edge_fade else 'Monitor for confirmation.'}"
    _cached_set(key, response, timeout=120)
    return response

# =============================================================================
# SIGNAL STATE
# =============================================================================
signal_state = {
    "BTC": {"ob_imbalance": None, "funding_rate": None, "liq_volume": None},
    "ETH": {"ob_imbalance": None, "funding_rate": None, "liq_volume": None},
    "SOL": {"ob_imbalance": None, "funding_rate": None, "liq_volume": None},
}
session_liq_average = {"BTC": None, "ETH": None, "SOL": None}
price_history = {"BTC": deque(maxlen=60), "ETH": deque(maxlen=60), "SOL": deque(maxlen=60)}


def calculate_momentum(coin: str, current_price: float) -> tuple:
    global price_history
    price_history[coin].append(current_price)
    if len(price_history[coin]) < 3:
        return ("INSUFFICIENT", 0.0)
    prices = list(price_history[coin])
    change = prices[-1] - prices[0]
    magnitude = abs(change / prices[0]) * 100 if prices[0] != 0 else 0.0
    if abs(change) < (prices[0] * 0.001):
        return ("FLAT", magnitude)
    elif change > 0:
        return ("UP", magnitude)
    else:
        return ("DOWN", magnitude)


def get_size_tier(verdict: str) -> tuple:
    if verdict == "GREEN":
        return ("Size: full band", "white")
    elif verdict == "AMBER":
        return ("Size: reduced \u2014 confirm before entry", "orange")
    elif verdict == "RED":
        return ("Size: none \u2014 stand aside", "red")
    else:
        return ("Size: unknown", "grey")


def detect_edge_fade(coin: str, signals_dict: dict) -> bool:
    global signal_state, session_liq_average
    if signal_state[coin]["ob_imbalance"] is None:
        return False
    conditions_flipped = 0
    ob_now = signals_dict.get("orderbook", {}).get("raw_value", 0)
    ob_prev = signal_state[coin]["ob_imbalance"]
    if ob_prev is not None and (ob_now * ob_prev) <= 0 and ob_prev != 0:
        conditions_flipped += 1
    funding_now = signals_dict.get("funding", {}).get("raw_value", 0)
    funding_prev = signal_state[coin]["funding_rate"]
    if funding_prev is not None and (funding_now * funding_prev) <= 0 and funding_prev != 0:
        conditions_flipped += 1
    liq_now = signals_dict.get("liquidations", {}).get("long_liq_count", 0) + signals_dict.get("liquidations", {}).get("short_liq_count", 0)
    if session_liq_average[coin] is None:
        session_liq_average[coin] = liq_now
    elif liq_now < (session_liq_average[coin] * 0.2):
        conditions_flipped += 1
    return conditions_flipped >= 2


def update_signal_state(coin: str, signals_dict: dict):
    global signal_state, session_liq_average
    signal_state[coin]["ob_imbalance"] = signals_dict.get("orderbook", {}).get("raw_value", 0)
    signal_state[coin]["funding_rate"] = signals_dict.get("funding", {}).get("raw_value", 0)
    liq_count = signals_dict.get("liquidations", {}).get("long_liq_count", 0) + signals_dict.get("liquidations", {}).get("short_liq_count", 0)
    signal_state[coin]["liq_volume"] = liq_count
    if session_liq_average[coin] is None:
        session_liq_average[coin] = liq_count
    else:
        session_liq_average[coin] = (session_liq_average[coin] + liq_count) / 2


def calculate_break_even(price: float) -> float:
    if price and price > 0:
        return price * 0.002
    return None


def compute_conviction(verdict, bias_dir, signals_dict, advisor_coin=None):
    ob = signals_dict.get("orderbook", {}) or {}
    funding = signals_dict.get("funding", {}) or {}
    liq = signals_dict.get("liquidations", {}) or {}
    mtf = signals_dict.get("mtf", {}) or {}
    base = {"GREEN": 0.70, "AMBER": 0.40, "RED": 0.15}.get(verdict, 0.0)
    ob_mag = min(abs(float(ob.get("raw_value", 0) or 0)), 1.0)
    # Fix C (2026-06-23): liq_mag only counts when liq verdict is directional (not NEUTRAL noise)
    liq_mag = min(abs(float(liq.get("dominant_pct", 0) or 0)), 1.0) if liq.get("verdict") in ("LONG", "SHORT") else 0.0
    fund_mag = min(abs(float(funding.get("raw_value", 0) or 0)) * 100000.0, 1.0)
    evidence = (ob_mag * 0.50) + (liq_mag * 0.35) + (fund_mag * 0.15)
    conf = base * (0.55 + 0.45 * evidence)
    # Fix D (2026-06-23): MTF multiplier — if MTF agrees boost 20%, if disagrees cut 40%
    mtf_verdict = mtf.get("verdict", "NEUTRAL")
    if mtf_verdict == bias_dir:
        conf = min(1.0, conf * 1.20)
    elif mtf_verdict not in ("NEUTRAL", None) and mtf_verdict != bias_dir:
        conf = conf * 0.60
    if advisor_coin:
        call = str(advisor_coin.get("call", "neutral")).lower()
        a_conf = float(advisor_coin.get("confidence", 0) or 0)
        want = "bullish" if bias_dir == "LONG" else "bearish" if bias_dir == "SHORT" else None
        if want and call == want:
            conf += 0.20 * a_conf
        elif want and call in ("bullish", "bearish") and call != want:
            conf -= 0.25 * a_conf
        elif call == "conflicting":
            conf -= 0.10
    conf = max(0.0, min(1.0, round(conf, 3)))
    if bias_dir not in ("LONG", "SHORT") or conf < 0.12:
        return ("WAIT", conf, 0.0)
    signed = conf if bias_dir == "LONG" else -conf
    return (bias_dir, conf, round(signed, 3))


# =============================================================================

# =============================================================================
# BACKWARD-COMPAT ALIASES — moved to signals/*.py
# =============================================================================
# Keep these so existing callers (tests, routes) still work
from signals.cvd_signal import get_cvd_signal
from signals.mtf_signal import compute_mtf_signal
from signals.timing_signal import generate_timing_verdict
from signals.narrative import generate_narrative

# HTF BIAS
# =============================================================================
def _htf_bias(coin):
    cache_key = f"htf_{coin}"
    cached = _cached_get(cache_key)
    if cached is not None:
        return cached
    bias = 'FLAT'
    try:
        votes = 0
        for tf, cnt in (('1h', 8), ('4h', 7)):
            candles = market_data.get_cached_candles(coin, interval=tf, count=cnt)
            closes = [c['c'] for c in candles if c.get('c')]
            if len(closes) >= 2 and closes[0] > 0:
                pct = (closes[-1] - closes[0]) / closes[0] * 100.0
                votes += 1 if pct > 0.3 else -1 if pct < -0.3 else 0
        bias = 'UP' if votes >= 1 else 'DOWN' if votes <= -1 else 'FLAT'
        _cached_set(cache_key, bias, timeout=180)
    except Exception:
        pass
    return bias


# =============================================================================
# AUDIT LOG
# =============================================================================
_AUDIT_PATH = os.path.join(os.path.dirname(__file__), '..', 'orc', 'signal_audit.jsonl')

def _append_audit(coin, direction, confidence, signals_dict, shadow_result, price):
    try:
        row = {
            'ts': time.time(),
            'coin': coin,
            'direction': direction,
            'confidence': round(confidence, 4),
            'price': price,
            'signals': {
                'ob':      signals_dict.get('orderbook', {}).get('verdict', '?'),
                'funding': signals_dict.get('funding', {}).get('verdict', '?'),
                'liq':     signals_dict.get('liquidations', {}).get('verdict', '?'),
                'cvd':     signals_dict.get('cvd', {}).get('signal', '?'),
                'mtf':     signals_dict.get('mtf', {}).get('signal', '?'),
                'oi':      signals_dict.get('oi', {}).get('verdict', '?'),
            },
            'orc_state': shadow_result.get('state', '?') if isinstance(shadow_result, dict) else '?',
        }
        with open(_AUDIT_PATH, 'a') as f:
            f.write(json.dumps(row) + '\n')
    except Exception as e:
        print(f'[audit] {e}')
