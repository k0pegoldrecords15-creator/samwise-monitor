"""
tunables.py -- live-editable trading parameters shared across Orc, funding, and HTF.

Reads params.json from the project root and hot-reloads on file change, so the dashboard
can change parameters with NO server restart. Every consumer calls tunables.get('key', fallback)
at use-time, so a saved change takes effect on the next signal cycle.
"""
import os
import json
import time
import threading

_ROOT = os.path.dirname(os.path.abspath(__file__))
_PATH = os.path.join(_ROOT, "params.json")
_lock = threading.Lock()
_cache = {}
_mtime = 0.0
_last_check = 0.0

# Defaults = the values hardcoded in the modules. params.json overrides these live.
DEFAULTS = {
    "go_conf": 0.45,            # Orc min confidence to OPEN
    "cooldown_min": 10,         # Orc re-entry cooldown (minutes)
    "vol_threshold": 0.0005,    # Orc volatility gate
    "funding_threshold": 0.00001,  # funding vote only fires when |rate| exceeds this
    "oppose_min_conf": 0.55,        # min confidence for opposing close (flip-flop guard)
    "profit_guard_pct": 0.004,      # move stop to breakeven when profit reaches this (prevents green→red)
    "deep_profit_trail_pct": 0.003,   # once deep profit (>~3-5%), trail stop by this % from current price to lock gains instead of waiting for TP or full reversal to BE SL
    "scale_out_level_pct": 0.02,      # explicit scale-out: at this unrealized profit %, close this fraction of position (money greedy bank)
    "scale_out_fraction": 0.5,        # portion of size to realize at scale_out_level (0.5 = bank 50%)
    "deep_full_close_pct": 0.06,      # full close remainder when this deep (ultra greedy on monster runners; 0 disables)

    # Session 36: Dynamic stop widening + scale-out + RL exit overrides
    "atr_stop_multiple": 2.0,         # stop = max(ATR(14)*mult, STOP_PCT). Widens for volatile coins.
    "max_risk_pct": 0.015,            # absolute cap on stop-loss risk per trade (1.5% of notional)
    "scale_out_rr": 1.5,              # scale-out target as reward:risk ratio (based on widened stop)
    "time_exit_hours": 4,             # max hold before forced time-based exit (replaces rl_wait)
    "time_exit_min_profit": 0.003,    # if pnl < this % after time_exit_hours, close at market (0.3%)
    "eth_short_size_reduction": 0.7,  # reduce ETH short position size by 30%
    "sol_short_size_reduction": 0.7,  # reduce SOL short position size by 30%

    "htf_tailwind": 1.15,       # conviction x this when 15m agrees with 1h/4h arc
    "htf_headwind": 0.55,       # conviction x this when 15m fights the arc
    
    # PROCESS 3: RL TRADER DYNAMIC CONTROLS (LLM TARGETS)
    "RL_LONG_BIAS": 1.00,       # Multiplier for LONG confidence score
    "RL_SHORT_BIAS": 1.00,      # Multiplier for SHORT confidence score
    "RL_DISABLE_CYCLICAL_TIME": False,  # Force strips hour/day sin-cos vectors
    "RL_ABSOLUTE_MIN_PROBABILITY": 0.35,  # Overrides low-probability edge execution

    # MINIMAL HIGH IMPACT FOR HERMES / OVERSEER
    "RL_ENTROPY_COLLAPSE_THRESHOLD": 0.10,   # entropy below this = policy collapsed (from rl_reader)
    "COLLAPSE_RETRAIN_THRESHOLD": 3,         # consecutive collapses before trigger retrain (from overseer)

    # RL on shadow programme (live candles, paper only)
    "rl_shadow_enabled": True,
    "rl_go_conf": 0.40,  # lower bar for RL to take shadow positions (policy decides)

    # RL auto-pause: when false, neither overseer nor RL's own CB will auto-pause RL shadow.
    # Manual pause/resume still works. Use false for data collection runs.
    "RL_AUTO_PAUSE_ENABLED": True,

    # Directive 4: High-Velocity Priority Nudge threshold (% per candle adverse to position)
    # When adverse velocity exceeds this, a URGENT alert is prepended to the chat prompt.
    "adverse_velocity_threshold": 0.5,

    # HIGH IMPACT FOR OVERSEER PHASE 3 - MINIMAL START
    "target_win_rate": 0.65,                 # goal win rate for tuning decisions
    "overseer_tuning_cooldown_min": 45,      # min minutes between param changes
    "overseer_min_evidence": 2,              # min WARNs/ALERTs before proposing changes
}


def _refresh():
    global _cache, _mtime, _last_check
    now = time.time()
    if now - _last_check < 2:    # avoid stat() spam
        return
    _last_check = now
    try:
        m = os.path.getmtime(_PATH)
        if m != _mtime:
            with open(_PATH) as f:
                _cache = json.load(f)
            _mtime = m
    except Exception:
        pass


def get(key, default=None):
    _refresh()
    if key in _cache:
        return _cache[key]
    if default is not None:
        return default
    return DEFAULTS.get(key)


def all_params():
    _refresh()
    out = dict(DEFAULTS)
    out.update(_cache or {})
    return out


def update(d):
    """Merge a dict of changes into params.json. Only known numeric keys are accepted."""
    global _mtime
    cur = all_params()
    for k, v in (d or {}).items():
        if k in DEFAULTS:
            try:
                # Handle boolean flag conversion appropriately
                if isinstance(DEFAULTS[k], bool):
                    if str(v).lower() in ['true', '1', 't', 'y', 'yes']:
                        cur[k] = True
                    elif str(v).lower() in ['false', '0', 'f', 'n', 'no']:
                        cur[k] = False
                else:
                    cur[k] = float(v)
            except Exception:
                pass
    with _lock:
        with open(_PATH, "w") as f:
            json.dump(cur, f, indent=2)
        _mtime = 0.0   # force reload on next get
    return cur