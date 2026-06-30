"""
Background AI Overseer — reads system state and writes health reports.

Daemon thread, runs every 600s (10 min). Hybrid model setup (streamlined):
- mistral:latest — fast health digest every cycle
- deepseek-r1:7b (DeepSeek-R1-Distill-Qwen-7B) — analytical thinking / param proposals
  (smart + efficient + quick + focused analytical; replaces heavy 14b to cut timeouts/resource)
Writes to overseer_state.json and logs/overseer.log.

Hermes memory integration:
- Dynamic loader from ~/.hermes/memory/overseer/ (health_monitor.md, tuning_rules.md, decision_logic.md, README.md)
- [HERMES OVERSEER RULES] + MD content prepended to all LLM prompts (_call_llm, _propose_param_changes)
- Prompts now = loaded rules + current system state (no more fully hardcoded)
- Keeps all Hermes RL calls (via /rl/read) and retrain logic, but augments with per-MD rules
- Decisions (every cycle) saved to ~/.hermes/memory/episodes/*_overseer.md with #overseer #decision tags
- Own category (overseer/) separate from Samwise (samwise/) in unified Hermes memory tree.

Phase 1 — read-only observer. Phase2+ tuning authority + alerts.

Now managing TWO separate automated trading processes (good practice escalation):
- Main Orc shadow (Samwise signal driven)
- RL Shadow (policy on live 1h candles, independent book + ledger)

Overseer has:
- Visibility into both (equity, trades, perf, cb state)
- Param tuning authority (including rl_go_conf)
- Pause/resume control over processes (gated by authority_level >=2, perf-based, fully logged + Hermes episodes)
- RL retrain triggers

Everything remains paper-only. Actions are auditable/reversible.
"""

import os
import json
import time
import logging
import threading
import traceback
from datetime import datetime, timezone

import re
import subprocess
import sys
import requests
import tunables
import pathlib

# ── Paths ────────────────────────────────────────────────────────────────
_OVERSEER_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.normpath(os.path.join(_OVERSEER_DIR, ".."))
_STATE_PATH = os.path.join(_PROJECT_ROOT, "overseer_state.json")
_LOG_DIR = os.path.join(_PROJECT_ROOT, "logs")
_LOG_PATH = os.path.join(_LOG_DIR, "overseer.log")
_OPTIMIZER_STATE_PATH = os.path.join(_PROJECT_ROOT, "orc", "optimizer_state.json")
_OPTIMIZER_CONFIG_PATH = os.path.join(_PROJECT_ROOT, "orc", "optimizer_config.json")
_TRADES_PATH = os.path.join(_PROJECT_ROOT, "orc", "shadow_trades.jsonl")
_RL_TRADES_PATH = os.path.join(_PROJECT_ROOT, "orc", "rl_shadow_trades.jsonl")
_DQ_TRADES_PATH = os.path.join(_PROJECT_ROOT, "orc", "dq_shadow_trades.jsonl")
_PARAMS_PATH = os.path.join(_PROJECT_ROOT, "params.json")
_DECISION_LOG_PATH = os.path.join(_LOG_DIR, "overseer_decisions.jsonl")
_RETRAIN_TRIGGER_PATH = os.path.join(_PROJECT_ROOT, "orc", "rl_retrain_needed.json")
_RETRAIN_COMPLETE_PATH = os.path.join(_PROJECT_ROOT, "orc", "rl_retrain_complete.json")
_RETRAIN_ACTIVE_PATH = os.path.join(_PROJECT_ROOT, "orc", "rl_retrain_active.json")
_LAST_FETCH_PATH     = os.path.join(_PROJECT_ROOT, "orc", "rl_last_data_fetch.json")
_NEWS_FEED_PATH      = os.path.join(_PROJECT_ROOT, "orc", "news_feed.json")
_FETCH_INTERVAL      = 23 * 3600  # refresh training data every ~23h
_SHARED_DIR          = os.path.join(_PROJECT_ROOT, "_shared")
_STRATEGY_BENCH_PATH = os.path.join(_SHARED_DIR, "strategy_bench.py")
_AI_REPORTS_PATH     = os.path.join(_SHARED_DIR, "crypto_reports.py")

# ── Hermes memory loader for Overseer (unified system, component-specific rules) ─
# Loads from project hermes/memory/overseer/ first (inside SAMWISE for tidy pipeline)
# or falls back to ~/.hermes. Strict role-only files.
# Content is prepended to LLM prompts as [HERMES OVERSEER RULES] + MD sections.
# This replaces/augments the previous hardcoded prompt strings in _call_llm & _propose...
_HERMES_HOME = pathlib.Path.home() / ".hermes"
_PROJECT_HERMES = pathlib.Path(r"C:\Users\thugz\Desktop\SAMWISE_MONITOR\hermes\memory")
_OVERSEER_MEM_DIR = _PROJECT_HERMES / "overseer" if (_PROJECT_HERMES / "overseer").exists() and any((_PROJECT_HERMES / "overseer").iterdir()) else _HERMES_HOME / "memory" / "overseer"
_EPISODES_DIR = _HERMES_HOME / "memory" / "episodes"   # episodes remain shared/global for cross-process learning

def _load_overseer_hermes_rules() -> str:
    """Dynamically load context from project or ~/.hermes/memory/overseer/.
    STRICT explicit list only (each process gets only what it needs).
    Returns block starting with [HERMES OVERSEER RULES] containing all loaded MDs under per-file headers.
    Keeps Overseer rules isolated from Samwise while using the single Hermes memory tree.
    """
    parts = []
    if _OVERSEER_MEM_DIR.exists():
        for name in ("README.md", "health_monitor.md", "tuning_rules.md", "decision_logic.md"):
            p = _OVERSEER_MEM_DIR / name
            if p.exists():
                try:
                    content = p.read_text(encoding="utf-8").strip()
                    if content:
                        key = name.replace(".md", "").upper()
                        parts.append(f"[{key}]\n{content}\n")
                except Exception:
                    pass
    if parts:
        return "[HERMES OVERSEER RULES]\n" + "\n".join(parts) + "\n"
    return ""

# No static global: _load_... called fresh inside LLM funcs for dynamic MD updates without restart.

OLLAMA_BASE = "http://127.0.0.1:11434"

# ── Intended local Ollama model set (minimal, focused) ─────────────────────
# llama3.2:1b — lightweight all-purpose. Does health digest, reasoning, chat.
# Single model for everything to minimize system load on 16GB RAM.
# No deepseek-r1:7b, mistral, or qwen — they were too heavy for this system.
INTENDED_MODELS = {"llama3.2:1b"}

LLM_MODEL = "llama3.2:1b"   # lightweight all-purpose — analytical, tuning, health, everything
HEALTH_MODEL = "llama3.2:1b"  # single model for all overseer tasks

_LEVEL1_PARAMS = frozenset({
    "cooldown_min", "vol_threshold", "funding_threshold",
    "go_conf", "oppose_min_conf", "RL_ABSOLUTE_MIN_PROBABILITY",
    "RL_LONG_BIAS", "RL_SHORT_BIAS",
    "htf_tailwind", "htf_headwind",
    "profit_guard_pct",
    # Money-greedy trail / scale / deep_full knobs (Directive 2: gated by verify)
    "deep_profit_trail_pct",
    "scale_out_level_pct",
    "scale_out_fraction",
    "deep_full_close_pct",
    # RL shadow trading specific (now that RL has its own live shadow book)
    "rl_go_conf",
    # minimal high impact additions
    "target_win_rate", "overseer_tuning_cooldown_min", "overseer_min_evidence",
})

# ── Param → verification rule mapping (Directive 2) ─────────────────────
# Each param that's covered by a math-olympiad-verified rule must be in
# this map. _apply_param_changes consults verify.store.rule_status(...) and
# refuses to apply the param unless verdict in {HOLDS, EXPERIMENTAL}.
# {HOLES, UNVERIFIED, NO_CONFIDENT} => skip + log + episode.
# Parameters NOT in this map are not gated (legacy params the verifier
# doesn't yet cover).
_VERIFIED_PARAM_RULES = {
    "deep_profit_trail_pct": "deep_profit_trail_formula",
    "scale_out_level_pct": "scale_out_partial_close",
    "scale_out_fraction": "scale_out_partial_close",
    "deep_full_close_pct": "deep_full_close",
    "rl_go_conf": "rl_always_for_deep_exits",
    # R-multiple is a derived metric, not a tunable. Listed here only so
    # the verifier status surfaces alongside any related param changes.
    "profit_guard_pct": "deep_profit_trail_formula",  # co-changes with trail
}

# Verdicts that allow auto-apply (HOLDS) or warn+apply (EXPERIMENTAL).
# Everything else is a hard skip.
_VERIFIED_GATE_ALLOW = frozenset({"HOLDS"})
_VERIFIED_GATE_WARN = frozenset({"EXPERIMENTAL"})
# Verdicts that block the apply. NO_CONFIDENT is included so "no confident"
# output is respected (Directive 2: "no confident" respected for unverified
# aggression).
_VERIFIED_GATE_BLOCK = frozenset({"HOLES", "UNVERIFIED", "NO_CONFIDENT"})
try:
    COLLAPSE_RETRAIN_THRESHOLD = int(tunables.get("COLLAPSE_RETRAIN_THRESHOLD", 3))
except Exception:
    COLLAPSE_RETRAIN_THRESHOLD = 3
_collapse_counts: dict = {}
_retrain_active: set = set()
# cache_ratio streak gate (kills noise: only WARN after 3 consecutive cycles below 0.5)
_cache_ratio_streak: int = 0
_CACHE_RATIO_WARN_STREAK = 3
_CACHE_RATIO_FLOOR = 0.5

INTERVAL_SECONDS = 600
STARTUP_DELAY_SECONDS = 30
_daemon_start_time: float = 0.0  # set when loop begins, used for boot grace period

# ── Logger ───────────────────────────────────────────────────────────────
os.makedirs(_LOG_DIR, exist_ok=True)
_log = logging.getLogger("overseer")
_log.setLevel(logging.INFO)
if not _log.handlers:
    _fh = logging.FileHandler(_LOG_PATH, encoding="utf-8")
    _fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    _log.addHandler(_fh)
    _sh = logging.StreamHandler()
    _sh.setFormatter(logging.Formatter("[overseer] %(message)s"))
    _log.addHandler(_sh)


def _warn_non_intended_models() -> None:
    """Lightweight startup/runtime guard. Warns (does not block) if configured models are outside the minimal intended set."""
    for role, m in (("analytical/tuning", LLM_MODEL), ("health/digest", HEALTH_MODEL)):
        if m not in INTENDED_MODELS:
            _log.warning("Non-intended %s model configured: %s (intended: %s). Run `ollama pull` for intended set if needed.", role, m, sorted(INTENDED_MODELS))
        else:
            _log.info("Model OK (intended): %s=%s", role, m)


# =========================================================================
# HTTP helpers
# =========================================================================

def _http_get(path: str, timeout: float = 10.0) -> dict:
    """GET from localhost:5000 and return parsed JSON, or empty dict on error."""
    try:
        r = requests.get(f"http://127.0.0.1:5000{path}", timeout=timeout)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return {}


def _read_json(path: str) -> dict:
    """Read and parse a JSON file, or return empty dict."""
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _disable_optimizer() -> None:
    """Write enabled=False to optimizer_config.json (Phase 2 - silent disable)."""
    try:
        cfg = _read_json(_OPTIMIZER_CONFIG_PATH)
        if cfg.get("enabled") is False:
            return  # already disabled, no-op
        cfg["enabled"] = False
        tmp = _OPTIMIZER_CONFIG_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
        os.replace(tmp, _OPTIMIZER_CONFIG_PATH)
        _log.warning("Optimizer disabled -- FSM in ERROR/STUCK state")
    except Exception:
        _log.error("_disable_optimizer failed: %s", traceback.format_exc())


def _count_closed_trades(path: str) -> int:
    """Count closed trades (is_close=True) in a JSONL file."""
    count = 0
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        entry = json.loads(line)
                        if entry.get("is_close"):
                            count += 1
                    except json.JSONDecodeError:
                        pass
    except Exception:
        pass
    return count


# =========================================================================
# Checks
# =========================================================================

def _run_checks() -> dict:
    """Run all checks and return a dict matching the overseer_state.json schema."""
    checks = {}
    statuses = []

    # ── ORC equity ──────────────────────────────────────────────────────
    shadow_state = _http_get("/shadow/state")
    equity = shadow_state.get("equity", 0)
    checks["orc_equity"] = {
        "value": equity,
        "status": "OK" if equity > 0 else "WARN",
    }
    statuses.append(checks["orc_equity"]["status"])

    # ── ORC closed trades ───────────────────────────────────────────────
    closed = _count_closed_trades(_TRADES_PATH)
    note = f"need 50 for optimizer" if closed < 50 else None
    checks["orc_closed_trades"] = {
        "value": closed,
        "status": "WARN" if closed < 50 else "OK",
        "note": note,
    }
    statuses.append(checks["orc_closed_trades"]["status"])

    # ── RL SHADOW (policy-driven shadow trading on live candles) ─────────
    # Now that RL is actively shadow trading via its own book, overseer can see
    # its live performance for tuning (rl_go_conf, RL_* biases, etc.)
    rl_shadow_state = shadow_state.get("rl_shadow", {}) or {}
    rl_equity = rl_shadow_state.get("equity", 0)
    checks["rl_shadow_equity"] = {
        "value": rl_equity,
        "status": "OK" if rl_equity > 8000 else ("WARN" if rl_equity > 0 else "ALERT"),
    }
    statuses.append(checks["rl_shadow_equity"]["status"])

    rl_closed = _count_closed_trades(_RL_TRADES_PATH)
    rl_note = "RL policy trading live (shadow)" if rl_closed > 0 else "no RL shadow trades yet"
    checks["rl_shadow_closed_trades"] = {
        "value": rl_closed,
        "status": "OK" if rl_closed >= 10 else "WARN",
        "note": rl_note,
    }
    statuses.append(checks["rl_shadow_closed_trades"]["status"])

    # extra RL shadow trading details for tuning (win_rate etc from its book)
    rl_wr = rl_shadow_state.get("win_rate") or rl_shadow_state.get("session_wins")
    if rl_wr is not None or rl_closed > 0:
        checks["rl_shadow_trading"] = {
            "equity": rl_equity,
            "closed": rl_closed,
            "win_rate": rl_shadow_state.get("win_rate"),
            "consec_losses": rl_shadow_state.get("consec_losses", 0),
            "status": "OK" if (rl_closed == 0 or (rl_shadow_state.get("win_rate") or 0) > 0.4) else "WARN",
        }

    # ── DQ SHADOW (DiffQuant policy on 15-min candles, BTC-only) ──────
    dq_shadow_state = shadow_state.get("dq_shadow", {}) or {}
    dq_equity = dq_shadow_state.get("equity", 0)
    checks["dq_shadow_equity"] = {
        "value": dq_equity,
        "status": "OK" if dq_equity > 8000 else ("WARN" if dq_equity > 0 else "ALERT"),
    }
    statuses.append(checks["dq_shadow_equity"]["status"])

    dq_closed = _count_closed_trades(_DQ_TRADES_PATH)
    dq_note = "DQ policy trading live (shadow)" if dq_closed > 0 else "no DQ shadow trades yet"
    checks["dq_shadow_closed_trades"] = {
        "value": dq_closed,
        "status": "OK" if dq_closed >= 10 else "WARN",
        "note": dq_note,
    }
    statuses.append(checks["dq_shadow_closed_trades"]["status"])

    dq_wr = dq_shadow_state.get("win_rate") or dq_shadow_state.get("session_wins")
    if dq_wr is not None or dq_closed > 0:
        checks["dq_shadow_trading"] = {
            "equity": dq_equity,
            "closed": dq_closed,
            "win_rate": dq_shadow_state.get("win_rate"),
            "consec_losses": dq_shadow_state.get("consec_losses", 0),
            "status": "OK" if (dq_closed == 0 or (dq_shadow_state.get("win_rate") or 0) > 0.4) else "WARN",
        }

    # ── All three trading processes CB status ──────────────────────────
    try:
        orc_cb = shadow_state.get("circuit_breaker", {})
        checks["orc_cb"] = {"paused": orc_cb.get("paused", False), "reason": orc_cb.get("reason"), "status": "OK"}
        rl_cb = rl_shadow_state.get("circuit_breaker", {})
        checks["rl_cb"] = {"paused": rl_cb.get("paused", False), "reason": rl_cb.get("reason"), "status": "OK"}
        dq_cb = dq_shadow_state.get("circuit_breaker", {})
        checks["dq_cb"] = {"paused": dq_cb.get("paused", False), "reason": dq_cb.get("reason"), "status": "OK"}
        statuses.append("OK")
    except Exception:
        pass

    # ── Optimizer state ─────────────────────────────────────────────────
    opt_state = _read_json(_OPTIMIZER_STATE_PATH)
    fsm_state = opt_state.get("state", "?")
    checks["optimizer_state"] = {
        "value": fsm_state,
        "status": "WARN" if fsm_state in ("ERROR", "STUCK") else "OK",
    }
    statuses.append(checks["optimizer_state"]["status"])

    # ── Hermes reads per coin ───────────────────────────────────────────
    for coin in ("BTC", "ETH", "SOL"):
        hermes = _http_get(f"/rl/read/{coin}")
        direction = hermes.get("read", "?")
        confidence = hermes.get("confidence", 0)
        available = hermes.get("available", True)
        collapsed = hermes.get("collapsed", False)
        entropy = hermes.get("entropy", None)
        note = None
        chk = "OK"
        if not available:
            chk = "WARN"
            note = "model not loaded"
        elif collapsed:
            chk = "WARN"
            note = f"policy collapsed (entropy={entropy})"
        elif confidence > 0.95:
            chk = "WARN"
            note = "confidence suspiciously high"
        elif confidence == 0:
            chk = "WARN"
            note = "no read available"
        checks[f"hermes_{coin.lower()}"] = {
            "direction": direction,
            "confidence": confidence,
            "entropy": entropy,
            "collapsed": collapsed,
            "status": chk,
            "note": note,
        }
        statuses.append(chk)

    # ── Cache ratio (streak-gated: only WARN after 3 consecutive cycles below 0.5) ──
    # Also: if /cache-stats endpoint is unreachable (server down, timeout), do NOT
    # fake a 0.0 WARN. Report OK with note instead — distinguishing "no data" from
    # "real degradation" prevents alert fatigue during server restarts.
    global _cache_ratio_streak
    cache_stats = _http_get("/cache-stats")
    if not cache_stats:
        _cache_ratio_streak = 0
        checks["cache_ratio"] = {
            "value": None,
            "status": "OK",
            "note": "endpoint unreachable (server likely down or restarting)",
            "streak": 0,
        }
    else:
        hit_ratio = cache_stats.get("hit_ratio", 0)
        if hit_ratio >= _CACHE_RATIO_FLOOR:
            _cache_ratio_streak = 0
            chk_status, chk_note = "OK", None
        else:
            _cache_ratio_streak += 1
            chk_note = (f"below {_CACHE_RATIO_FLOOR} threshold "
                       f"(streak={_cache_ratio_streak}/{_CACHE_RATIO_WARN_STREAK})")
            chk_status = "WARN" if _cache_ratio_streak >= _CACHE_RATIO_WARN_STREAK else "OK"
        checks["cache_ratio"] = {
            "value": hit_ratio,
            "status": chk_status,
            "note": chk_note,
            "streak": _cache_ratio_streak,
        }
    statuses.append(checks["cache_ratio"]["status"])

    # ── Overall status ──────────────────────────────────────────────────
    if "ALERT" in statuses:
        overall = "ALERT"
    elif "WARN" in statuses:
        overall = "WARN"
    else:
        overall = "OK"

    return {"status": overall, "checks": checks}


# =========================================================================
# LLM call
# =========================================================================

def _read_news_headlines(n: int = 8) -> str:
    """Return last n headlines from news_pipeline output as a formatted string.
    Empty string if file absent, unreadable, or pipeline not yet run."""
    try:
        if not os.path.exists(_NEWS_FEED_PATH):
            return ""
        with open(_NEWS_FEED_PATH, encoding="utf-8") as f:
            items = json.load(f)
        if not isinstance(items, list) or not items:
            return ""
        recent = items[-n:]
        lines = [f"- [{i['source']}] {i['title']}" for i in recent if i.get("title")]
        return "\n".join(lines)
    except Exception:
        return ""


def _call_llm(checks: dict, news: str = "") -> str:
    """Call Ollama for a health digest. Returns digest string or 'unavailable'."""
    try:
        context_lines = ["Current Samwise Monitor system state:"]
        for name, chk in checks.items():
            val = chk.get("value", chk.get("direction", "?"))
            line = f"- {name}: {val} ({chk.get('status', '?')})"
            if chk.get("note"):
                line += f" — {chk.get('note')}"
            context_lines.append(line)
        context = "\n".join(context_lines)

        news_section = (
            f"\n\nRecent crypto news (context only — do not trade on these):\n{news}\n"
        ) if news else ""
        # Refactored: load fresh from Hermes MDs each call (dynamic context)
        rules_block = _load_overseer_hermes_rules() or "[HERMES OVERSEER RULES]\n[HEALTH_MONITOR]\nYou are a system health monitor for a crypto trading bot called Samwise.\nSTAKES: Alex trades a $58 account. ...\n"
        prompt = (
            rules_block +
            "\n\n--- RUNTIME STATE (augment the rules above) ---\n" +
            f"{context}{news_section}\n"
            "Using the loaded health_monitor / decision_logic rules + state above, write a 3-5 sentence health digest. Evidence based only. Digest:"
        )

        r = requests.post(
            f"{OLLAMA_BASE}/api/chat",
            json={
                "model": HEALTH_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "options": {"temperature": 0.2, "num_predict": 800, "num_ctx": 4096, "num_gpu": 999},
                "stream": False,
                "keep_alive": "2h",
            },
            timeout=60,
        )
        if r.status_code == 200:
            data = r.json()
            content = data.get("message", {}).get("content", "").strip()
            return content or "unavailable"
        return "unavailable"
    except Exception:
        return "unavailable"


# =========================================================================
# Main cycle
# =========================================================================



def _get_authority_level() -> int:
    cfg = _read_json(_OPTIMIZER_CONFIG_PATH)
    return int(cfg.get("authority_level", 0))

def _get_param_bounds() -> dict:
    return _read_json(_OPTIMIZER_CONFIG_PATH).get("param_bounds", {})

def _get_current_params() -> dict:
    try:
        with open(_PARAMS_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}

def _read_decision_log_tail(n: int = 5) -> str:
    try:
        with open(_DECISION_LOG_PATH, encoding="utf-8") as f:
            lines = f.readlines()
        return "\n".join(l.strip() for l in (lines[-n:] if len(lines) >= n else lines) if l.strip())
    except Exception:
        return "(no prior decisions)"

def _propose_param_changes(checks: dict, current_params: dict, bounds: dict) -> dict:
    s = ["\n".join(f"- {n}: {c.get('value',c.get('direction','?'))} ({c.get('status','?')})" + (f" -- {c.get('note')}" if c.get("note") else "") for n, c in checks.items())]
    p = ["\n".join(f"- {k}: current={v}, bounds=[{bounds[k][0]}, {bounds[k][1]}]" for k, v in current_params.items() if k in _LEVEL1_PARAMS and k in bounds)]

    # minimal high-impact: include recent shadow performance for all THREE books
    # Main orc + RL shadow + DQ shadow (DiffQuant)
    perf = {}
    rl_perf = {}
    dq_perf = {}
    try:
        sys.path.insert(0, _PROJECT_ROOT)
        from orc.performance_metrics import recent_performance, recent_rl_shadow_performance
        perf = recent_performance(50)
        rl_perf = recent_rl_shadow_performance(30)
        dq_perf = recent_performance(20, log_path=_DQ_TRADES_PATH, use_csv=True)
    except Exception:
        pass

    perf_line = ""
    if perf.get("trades_analyzed", 0) > 0:
        perf_line = (f"Recent MAIN (orc) performance ({perf.get('trades_analyzed')} trades): "
                     f"win_rate={perf.get('win_rate')}, expectancy_bps={perf.get('expectancy_bps')}, "
                     f"expectancy_usd={perf.get('expectancy_usd')}, TOTAL_REALIZED_PNL=${perf.get('total_realized_pnl')}, "
                     f"profit_factor={perf.get('profit_factor')}, avg_r={perf.get('avg_r_multiple')}, "
                     f"trail_capture_winners%={perf.get('pct_winners_trail_captured')}, losing_streak={perf.get('current_losing_streak')}\n")
    if rl_perf.get("trades_analyzed", 0) > 0:
        perf_line += (f"Recent RL SHADOW performance ({rl_perf.get('trades_analyzed')} trades): "
                      f"win_rate={rl_perf.get('win_rate')}, expectancy_bps={rl_perf.get('expectancy_bps')}, "
                      f"TOTAL_REALIZED_PNL=${rl_perf.get('total_realized_pnl')}, pf={rl_perf.get('profit_factor')} (source=rl)\n")
    elif rl_perf.get("note"):
        perf_line += f"RL shadow: {rl_perf.get('note')}\n"
    if dq_perf.get("trades_analyzed", 0) > 0:
        perf_line += (f"Recent DQ SHADOW performance ({dq_perf.get('trades_analyzed')} trades): "
                      f"win_rate={dq_perf.get('win_rate')}, expectancy_bps={dq_perf.get('expectancy_bps')}, "
                      f"TOTAL_REALIZED_PNL=${dq_perf.get('total_realized_pnl')}, pf={dq_perf.get('profit_factor')} (source=dq)\n")
    elif dq_perf.get("note"):
        perf_line += f"DQ shadow: {dq_perf.get('note')}\n"

    # Refactored: load fresh [HERMES OVERSEER RULES] each time (tuning_rules + ...) + runtime state.
    # Keeps calling Hermes RL (in _run_checks) but augments with MD rules.
    rules_block = _load_overseer_hermes_rules() or "[HERMES OVERSEER RULES]\n[TUNING_RULES]\nOverseer AI for Samwise. Propose conservative param adjustments...\n"
    prompt = (
        rules_block +
        "\n\n--- RUNTIME EVIDENCE FOR TUNING (current state + params + perf) ---\n"
        f"State:\n{s[0]}\n\nParams:\n{p[0]}\n\n{perf_line}Recent decisions:\n{_read_decision_log_tail(5)}\n\n"
        "RL is now running its own independent shadow book on live candles (rl_step / rl_shadow_trades). "
        "DQ (DiffQuant) is a third shadow process on 15-min BTC data (dq_step / dq_shadow_trades). "
        "When suggesting changes, consider RL and DQ shadow perf separately from main orc shadow. "
        "Overseer has direct control over ALL THREE trading processes (main_orc + rl_shadow + dq_shadow): it can pause/resume them when performance is poor. "
        "You can influence this by recommending conservative param changes (rl_go_conf, dq_go_conf etc) or letting auto-process-management handle pauses. "
        "Follow TUNING_RULES and DECISION_LOGIC strictly. Evidence-based only. Stay in bounds. Return JSON only (or {} if healthy):"
    )
    try:
        r = requests.post(f"{OLLAMA_BASE}/api/chat",
            json={"model": LLM_MODEL, "messages": [{"role": "user", "content": prompt}],
                  "options": {"temperature": 0.1, "num_predict": 200, "num_ctx": 4096, "num_gpu": 999},
                  "stream": False, "keep_alive": "2h"}, timeout=300)
        if r.status_code == 200:
            content = r.json().get("message", {}).get("content", "").strip()
            # R1 emits <think>...</think> before answer — take LAST JSON object
            matches = re.findall(r'\{[^{}]*\}', content, re.DOTALL)
            if matches:
                return json.loads(matches[-1])
    except Exception:
        _log.error("_propose_param_changes: %s", traceback.format_exc())
    return {}

def _apply_param_changes(proposals: dict, current_params: dict, bounds: dict) -> list:
    """Apply Overseer param proposals, gated by the math-olympiad verifier.

    Each proposal whose param has an entry in _VERIFIED_PARAM_RULES is checked
    against verify.store.rule_status(rule_id).verdict:
        HOLDS         -> auto-apply (trust)
        EXPERIMENTAL  -> warn + apply (still trusted but flagged)
        HOLES         -> block (requires human override / rule revision)
        UNVERIFIED    -> skip (no verifier run yet; "no confident" respected)
        NO_CONFIDENT  -> skip (insufficient evidence; "no confident" respected)
    """
    applied, batch = [], {}
    skipped_verification, skipped_unknown = [], []
    try:
        from verify import store as _vstore
        _verifier_available = True
    except Exception:
        _verifier_available = False

    for param, new_val in proposals.items():
        if param not in _LEVEL1_PARAMS or param not in bounds:
            _log.warning("Skipped: %s", param)
            continue
        try:
            new_val = float(new_val)
        except (TypeError, ValueError):
            continue
        lo, hi = bounds[param]
        new_val = max(lo, min(hi, new_val))

        # ── Directive 2 verification gate ────────────────────────────────
        rule_id = _VERIFIED_PARAM_RULES.get(param)
        verdict = None
        if rule_id:
            if not _verifier_available:
                # Verifier module missing — treat as unverified, skip safely.
                skipped_verification.append({"param": param, "rule": rule_id,
                                             "reason": "verify_unavailable"})
                _log.warning("Verification gate unavailable for %s (rule=%s). "
                             "Skipping until verify/ is restored.", param, rule_id)
                continue
            try:
                verdict = _vstore.rule_status(rule_id).get("verdict", "UNVERIFIED")
            except Exception:
                verdict = "UNVERIFIED"
            if verdict in _VERIFIED_GATE_BLOCK:
                skipped_verification.append({"param": param, "rule": rule_id,
                                             "verdict": verdict})
                _log.warning("Verification gate BLOCK %s (rule=%s, verdict=%s). "
                             "Skipping param change.", param, rule_id, verdict)
                continue
            if verdict in _VERIFIED_GATE_WARN:
                _log.warning("Verification gate WARN %s (rule=%s, verdict=%s). "
                             "Applying with caution.", param, rule_id, verdict)
                # fall through to apply, but mark in the applied record.

        batch[param] = new_val
        applied.append({"param": param, "old": current_params.get(param, "?"),
                        "new": new_val, "verdict": verdict,
                        "verified_rule": rule_id})
        _log.info("Param: %s -> %s (rule=%s verdict=%s)",
                  param, new_val, rule_id, verdict)

    if batch:
        tunables.update(batch)
    if skipped_verification:
        applied.append({"_skipped_verification": skipped_verification})
    return applied

def _log_decisions(applied: list, human_ts: str, context: str) -> None:
    if not applied:
        return
    try:
        with open(_DECISION_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": human_ts, "changes": applied, "context": context}) + "\n")
    except Exception:
        _log.error("Decision log failed: %s", traceback.format_exc())

def _write_overseer_episode(report: dict) -> None:
    """Save Overseer cycle (health + any decisions) as Hermes episode in ~/.hermes/memory/episodes/.
    Uses tags #overseer #decision so it is separable from #shadow_trade / RL episodes.
    Called every cycle (health decision) + reinforces tuning decisions.
    Optional per task but implemented for unified memory loop.
    """
    try:
        _EPISODES_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc)
        fname = ts.strftime("%Y%m%d_%H%M%S_") + f"{ts.microsecond:06d}_overseer.md"
        fpath = _EPISODES_DIR / fname
        applied = report.get("applied_changes", []) or []
        chg_lines = "\n".join([f"- {c['param']}: {c['old']} → {c['new']}" for c in applied]) if applied else "(no param changes this cycle)"
        digest_snip = (report.get("llm_digest") or "")[:280].replace("\n", " ")
        content = (
            f"# Overseer Decision {report.get('human_ts', ts.isoformat())}\n\n"
            f"Overall status: {report.get('status')}\n\n"
            f"Applied param changes:\n{chg_lines}\n\n"
            f"LLM health digest:\n{digest_snip}\n\n"
            f"Tags: #overseer #decision #status:{report.get('status', 'OK')}\n"
        )
        fpath.write_text(content, encoding="utf-8")
    except Exception:
        _log.error("_write_overseer_episode failed: %s", traceback.format_exc())

def _update_collapse_counts(checks: dict) -> list:
    global _collapse_counts
    to_retrain = []
    for coin in ("BTC", "ETH", "SOL"):
        chk = checks.get(f"hermes_{coin.lower()}", {})
        if chk.get("collapsed", False) and coin not in _retrain_active:
            _collapse_counts[coin] = _collapse_counts.get(coin, 0) + 1
            if _collapse_counts[coin] >= COLLAPSE_RETRAIN_THRESHOLD:
                to_retrain.append(coin)
                _collapse_counts[coin] = 0
        else:
            _collapse_counts[coin] = 0
    return to_retrain

def _write_retrain_active_sentinel(coins: set) -> None:
    try:
        if coins:
            tmp = _RETRAIN_ACTIVE_PATH + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"coins": sorted(coins), "ts": time.time()}, f)
            os.replace(tmp, _RETRAIN_ACTIVE_PATH)
        elif os.path.exists(_RETRAIN_ACTIVE_PATH):
            os.remove(_RETRAIN_ACTIVE_PATH)
    except Exception:
        pass

def _trigger_retrain(coins: list, human_ts: str) -> None:
    global _retrain_active
    try:
        trigger = {"ts": time.time(), "human_ts": human_ts, "coins": coins,
                   "reason": "policy collapsed", "triggered_by": "overseer"}
        tmp = _RETRAIN_TRIGGER_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(trigger, f, indent=2)
        os.replace(tmp, _RETRAIN_TRIGGER_PATH)
        launcher = os.path.join(_PROJECT_ROOT, "scripts", "retrain_launcher.py")
        subprocess.Popen([sys.executable, launcher],
            stdout=open(os.path.join(_LOG_DIR, "retrain.log"), "a"),
            stderr=subprocess.STDOUT, start_new_session=True)
        _retrain_active.update(coins)
        _write_retrain_active_sentinel(_retrain_active)
        _log.warning("Retrain triggered for %s", coins)
    except Exception:
        _log.error("_trigger_retrain: %s", traceback.format_exc())

def _check_retrain_complete() -> None:
    global _retrain_active
    if not os.path.exists(_RETRAIN_COMPLETE_PATH):
        return
    try:
        with open(_RETRAIN_COMPLETE_PATH, encoding="utf-8") as f:
            result = json.load(f)
        import rl_reader
        for coin in result.get("coins_succeeded", []):
            rl_reader.reload(coin)
            _retrain_active.discard(coin)
            _log.info("Policy reloaded: %s", coin)
        for coin in result.get("coins_failed", []):
            _retrain_active.discard(coin)
            _log.warning("Retrain FAILED for %s -- check retrain.log", coin)
        os.remove(_RETRAIN_COMPLETE_PATH)
        _write_retrain_active_sentinel(_retrain_active)
    except Exception:
        _log.error("_check_retrain_complete: %s", traceback.format_exc())

def _check_daily_fetch() -> None:
    """Run fetch_data.py --hl-only --coin all if training data is >23h stale."""
    try:
        if os.path.exists(_LAST_FETCH_PATH):
            with open(_LAST_FETCH_PATH, encoding="utf-8") as f:
                last_ts = json.load(f).get("ts", 0)
            if time.time() - last_ts < _FETCH_INTERVAL:
                return
        _log.info("Daily data fetch: starting (>23h since last run)...")
        fetch_script = os.path.join(_PROJECT_ROOT, "training", "fetch_data.py")
        r = subprocess.run(
            [sys.executable, fetch_script, "--coin", "all", "--hl-only"],
            timeout=600, capture_output=True, text=True
        )
        status = "ok" if r.returncode == 0 else f"rc={r.returncode}: {r.stderr[:200]}"
        _log.info("Daily data fetch: %s", status)
        with open(_LAST_FETCH_PATH, "w", encoding="utf-8") as f:
            json.dump({"ts": time.time(), "status": status}, f)
    except Exception:
        _log.error("_check_daily_fetch: %s", traceback.format_exc())


def _manage_trading_processes(checks: dict, authority: int) -> None:
    """
    Overseer takes responsibility for the two separate automated trading processes.
    - Main "Orc" (Samwise signal driven shadow)
    - RL Shadow (policy driven on live candles, independent book)

    Good practice:
    - Only acts at authority >= 2
    - Uses recent RL/main perf from performance_metrics + checks
    - Prefers pausing the weaker process (RL first, as it's the newer experiment)
    - Always logs action + writes Hermes episode
    - Fully reversible via resume functions
    - Never touches real money (all shadow)
    """
    try:
        sys.path.insert(0, _PROJECT_ROOT)
        from trade_watcher import pause_rl_shadow, resume_rl_shadow, pause_dq_shadow, resume_dq_shadow, get_trading_processes_status
        from orc.performance_metrics import recent_performance, recent_rl_shadow_performance

        processes = get_trading_processes_status()
        rl_cb = checks.get("rl_cb", {})
        main_cb = checks.get("orc_cb", {})
        dq_cb = checks.get("dq_cb", {})

        rl_perf = recent_rl_shadow_performance(20)
        main_perf = recent_performance(20)
        dq_perf = recent_performance(20, log_path=_DQ_TRADES_PATH, use_csv=True)

        actions = []

        # RL process management (give overseer more control here as RL now has live shadow data)
        rl_auto_pause = tunables.get("RL_AUTO_PAUSE_ENABLED", True)
        if authority >= 2 and rl_auto_pause:
            rl_bad = (
                (rl_perf.get("win_rate", 1.0) < 0.35 and rl_perf.get("trades_analyzed", 0) >= 8) or
                rl_perf.get("current_losing_streak", 0) >= 4 or
                (rl_perf.get("total_realized_pnl", 0) < -150 and rl_perf.get("trades_analyzed", 0) >= 10) or
                (checks.get("rl_shadow_trading", {}).get("status") == "WARN")
            )
            if rl_bad and not rl_cb.get("paused"):
                res = pause_rl_shadow("overseer: poor rl shadow performance (win_rate/low streak)")
                actions.append({"process": "rl_shadow", "action": "pause", "reason": res})
                _log.warning("Overseer paused RL shadow process")
            elif not rl_bad and rl_cb.get("paused"):
                res = resume_rl_shadow()
                actions.append({"process": "rl_shadow", "action": "resume", "reason": res})
                _log.info("Overseer resumed RL shadow process")

        # DQ process management (DiffQuant shadow)
        dq_auto_pause = tunables.get("DQ_AUTO_PAUSE_ENABLED", True)
        if authority >= 2 and dq_auto_pause:
            dq_bad = (
                (dq_perf.get("win_rate", 1.0) < 0.35 and dq_perf.get("trades_analyzed", 0) >= 8) or
                dq_perf.get("current_losing_streak", 0) >= 4 or
                (dq_perf.get("total_realized_pnl", 0) < -150 and dq_perf.get("trades_analyzed", 0) >= 10) or
                (checks.get("dq_shadow_trading", {}).get("status") == "WARN")
            )
            if dq_bad and not dq_cb.get("paused"):
                res = pause_dq_shadow("overseer: poor dq shadow performance")
                actions.append({"process": "dq_shadow", "action": "pause", "reason": res})
                _log.warning("Overseer paused DQ shadow process")
            elif not dq_bad and dq_cb.get("paused"):
                res = resume_dq_shadow()
                actions.append({"process": "dq_shadow", "action": "resume", "reason": res})
                _log.info("Overseer resumed DQ shadow process")

        if actions:
            _log_decisions([{"param": "trading_process_control", "actions": actions}], 
                           datetime.now(timezone.utc).isoformat(), "process_management")
            try:
                _EPISODES_DIR.mkdir(parents=True, exist_ok=True)
                ts = datetime.now(timezone.utc)
                fname = ts.strftime("%Y%m%d_%H%M%S_") + f"{ts.microsecond:06d}_overseer_process_control.md"
                ( _EPISODES_DIR / fname ).write_text(
                    f"# Overseer Trading Process Control\n\n"
                    f"Processes: main_orc + rl_shadow + dq_shadow\n"
                    f"Actions: {actions}\n"
                    f"RL perf: {rl_perf}\n"
                    f"DQ perf: {dq_perf}\n"
                    f"Main perf: {main_perf}\n"
                    f"Tags: #overseer #trading_process #rl_shadow #dq_shadow #main_orc\n",
                    encoding="utf-8"
                )
            except Exception:
                pass
    except Exception as e:
        _log.error("_manage_trading_processes: %s", traceback.format_exc())


def _run_thinktank():
    """Run think-tank analysis for all tracked coins. Fire-and-forget.

    Session B — all 4 agents per coin:
        1. Regime (deepseek-r1:7b) — reads /signals, produces verdict
        2. Pattern (qwen2.5:7b-q8_0) — scans episodes, pattern synthesis
        3. Sentiment (rule-based) — funding/OI/liq/F&G compute, no LLM
        4. Red-Team (deepseek-r1:7b) — adversarial counter-argument

    All 4 outputs are merged into a single episode by synthesize.
    Failures are logged per-agent, never block the cycle.
    """
    try:
        from thinktank.src.regime import run as regime_run
        from thinktank.src.pattern import run as pattern_run
        from thinktank.src.sentiment import run as sentiment_run
        from thinktank.src.redteam import run as redteam_run
        from thinktank.src.synthesize import synthesize

        for coin in ("btc", "eth", "sol"):
            try:
                # 1. Regime (LLM-heavy, primary directional analysis)
                regime_out = regime_run(coin)
                if not regime_out.get("ok"):
                    _log.debug("think-tank: regime %s skipped — %s", coin, regime_out.get("error"))
                    regime_out = None

                # 2. Sentiment (pure Python, fast, no LLM)
                sentiment_out = sentiment_run(coin)

                # 3. Pattern (episode retrieval + LLM)
                pattern_out = pattern_run(coin)

                # 4. Red-Team (adversarial, takes all prior outputs)
                redteam_out = redteam_run(
                    coin,
                    regime_output=regime_out,
                    pattern_output=pattern_out,
                    sentiment_output=sentiment_out,
                )

                # Check if red-team detected a regime shift → mark episode urgent
                urgent = False
                if redteam_out and redteam_out.get("regime_shift_detected"):
                    urgent = True
                    shift_desc = redteam_out.get("regime_shift_description", "")
                    _log.info(
                        "think-tank: %s — REGIME SHIFT %s — marking urgent",
                        coin, shift_desc,
                    )

                # Collect all valid outputs
                outputs = [o for o in [regime_out, pattern_out, sentiment_out, redteam_out] if o]
                if outputs:
                    synthesize(outputs, urgent=urgent)
                    _log.info("think-tank: %s — %d agents (urgent=%s)", coin, len(outputs), urgent)
                else:
                    _log.warning("think-tank: %s — no agent outputs", coin)

            except Exception as e:
                _log.debug("think-tank: %s cycle failed — %s", coin, e)
    except Exception:
        _log.error("Think-tank cycle failed: %s", traceback.format_exc())


# ── Strategy Benchmark (backtesting) ─────────────────────────────────

def _run_backtests() -> dict:
    """Run strategy benchmarks (BTC/ETH/SOL, 8 strategies each) if cache stale.
    Returns dict with best/worst per coin, or empty dict on failure."""
    try:
        import importlib
        spec = importlib.util.spec_from_file_location("strategy_bench", _STRATEGY_BENCH_PATH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        results = mod.run_bench(force=False)
        summaries = {}
        for coin in ("btc", "eth", "sol"):
            s = mod.best_worst(results, coin)
            if s:
                summaries[coin] = s
        _log.info("Backtests: %s", "; ".join(summaries.values()))
        return summaries
    except Exception as e:
        _log.debug("Backtest bench skipped: %s", e)
        return {}


# ── Crypto Intelligence (AI reports + news) ─────────────────────────

def _run_crypto_reports() -> str:
    """Fetch Binance AI reports + news headlines. Returns formatted text block."""
    try:
        import importlib
        spec = importlib.util.spec_from_file_location("crypto_reports", _AI_REPORTS_PATH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        feeds = mod.fetch_all()
        text = mod.format_summary(feeds)
        _log.info("Crypto reports: %d tokens", len(text))
        return text
    except Exception as e:
        _log.debug("Crypto reports skipped: %s", e)
        return ""


def _run_cycle():
    """Execute one full overseer cycle: gather data, call LLM, write report."""
    try:
        utc_now = datetime.now(timezone.utc)
        ts = utc_now.timestamp()
        human_ts = utc_now.strftime("%Y-%m-%dT%H:%M:%SZ")

        result = _run_checks()
        overall_status = result["status"]
        checks = result["checks"]

        # Phase 2: Job 1 -- Disable optimizer on ERROR/STUCK
        if checks.get("optimizer_state", {}).get("status") == "WARN":
            _disable_optimizer()

        # Phase 2: Job 2 -- Escalate Hermes to ALERT if 2+ coins degenerate
        # Skip during boot grace period (120s) — collapsed policies always look degenerate on startup
        _hermes_keys = ("hermes_btc", "hermes_eth", "hermes_sol")
        degenerate = [k for k in _hermes_keys if checks.get(k, {}).get("status") == "WARN"]
        _uptime = time.time() - _daemon_start_time if _daemon_start_time else 0
        if len(degenerate) >= 2 and _uptime > 120:
            for k in degenerate:
                checks[k]["status"] = "ALERT"
            overall_status = "ALERT"
            _log.warning("ALERT: %d Hermes coins degenerate -- %s", len(degenerate), degenerate)

        _check_daily_fetch()
        _check_retrain_complete()
        coins_to_retrain = _update_collapse_counts(checks)
        if coins_to_retrain:
            _trigger_retrain(coins_to_retrain, human_ts)

        # ── NEW RESPONSIBILITY: Manage the two automated trading processes ─────
        # Main Orc + RL Shadow are now two separate live (paper) trading processes.
        # Overseer gets pause/resume authority (gated) as it proves itself on data.
        # Good practice: auditable, reversible, perf-based, logged to episodes.
        _manage_trading_processes(checks, _get_authority_level())

        news_headlines = _read_news_headlines()
        crypto_intel = _run_crypto_reports()
        combined_context = news_headlines
        if crypto_intel:
            combined_context += "\n\n" + crypto_intel
        llm_digest = _call_llm(checks, news=combined_context)

        # ── Think-Tank (v0) — regime agent on all coins ────────────────
        _run_thinktank()

        # ── Strategy Benchmark — test all strategies on live data ──────
        backtest_summaries = _run_backtests()

        applied_changes = []
        if _get_authority_level() >= 1:
            bounds = _get_param_bounds()
            current_params = _get_current_params()
            proposals = _propose_param_changes(checks, current_params, bounds)
            if proposals:
                applied_changes = _apply_param_changes(proposals, current_params, bounds)
                _log_decisions(applied_changes, human_ts, overall_status)


        report = {
            "ts": ts,
            "human_ts": human_ts,
            "status": overall_status,
            "checks": checks,
            "llm_digest": llm_digest,
            "llm_model": HEALTH_MODEL,
            "applied_changes": applied_changes,
            "backtest_summaries": backtest_summaries,
            "crypto_intel": crypto_intel[:300] if crypto_intel else "",
        }

        tmp_path = _STATE_PATH + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        os.replace(tmp_path, _STATE_PATH)

        # Save to Hermes episodes for unified memory (with #overseer #decision tags).
        # Augments RL logic (kept as-is via _run_checks http calls) with MD rules.
        _write_overseer_episode(report)

        digest_preview = llm_digest[:80] if llm_digest != "unavailable" else "unavailable"
        _log.info(f"Report written — status={overall_status}, digest={digest_preview}...")

    except Exception:
        _log.error(f"Cycle failed: {traceback.format_exc()}")


def _overseer_loop():
    """Background loop: wait on start, then run every INTERVAL_SECONDS."""
    global _daemon_start_time
    time.sleep(STARTUP_DELAY_SECONDS)
    _daemon_start_time = time.time()
    _log.info(f"First cycle starting after {STARTUP_DELAY_SECONDS}s warm-up delay")
    while True:
        _run_cycle()
        time.sleep(INTERVAL_SECONDS)


def start():
    """Start the overseer daemon thread. Safe to call multiple times."""
    try:
        with open(_RETRAIN_ACTIVE_PATH, encoding="utf-8") as f:
            sentinel = json.load(f)
        _retrain_active.update(sentinel.get("coins", []))
        if _retrain_active:
            _log.info("Restored retrain_active from disk: %s", sorted(_retrain_active))
    except Exception:
        pass
    t = threading.Thread(target=_overseer_loop, daemon=True, name="overseer")
    t.start()
    _warn_non_intended_models()
    _log.info(f"Daemon started — interval={INTERVAL_SECONDS}s, health={HEALTH_MODEL}, tuning={LLM_MODEL}")
    return t
