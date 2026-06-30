"""llm_provider.py -- Ollama /api/chat wrapper with deterministic sampling.

Determinism:
    temperature = 0, seed = 42, top_p = 1.0, repeat_penalty = 1.0

Logging:
    Every call (prompt, response, parse errors, http status, latency,
    eval_count) is appended as a JSON line to orc/meta_log.jsonl so a
    human or another script can audit exactly what the model was told
    and what it returned.

Failure modes:
    LLMUnavailableError is raised for connect / http / parse errors so
    the orchestrator can decide to mark the cycle FAILED -- the lock
    will be released and the orchestrator leaves the state machine
    in FAILED so a future run can retry.
"""

from __future__ import annotations

import os
import json
import time
import hashlib
import logging
import requests

LOG = logging.getLogger("llm_optimizer.llm_provider")
APPROX_CHARS_PER_TOKEN = 3.5

DEFAULT_MODEL = os.getenv("ORC_OPT_MODEL", "mistral")
DEFAULT_HOST  = os.getenv("ORC_OPT_HOST",  "http://127.0.0.1:11434")

# Keys the LLM is permitted to touch. Mirrors tunables.DEFAULTS so the
# candidate never proposes values for an unknown key (tunables.update
# would silently drop them anyway).
ALLOWED_KEYS = {
    "go_conf", "cooldown_min", "vol_threshold", "funding_threshold",
    "htf_tailwind", "htf_headwind",
    "RL_LONG_BIAS", "RL_SHORT_BIAS", "RL_DISABLE_CYCLICAL_TIME",
    "RL_ABSOLUTE_MIN_PROBABILITY",
}

# Numeric ranges used for input clamping on the way back in.
# Spec-sourced ranges (section 8): go_conf 0.30-0.80, vol 1e-4-2e-3,
# funding 5e-6-5e-5, htf_tailwind 1.0-1.5, htf_headwind 0.3-0.8.
KEY_RANGES: dict[str, tuple[float, float]] = {
    "go_conf":               (0.30, 0.80),
    "cooldown_min":          (1.0,  60.0),
    "vol_threshold":         (1e-4, 2e-3),
    "funding_threshold":     (5e-6, 5e-5),
    "htf_tailwind":          (1.00, 1.50),
    "htf_headwind":          (0.30, 0.80),
    "RL_LONG_BIAS":          (0.50, 1.50),
    "RL_SHORT_BIAS":         (0.50, 1.50),
    "RL_ABSOLUTE_MIN_PROBABILITY": (0.20, 0.60),
}

SYSTEM_INSTRUCTIONS = """You are an automated parameter tuner for a crypto day-trading orc.
Return ONLY valid JSON. No prose, no markdown, no code fences.

Allowed keys (do not invent others) and acceptable ranges:
  go_conf                        (0.30 .. 0.80)
  cooldown_min                   (1    .. 60)
  vol_threshold                  (1e-4 .. 2e-3)
  funding_threshold              (5e-6 .. 5e-5)
  htf_tailwind                   (1.00 .. 1.50)
  htf_headwind                   (0.30 .. 0.80)
  RL_LONG_BIAS                   (0.50 .. 1.50)
  RL_SHORT_BIAS                  (0.50 .. 1.50)
  RL_ABSOLUTE_MIN_PROBABILITY    (0.20 .. 0.60)
  RL_DISABLE_CYCLICAL_TIME       (true | false)

Your response MUST be exactly this shape (JSON object):
{
  "action": "NO_CHANGE" | "APPLY",
  "params": {<one or more allowed keys with new values inside the ranges>},
  "rationale": "<one sentence>",
  "expected_pf_delta_pct": <number 0..15>,
  "risk_flags": ["<keyword>", ...]
}

If you cannot justify any change, set action to "NO_CHANGE" and params to empty:
  {"action": "NO_CHANGE", "params": {}, "rationale": "no-change",
   "expected_pf_delta_pct": 0, "risk_flags": []}
If you propose a change, set action to "APPLY":
  {"action": "APPLY", "params": {...}, "rationale": "<reason>",
   "expected_pf_delta_pct": <0..15>, "risk_flags": [...]}
"""


class LLMUnavailableError(RuntimeError):
    pass


# ─── public entry ──────────────────────────────────────────────────────────

def query_llm(summary: dict, model: str = DEFAULT_MODEL, host: str = DEFAULT_HOST,
              log_path: str = "meta_log.jsonl", timeout_s: int = 60,
              cycle_id: str | None = None,
              current_params: dict | None = None) -> dict:
    """Send the summary (+optional current_params) to Ollama and return a
    sanitised candidate dict.

    Raises LLMUnavailableError for any connectivity / http / JSON issue.
    """
    user_msg = build_user_message(summary, current_params=current_params)
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_INSTRUCTIONS},
            {"role": "user",   "content": user_msg},
        ],
        "stream": False,
        "options": {
            "temperature":    0.0,
            "seed":           42,
            "top_p":          1.0,
            "repeat_penalty": 1.0,
            "num_predict":    512,
        },
    }

    entry: dict = {
        "_ts":        time.time(),
        "ts_human":   _iso_now(),
        "model":      model,
        "host":       host,
        "summary_size_tokens": _approx_tokens(user_msg),
        "prompt":     user_msg,
        "prompt_hash": hashlib.md5(user_msg.encode("utf-8")).hexdigest(),
        "cycle_id":   cycle_id or "",
    }

    url = host.rstrip("/") + "/api/chat"
    try:
        t0 = time.time()
        r = requests.post(url, json=payload, timeout=timeout_s)
        entry["http_status"]     = r.status_code
        entry["latency_ms"]      = int((time.time() - t0) * 1000)
        entry["raw_response"]    = r.text[:5000]
    except Exception as e:
        entry["error"] = f"connect:{type(e).__name__}:{e}"
        _append_log(log_path, entry)
        raise LLMUnavailableError(f"could not reach ollama at {host}: {e}") from e

    if r.status_code != 200:
        _append_log(log_path, entry)
        raise LLMUnavailableError(f"ollama http {r.status_code}: {r.text[:200]}")

    try:
        body = r.json()
    except Exception as e:
        _append_log(log_path, entry)
        raise LLMUnavailableError(f"bad json from ollama: {e}") from e

    raw_text = ((body.get("message") or {}).get("content")) or ""
    entry["ollama_meta"] = {
        "eval_count":        body.get("eval_count"),
        "total_duration_ms": body.get("total_duration"),
        "model":             body.get("model"),
    }
    entry["model_version"] = str(body.get("model", model) or model)
    entry["assistant_text"] = raw_text

    parsed = _safe_parse_json(raw_text)
    if parsed is None:
        entry["parse_error"] = "could not extract JSON"
        _append_log(log_path, entry)
        raise LLMUnavailableError("LLM did not return parseable JSON")

    clean = _sanitize_candidate(parsed)
    entry["candidate"]    = clean
    entry["sanitize_keys_dropped"] = sorted(
        set((parsed.get("params") or {}).keys()) - set((clean.get("params") or {}).keys())
    )
    _append_log(log_path, entry)
    return clean


# ─── helpers ───────────────────────────────────────────────────────────────

def build_user_message(summary: dict, current_params: dict | None = None) -> str:
    """Compact flat-text re-encoding of the summary dict (~<=800 tokens).

    Optionally includes current parameter values so the LLM knows the baseline.
    """
    parts = []
    parts.append(
        f"PERFORMANCE SUMMARY (last {summary.get('window_days', 0):.1f} days, "
        f"{summary.get('trades_total', 0)} trades, "
        f"{len(summary.get('per_coin', {}) or {})} coins):"
    )
    b = summary.get("baseline", {}) or {}
    parts.append(
        "BASELINE  WR={wr} PF={pf} exp={ex} max_dd={dd} freq/d={f}".format(
            wr=b.get("win_rate"), pf=b.get("PF"), ex=b.get("expectancy"),
            dd=b.get("max_dd"),  f=b.get("freq_per_day")
        )
    )
    parts.append("PER-COIN (winners first if any):")
    pc = summary.get("per_coin") or {}
    for coin, m in list(pc.items())[:6]:
        parts.append(
            "  {c} n={n} wr={w} PF={pf} exp={e} max_dd={dd} max_L_streak={ls}".format(
                c=coin, n=m.get("trades"), w=m.get("win_rate"),
                pf=m.get("profit_factor"), e=m.get("expectancy"),
                dd=m.get("max_drawdown"), ls=m.get("consecutive_losses")
            )
        )
    parts.append("CONFIDENCE BUCKETS:")
    for k, v in (summary.get("confidence_buckets") or {}).items():
        parts.append(f"  {k}: PF={(v or {}).get('profit_factor')} "
                     f"wr={(v or {}).get('win_rate')} "
                     f"n={(v or {}).get('trades')}")
    mc = summary.get("market_context") or {}
    parts.append(
        f"MARKET: btc_atr_pct={mc.get('btc_atr_pct')} "
        f"fng={mc.get('fng')} funding={mc.get('funding')}"
    )
    # Cap exit_breakdown to top-3 reasons to avoid token bloat on big logs.
    eb = summary.get("exit_breakdown") or {}
    top_eb = dict(sorted(eb.items(), key=lambda kv: -kv[1].get("count", 0))[:3])
    parts.append("EXIT_BREAKDOWN (top reasons): " + json.dumps(top_eb, default=str, separators=(",", ":")))

    # Current params block (spec step 7: prompt from summary + current params)
    if current_params:
        cp_line = "CURRENT_PARAMS: " + json.dumps(current_params, default=str, separators=(",", ":"))
        parts.append(cp_line)
        parts.append("Propose changes to any of the above CURRENT_PARAMS keys. Return ONLY the JSON object described in the system message.")
    else:
        parts.append("Return ONLY the JSON object described in the system message.")

    text = "\n".join(parts)
    if _approx_tokens(text) > 850:
        # Last-resort: keep only headline + per_coin + baseline.
        text = "\n".join(parts[:3] + [p for p in parts if p.startswith("  ")])
    return text


def _safe_parse_json(text: str):
    if not text:
        return None
    text = text.strip()
    # strip markdown code fences if present
    if text.startswith("```"):
        try:
            nl = text.find("\n", 0)
            end = text.rfind("```")
            if nl >= 0 and end > nl:
                text = text[nl + 1:end].strip()
        except Exception:
            text = text.strip("`")
    try:
        return json.loads(text)
    except Exception:
        start = text.find("{")
        end   = text.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except Exception:
                return None
        return None


def _sanitize_candidate(parsed: dict) -> dict:
    """Filter to ALLOWED_KEYS, coerce types, clamp numerics, cap output fields.

    Preserves the ``action`` field ("NO_CHANGE" | "APPLY") so the orchestrator
    can make an explicit decision without inferring from empty params.
    """
    action = "APPLY"  # default: proceed if params present
    if isinstance(parsed, dict):
        raw_action = str(parsed.get("action", "") or "").strip().upper()
        if raw_action in ("NO_CHANGE", "APPLY"):
            action = raw_action

    params: dict = {}
    p = parsed.get("params") if isinstance(parsed, dict) else None
    if isinstance(p, dict):
        for k, v in p.items():
            if k not in ALLOWED_KEYS:
                continue
            if k == "RL_DISABLE_CYCLICAL_TIME":
                params[k] = bool(v)
                continue
            try:
                params[k] = float(v)
            except Exception:
                continue
    # clamp numerics
    for k in list(params.keys()):
        if k == "RL_DISABLE_CYCLICAL_TIME":
            continue
        if k in KEY_RANGES:
            lo, hi = KEY_RANGES[k]
            try:
                params[k] = max(lo, min(hi, float(params[k])))
            except Exception:
                params.pop(k, None)

    # If action is NO_CHANGE, force empty params regardless.
    if action == "NO_CHANGE":
        params = {}

    rationale = ""
    expected = 0.0
    risks: list[str] = []
    if isinstance(parsed, dict):
        rationale = str(parsed.get("rationale", "") or "")[:280]
        try:
            expected = max(0.0, min(15.0, float(parsed.get("expected_pf_delta_pct", 0) or 0)))
        except Exception:
            expected = 0.0
        raw_flags = parsed.get("risk_flags", [])
        if isinstance(raw_flags, list):
            risks = [str(x)[:64] for x in raw_flags[:5]]

    return {"action": action, "params": params, "rationale": rationale,
            "expected_pf_delta_pct": expected, "risk_flags": risks}


def _append_log(log_path: str, entry: dict):
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    try:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=str) + "\n")
    except Exception as e:
        LOG.warning("could not append to %s: %s", log_path, e)


def _approx_tokens(s: str) -> int:
    return max(1, int(len(s) / APPROX_CHARS_PER_TOKEN))


def _iso_now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()
