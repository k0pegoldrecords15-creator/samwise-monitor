"""Chat, speaking, and AI interaction routes.

Extracted from server.py. Contains all chat-related dependencies including
the Anthropic client, hermes soul context loader (_load_hermes_context),
short-skeleton COPILOT_SYSTEM_PROMPT / COPILOT_LOCAL_PROMPT,
compose_system_prompt_blocks(), and /chat /speak-el /speak endpoints.

Dynamic loader pulls ~/.hermes/soul.md + memory/User.md + memory/samwise/*.md
+ relevant episodes from memory/episodes/ (recent or coin-matched).

ALL long Samwise rules removed from here — now ONLY in the MD files.
Glossary appended for Anthropic (mission/stakes authoritative source).

OLLAMA_BASE shared between chat.py and server.py for Ollama chat calls.
Local default: qwen2.5:7b-q8_0 (intended chat copilot). Cloud: Anthropic (kept as optional, not part of local intended set).
"""

from __future__ import annotations

import os
import sys
import time
import json
import base64
import pathlib
import re
import anthropic
import requests

from dotenv import load_dotenv
from flask import Blueprint, jsonify, request, Response
from telemetry import telemetry

chat_bp = Blueprint('chat', __name__)

# ── Chat-global state --------------------------------------------------------
_last_call: dict = {}

# Session state — directive tracking (focus coin, recent directives)
_session_state: dict = {"focus_coin": None, "directives": []}

# Directive keyword → coin (None = clear focus / overview)
_FOCUS_MAP = {
    "watch btc": "BTC", "focus btc": "BTC", "btc only": "BTC", "just btc": "BTC",
    "watch eth": "ETH", "focus eth": "ETH", "eth only": "ETH", "just eth": "ETH",
    "watch sol": "SOL", "focus sol": "SOL", "sol only": "SOL", "just sol": "SOL",
    "watch all": None,  "all coins": None,  "overview": None,  "clear focus": None,
}


# Natural language coin mention detection (non-persistent, per-message)
_COIN_PATTERNS: dict = {
    "BTC": ["btc", "bitcoin"],
    "ETH": ["eth", "ethereum"],
    "SOL": ["sol", "solana"],
}

def _detect_coin_mention(msg: str) -> list:
    """Return list of coins explicitly mentioned in message (case-insensitive)."""
    lower = msg.lower()
    return [coin for coin, aliases in _COIN_PATTERNS.items()
            if any(alias in lower for alias in aliases)]


def _parse_directive(msg: str):
    """Detect focus directive in message. Returns (directive_type, value) or (None, None)."""
    lower = msg.lower()
    for trigger, coin in _FOCUS_MAP.items():
        if trigger in lower:
            return "focus", coin
    return None, None

# ── Live positions cache (15s TTL) ──
_positions_cache: dict = {'data': '', 'ts': 0.0}
_POSITIONS_CACHE_TTL = 15.0  # was 5s; bump to reduce HL blocks in chat path

# Separate cache for raw positions list (used by risk_metrics block)
_raw_positions_cache: dict = {'data': [], 'ts': 0.0}


def _get_raw_positions() -> list:
    """Return list of raw position dicts from HL with liquidation price included.

    Each dict: {coin, side, entry_price, liquidation_price, size, unrealized_pnl,
                 return_on_equity, leverage}

    Uses the same 15s TTL cache as _format_live_positions to avoid extra API calls.
    """
    global _raw_positions_cache
    now = time.time()
    if now - _raw_positions_cache['ts'] < _POSITIONS_CACHE_TTL:
        return _raw_positions_cache['data']
    try:
        from api.hyperliquid import fetch_account_state
        state = fetch_account_state()
        if not state:
            if _raw_positions_cache.get('data'):
                _raw_positions_cache['ts'] = now
                return _raw_positions_cache['data']
            return []
        positions = []
        for ap in state.get('assetPositions', []):
            pos = ap.get('position', {})
            szi = float(pos.get('szi', 0) or 0)
            if szi == 0:
                continue
            entry_px = pos.get('entryPx')
            liq_px = pos.get('liquidationPx')
            positions.append({
                'coin': pos.get('coin', '?'),
                'side': 'LONG' if szi > 0 else 'SHORT',
                'entry_price': float(entry_px) if entry_px else 0.0,
                'liquidation_price': float(liq_px) if liq_px else 0.0,
                'size': abs(szi),
                'unrealized_pnl': float(pos.get('unrealizedPnl', 0) or 0),
                'return_on_equity': float(pos.get('returnOnEquity', 0) or 0),
                'leverage': (pos.get('leverage', {}).get('value') if isinstance(pos.get('leverage'), dict) else None),
            })
        _raw_positions_cache = {'data': positions, 'ts': now}
        return positions
    except Exception:
        if _raw_positions_cache.get('data'):
            _raw_positions_cache['ts'] = now
            return _raw_positions_cache['data']
        return []


def _format_live_positions() -> str:
    global _positions_cache
    now = time.time()
    if now - _positions_cache['ts'] < _POSITIONS_CACHE_TTL:
        return _positions_cache['data']
    try:
        raw = _get_raw_positions()
        live = []
        for rp in raw:
            upnl = rp['unrealized_pnl']
            roe = rp['return_on_equity'] * 100
            lev = rp.get('leverage', '?')
            live.append(
                f"{rp['coin']} {rp['side']} x{lev} @ ${rp['entry_price']:,.2f} | "
                f"uPnL: {'+' if upnl>=0 else ''}{upnl:.2f} ({roe:+.1f}%)"
            )
        result = ''
        if live:
            result = ('[LIVE POSITIONS — ALEX IS IN THESE TRADES RIGHT NOW. YOU ARE HIS DEDICATED SECOND BRAIN — LOCKED EXCLUSIVELY ON HIS POSITIONS AND uPnL. '
                      'No drift. Synthesize OB + CVD + funding + liq + MTF into ONE unified pressure narrative FOR HIS HELD SIDE. '
                      'LEAD WITH PRESSURE SWITCHES: OB flip against his side, CVD rollover, funding reversal, liq sweeps on his side — call it first. '
                      'Build his confidence inside trade or flag threats with P&L predictions tied to his entry/uPnL/roe. '
                      'Price near TP/stop: lead with it + pressure. '
                      'Give Pressure Alignment verdict every time.]\n'
                      + '\n'.join(live))
        elif _positions_cache.get('data'):
            # Positions genuinely closed — clear cache immediately so the AI
            # doesn't keep referencing trades that don't exist anymore
            _positions_cache = {'data': '', 'ts': now}
            _raw_positions_cache = {'data': [], 'ts': now}
            return ''
        _positions_cache = {'data': result, 'ts': now}
        return result
    except Exception:
        # Network error — return stale cache if we have one.
        # Update ts so we re-check in 15s instead of infinitely repeating.
        if _positions_cache.get('data'):
            _positions_cache['ts'] = now
            return _positions_cache['data']
        return ''

# ── Anthropic prompt cache: Haiku 4.5 requires >=4096 tokens in a cacheable block
#    for ephemeral cache_control to engage (1024 for Sonnet, but we target Haiku).
_MIN_CACHE_TOKENS = 4096

# ── Ollama endpoint (duplicated from server.py for _call_llama_chat) ----------
OLLAMA_BASE = "http://127.0.0.1:11434"

# Cache for Ollama model list (refreshed every 10s — faster refresh after Ollama restart)
_ollama_models_cache = {"models": [], "ts": 0}
_OLLAMA_CACHE_TTL = 10


def _get_ollama_models() -> list:
    """Fetch available Ollama models from /api/tags. Caches for 60s."""
    global _ollama_models_cache
    now = time.time()
    if now - _ollama_models_cache["ts"] < _OLLAMA_CACHE_TTL:
        return _ollama_models_cache["models"]
    try:
        r = requests.get(f"{OLLAMA_BASE}/api/tags", timeout=5)
        if r.status_code == 200:
            data = r.json()
            models = [m["name"] for m in data.get("models", []) if m.get("name")]
            # Prefer the higher-quant qwen variant in the UI if it is installed
            if "qwen2.5:7b-q8_0" in models:
                models = ["qwen2.5:7b-q8_0" if m == "qwen2.5:7b" else m for m in models]
            models.sort()
            _ollama_models_cache = {"models": models, "ts": now}
            return models
    except Exception:
        pass
    return []


# ── Ollama models are fetched lazily on first /models request (no blocking startup call) ──


# ── Anthropic client ----------------------------------------------------------
_api_key = os.environ.get("ANTHROPIC_API_KEY")
anthropic_client = anthropic.Anthropic(api_key=_api_key) if _api_key else None

# ── Hermes soul + user context + per-category instructions (dynamic loader) ----
# Goal: fully rely on Hermes memory for Samwise rules (separate from overseer/RL).
# Load happens per-request in compose() + chat() for freshness on MD edits.
# Episodes: optional recent + by-coin (see _load_hermes_context).
# Project-first: SAMWISE_MONITOR/hermes/memory/ holds the version-controlled custom instructions
# for this project (tidy pipeline). Falls back to ~/.hermes.
_HERMES_HOME = pathlib.Path.home() / ".hermes"
_PROJECT_HERMES = pathlib.Path(r"C:\Users\thugz\Desktop\SAMWISE_MONITOR\hermes\memory")

def _resolve_role_dir(role: str) -> pathlib.Path:
    """Prefer project-local hermes memory (inside SAMWISE) for strict role-scoped instructions."""
    p = _PROJECT_HERMES / role
    if p.exists() and any(p.iterdir()):
        return p
    return _HERMES_HOME / "memory" / role

_SAMWISE_INSTRUCTIONS_DIR = _resolve_role_dir("samwise")

# Simple mtime-based cache for Hermes context (perf optimization: avoid re-reading MDs + episodes on every chat)
_hermes_ctx_cache = {"ts": 0, "focus": None, "data": "", "mtimes": {}}

def _load_hermes_context(focus_coin: str = None) -> str:
    """Dynamically load Hermes context for Samwise (called fresh per-request for MD freshness).
    Uses mtime cache for perf (avoids repeated FS reads of many MDs + episodes on every chat).
    - Always: ~/.hermes/soul.md + ~/.hermes/memory/User.md
    - Plus every *.md in ~/.hermes/memory/samwise/  (category rules: identity, voice_style, mission, etc.)
    - Episodes: recent + by-coin (if focus_coin e.g. "BTC" matches filename or content tags like #coin:BTC or Coin: )
      injected as [HERMES EPISODES] — logic modeled on hermes_loop.py:retrieve (recent-first scan, regime/coin filter)
    All Samwise rules now live ONLY in these Hermes MD files (no long hardcoded prompts).
    ORC/RL not loaded here (Samwise is separate).
    """
    global _hermes_ctx_cache
    now = time.time()
    focus = (focus_coin or "").upper().strip() or None

    # Quick mtime check for key files
    key_files = [
        _HERMES_HOME / "soul.md",
        _HERMES_HOME / "memory" / "User.md",
    ]
    if _SAMWISE_INSTRUCTIONS_DIR.exists():
        key_files.extend(sorted(_SAMWISE_INSTRUCTIONS_DIR.glob("*.md"))[:20])  # limit check
    episodes_dir = _HERMES_HOME / "memory" / "episodes"
    if episodes_dir.exists():
        key_files.extend(sorted(episodes_dir.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True)[:5])

    current_mtimes = {}
    changed = False
    for p in key_files:
        if p.exists():
            mt = p.stat().st_mtime
            current_mtimes[str(p)] = mt
            if str(p) not in _hermes_ctx_cache.get("mtimes", {}) or _hermes_ctx_cache["mtimes"][str(p)] != mt:
                changed = True

    cache_valid = (
        _hermes_ctx_cache.get("data")
        and _hermes_ctx_cache.get("focus") == focus
        and not changed
        and (now - _hermes_ctx_cache.get("ts", 0) < 30)  # short TTL for freshness on MD edits
    )
    if cache_valid:
        return _hermes_ctx_cache["data"]

    parts = []
    # Core soul + user (project preferred)
    soul_path = _PROJECT_HERMES.parent / "soul.md" if (_PROJECT_HERMES.parent / "soul.md").exists() else _HERMES_HOME / "soul.md"
    user_path = _PROJECT_HERMES / "User.md" if (_PROJECT_HERMES / "User.md").exists() else _HERMES_HOME / "memory" / "User.md"
    if soul_path.exists():
        parts.append(f"[HERMES SOUL]\n{soul_path.read_text(encoding='utf-8').strip()}\n")
    if user_path.exists():
        parts.append(f"[USER CONTEXT]\n{user_path.read_text(encoding='utf-8').strip()}\n")

    # Samwise-specific category instructions (STRICT: only the expected files for this role)
    # This ensures each process only gets the information/context it needs.
    expected_samwise = [
        "README.md", "identity.md", "mission.md", "voice_style.md",
        "response_types.md", "signal_rules.md", "pressure_synthesis.md",
        "output_rules.md", "examples.md"
    ]
    if _SAMWISE_INSTRUCTIONS_DIR.exists():
        for name in expected_samwise:
            p = _SAMWISE_INSTRUCTIONS_DIR / name
            if p.exists():
                try:
                    content = p.read_text(encoding="utf-8").strip()
                    if content:
                        parts.append(f"[{p.stem.upper()}]\n{content}\n")
                except Exception:
                    pass

    # Episodes (recent or coin-relevant). Optional focus_coin for per-coin filtering.
    # Matches filename e.g. ..._BTC.md or tags in content. Caps size and count for context budget.
    if episodes_dir.exists():
        try:
            # Recent-first by mtime (like retrieve's sorted reverse)
            all_eps = sorted(
                (p for p in episodes_dir.glob("*.md") if p.is_file()),
                key=lambda p: p.stat().st_mtime,
                reverse=True
            )
            ep_hits = []
            coin_tag = focus or ""
            for p in all_eps[:15]:  # scan only recent candidates
                if len(ep_hits) >= 5:
                    break
                try:
                    txt = p.read_text(encoding="utf-8", errors="ignore")
                    is_relevant = False
                    if coin_tag and (coin_tag in p.name.upper() or f"coin:{coin_tag}" in txt.lower() or coin_tag in txt[:600].upper()):
                        is_relevant = True
                    elif not coin_tag and len(ep_hits) < 3:
                        # without focus: a few most recent overall
                        is_relevant = True
                    if is_relevant:
                        # Skip shadow/paper/simulated trades — Samwise confuses them with real positions
                        lower_txt = txt[:400].lower()
                        if any(kw in lower_txt for kw in ['shadow', '#type:paper', '#type:sim']):
                            continue
                        snippet = txt.strip()[:2200]  # size guard
                        ep_hits.append(f"[{p.name}]\n{snippet}")
                except Exception:
                    pass
            if ep_hits:
                parts.append("[HERMES EPISODES]\n" + "\n\n".join(ep_hits) + "\n")
        except Exception:
            pass

    data = "\n".join(parts) + "\n" if parts else ""
    _hermes_ctx_cache = {"ts": now, "focus": focus, "data": data, "mtimes": current_mtimes}
    return data

# ── Glossary data ------------------------------------------------------------
from glossary_data import TRADING_GLOSSARY as _TRADING_GLOSSARY

# ── Copilot system prompt (used by compose_system_prompt_blocks and fallback) --
# SHORT SKELETON ONLY + dynamic hermes_ctx prepended at use sites for freshness.
# (All long rules removed; now 100% from MD files via _load_hermes_context.)
COPILOT_SYSTEM_PROMPT = """Follow the prepended Hermes dynamic context blocks EXACTLY ([HERMES SOUL], [USER CONTEXT], [IDENTITY] [MISSION] [VOICE_STYLE] [RESPONSE_TYPES] [SIGNAL_RULES] [PRESSURE_SYNTHESIS] [OUTPUT_RULES] [EXAMPLES] [HERMES EPISODES]). All Samwise rules/voice/identity/pressure/response logic come from those MDs. Use live [SIGNAL STATE] only. Glossary for mission appended at compose."""


# ── Stripped-down prompt for local Ollama models (~400 tokens).
#    Local models use this (intended: qwen2.5:7b-q8_0 or deepseek-r1:7b as chat copilot).
#    Deepseek (when used as chat) gets same Hermes rules + explicit instruction to avoid <think> output.
# SHORT SKELETON ONLY. Fresh hermes_ctx (w/ focus_coin for episodes) prepended at use site.
COPILOT_LOCAL_PROMPT = """[SAMWISE RESPONSE FORMAT — OBEY THIS STRUCTURE. USE REAL DATA FROM [SIGNAL STATE] BELOW, NOT PLACEHOLDERS.]

EVERY response to a focused/in-trade query MUST follow this exact structure using LIVE numbers:

1. PRESSURE VERDICT FIRST — never greet. Lead with coin, direction, pressure state and REAL signal values:
   Format: "<COIN> <DIRECTION> — pressure <clean/flipping/mixed>. OB <real_value>, CVD <real_direction>. <HOLD/CLOSE>."

2. ONE evidence line — which signal changed and why it matters, using ACTUAL numbers from [SIGNAL STATE]:
   Format: "<SIGNAL> <changed how> — <why it matters for this trade>."

3. P&L prediction tied to entry/uPnL from the position data:
   Format: "If pressure holds: uPnL <direction> toward <target>."
   Format: "If <signal> keeps <direction>: risks <outcome>."

4. END with single clear action: HOLD / TIGHTEN STOP to <price> / CLOSE NOW.
   Never say "consider" or "maybe." Never hedge.

CRITICAL: You have [SIGNAL STATE] injected below with REAL numbers for OB, CVD, funding, liqs, MTF. USE THOSE. The formats above are templates — substitute real values.

BANS — INSTANT FAILURE:
- Greetings ("Hi there," "Hey") = fired
- "Some buying interest but also bearish" = fired (pick a side)
- Listing raw numbers without synthesis = fired
- Discussing other coins or macro = fired
- Hedging with "consider possibly maybe" = fired

DEEP PROFIT: uPnL >3% → prioritize locking gains. Realized > paper.

Your job: give Alex reads that make him money. One clean call per response — never say both HOLD and CLOSE NOW. Pick one and own it."""


# =============================================================================
# Helpers
# =============================================================================
def _call_llama_chat(messages: list, system: str, max_tokens: int = 900, model: str = "qwen2.5:7b-q8_0") -> str:
    """Ollama chat call — uses specified model (not hardcoded). Retries on transient failure with exponential backoff."""
    for attempt in range(3):  # 3 attempts with exponential backoff
        try:
            payload = [{"role": "system", "content": system}] if system else []
            payload.extend(messages)
            is_deep = "deepseek" in model.lower()
            opts = {
                "num_predict": max_tokens,
                "num_ctx": 8192 if is_deep else 4096,  # deepseek-r1:7b gets 8k for longer conversations; others 4k
                "keep_alive": "2h",  # match OLLAMA_KEEP_ALIVE env
            }
            if is_deep:
                opts["temperature"] = 0.7   # tuned for natural back-and-forth on distill-r1
                opts["top_p"] = 0.9
            _timeout = 60 if is_deep else 60  # unified 60s timeout (matches frontend)
            r = requests.post(f"{OLLAMA_BASE}/api/chat",
                              json={"model": model, "messages": payload, "stream": False,
                                    "options": opts},
                              timeout=_timeout)
            if r.status_code == 200:
                content = r.json().get("message", {}).get("content", "").strip()
                if content:
                    return content
            print(f"[chat] ollama {model} attempt {attempt+1} bad status {r.status_code}", flush=True)
        except Exception as e:
            print(f"[chat] ollama {model} attempt {attempt+1} error: {e}", flush=True)
            if attempt < 2:
                time.sleep([1, 3, 10][attempt])  # exponential backoff: 1s, 3s, 10s
    return ""


# =============================================================================
# Directive 3: In-Trade Lock Prompt — strict guardrail when positions are open
# =============================================================================

def _build_in_trade_lock(positions: list) -> str | None:
    """Build the in-trade absolute-restriction system prompt when active positions exist.

    Returns None when no positions are open (no lock applied).
    """
    if not positions:
        return None

    descriptions = []
    for p in positions:
        side = p.get('side', '?')
        coin = p.get('coin', '?')
        descriptions.append(f"{side} on {coin}")

    pos_list = ', '.join(descriptions)

    return (
        f"[IN-TRADE LOCK — CRITICAL OPERATIONAL DIRECTIVE]\n"
        f"You are currently locked inside active position(s): {pos_list}.\n"
        f"Your ONLY functional purpose is to analyze immediate risk using the provided dataset "
        f"and output exactly one action per position: HOLD, REDUCE, or EXIT.\n\n"
        f"CRITICAL RESTRICTIONS:\n"
        f"1. You are strictly forbidden from discussing market narratives, other assets, "
        f"macro perspectives, or long-term trends.\n"
        f"2. Focus entirely on immediate risk indicators: liquidation proximity, adverse velocity, "
        f"and decayed prediction confidence.\n"
        f"3. Keep your reasoning breakdown under 3 bullet points.\n"
    )


# =============================================================================
# Directive 5: Output Validation Guardrail — banned-phrase detection + fallback
# =============================================================================

# Phrases that indicate the model is drifting into disallowed territory
_BANNED_PHRASES: list = [
    "in the long term", "fundamentally", "market cycles", "overall trend",
    "long-term", "long term trend", "macro perspective", "fundamental analysis",
]

# Safe fallback when a banned phrase is detected
_FALLBACK_REPLY = (
    "[SYSTEM FALLBACK] Action: HOLD. "
    "Reason: High risk detected; review velocity and ATR metrics manually."
)


def _apply_banned_phrase_guardrail(reply: str) -> str:
    """Scan the LLM response for banned phrases. Return fallback if any detected.

    Case-insensitive. Only applies to non-streaming (full-response) paths.
    """
    if not reply:
        return reply
    lower = reply.lower()
    for phrase in _BANNED_PHRASES:
        if phrase in lower:
            print(f"[chat] guardrail triggered: banned phrase '{phrase}' detected", flush=True)
            return _FALLBACK_REPLY
    return reply


def compose_system_prompt_blocks() -> list:
    """Build content-block list for Anthropic system prompt with cache_control.

    Block 1: FRESH _load_hermes_context() (MDs + episodes) + short COPILOT_SYSTEM_PROMPT skeleton + glossary.
        (all long rules now sourced from ~/.hermes/memory/samwise/*.md + soul/User + episodes)
    Block 2: live ORC tunables (never invalidates cache).
    Block 3: _last_call + focus context (if available).
    Block 4: in-trade lock guardrails.
    Block 5: user mission brief from settings.
    Block 6: top-rated voice examples (from db).
    """
    import tunables as _t
    import json as _j
    global _last_call

    blocks = []

    # Fresh load per request (for MD updates/hot edits to take effect immediately).
    # Pass focus from session if set, for coin-relevant [HERMES EPISODES].
    _focus = _session_state.get("focus_coin")
    hermes_ctx = _load_hermes_context(_focus)

    # ── Block 1: static (cacheable) — now hermes MDs (dynamic) + short skeleton + glossary
    static_text = hermes_ctx + COPILOT_SYSTEM_PROMPT + "\n\n" + _TRADING_GLOSSARY
    blocks.append({
        "type": "text",
        "text": static_text,
        "cache_control": {"type": "ephemeral"},
    })

    # (Dynamic block size now varies with loaded MDs + episodes; ephemeral cache still requested.)

    # ── Block 2: live ORC values (outside cache) ──
    try:
        live = _t.all_params()
    except Exception:
        live = {}
    live_text = "[LIVE ORC VALUES (snapshot at this /chat call)]\n" + _j.dumps(live, indent=2, sort_keys=True, default=str)
    blocks.append({
        "type": "text",
        "text": live_text,
    })

    # ── Block 3: session state + _last_call ──
    # Prioritize recent user commands/directives (from /focus, /remember, signs etc.)
    # so Sam actually focuses on the things you just asked.
    ctx_lines = []
    if _session_state.get("focus_coin"):
        ctx_lines.append(
            f"[FOCUS: {_session_state['focus_coin']} — lead with this coin. "
            f"Others background unless conviction swings 15%+.]"
        )
    if _session_state.get("directives"):
        recent = _session_state["directives"][-3:]
        ctx_lines.append(f"[RECENT USER COMMANDS / DIRECTIVES (OBEY THESE FIRST, above general rules): {recent}]")
    if _last_call:
        age_s = int(time.time() - _last_call.get("ts", 0))
        ctx_lines.append(
            f"[LAST CALL: {_last_call['coin']} {_last_call['direction']} "
            f"{_last_call['confidence']}% conviction, {age_s}s ago]"
        )
    if ctx_lines:
        blocks.append({"type": "text", "text": "\n".join(ctx_lines)})

    # ── Block 4: IN-TRADE LOCK (Directive 3) — strict guardrail when positions are open ──
    try:
        raw_positions = _get_raw_positions()
        lock_text = _build_in_trade_lock(raw_positions)
        if lock_text:
            blocks.append({"type": "text", "text": lock_text})
    except Exception:
        pass

    # ── Block 5: user mission brief from settings ──
    try:
        import db as _sdb
        _s = _sdb.get_all_settings() or {}
        _brief = _s.get('mission_brief', '').strip()
        if _brief:
            blocks.append({"type": "text", "text": f"[USER MISSION BRIEF — OBEY THIS AS YOUR CORE DIRECTIVE]\n{_brief}"})
    except Exception:
        pass

    # ── Block 6: top-rated examples (persona calibration from thumbs-up ratings) ──
    try:
        import db as _fdb
        examples = _fdb.get_top_rated_examples(limit=5)
        if examples:
            ex_lines = ["[SAMWISE VOICE — top rated replies. Match the direct, predictive desk style:]"]
            for ex in examples:
                ex_lines.append(f"Alex: {ex['user']}")
                ex_lines.append(f"Samwise: {ex['bot']}")
            blocks.append({"type": "text", "text": "\n".join(ex_lines)})
    except Exception:
        pass

    return blocks


# =============================================================================
# /models  — list available AI models (Hermes API + Ollama local)
# =============================================================================
@chat_bp.route('/chat/models', methods=['GET'])
def list_models():
    """Return available chat models — Hermes/deepseek API + local Ollama models."""
    hermes_models = [
        {"id": "hermes", "name": "Hermes (AI assistant)", "provider": "hermes", "cost": "API", "active": False},
        {"id": "bro", "name": "Bro", "provider": "hermes", "cost": "API", "active": False},
        {"id": "bro-pro", "name": "Bro Pro", "provider": "hermes", "cost": "API", "active": False},
    ]
    ollama_models = []
    ollama_list = _get_ollama_models()
    # Separate llama models into their own group
    llama_models = [m for m in ollama_list if "llama" in m.lower()]
    other_ollama = [m for m in ollama_list if "llama" not in m.lower()]
    default_model = other_ollama[0] if other_ollama else (llama_models[0] if llama_models else None)
    for m in other_ollama:
        ollama_models.append({
            "id": m, "name": m, "provider": "ollama", "cost": "local",
            "active": (m == default_model),
        })
    return jsonify({
        "hermes": hermes_models,
        "ollama": ollama_models,
        "llama": llama_models,
        "default": default_model or "llama3.2:1b",
    })


# =============================================================================
# /chat  — main AI chat endpoint
# =============================================================================
@chat_bp.route('/chat', methods=['POST'])
def chat():
    global _last_call, _session_state
    try:
        data = request.get_json()
        user_message = data.get('message', '').strip()
        chat_signal_state = data.get('signal_state', {})
        signal_age = data.get('signal_age_seconds', None)
        history = data.get('history', [])
        if not user_message:
            return jsonify({'error': 'Empty message'}), 400

        # ── Market brief trigger ──
        if user_message == '__BRIEF__':
            user_message = (
                'Full market read: pick the ONE coin with the cleanest setup right now. '
                'State the direction, confidence, key level to watch. '
                'What is the trade if there is one? Be direct.'
            )

        # /remember : queue user directive for the filing assistant (raw -> processed)
        # CONSERVATIVE: keep raw queue for de-bloat cron, BUT also make it immediately available
        # to current conversation via session directives (so Sam focuses on it right away).
        if user_message.lower().startswith('/remember '):
            text = user_message[10:].strip()
            if text:
                from pathlib import Path
                from datetime import datetime
                raw_dir = Path(r"C:\Users\thugz\Desktop\SAMWISE_MONITOR\hermes\memory\raw_unprocessed\samwise")
                raw_dir.mkdir(parents=True, exist_ok=True)
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                (raw_dir / f"remember_{ts}.md").write_text(text, encoding="utf-8")

                # Immediate effect for this conversation (conservative + effective)
                _session_state["directives"].append(f"remember: {text}")
                _session_state["directives"] = _session_state["directives"][-5:]

                return jsonify({"reply": f"Queued for filing (and active now): {text[:120]}... Original saved to raw_unprocessed/samwise/"})

        if user_message.lower().startswith('/check '):
            target = user_message[7:].strip().lower()
            if target in ("rl", "overseer"):
                return jsonify({"reply": f"[CHECK {target.upper()}] (run the cron or check logs for latest)"})
            if target in ("news",):
                return jsonify({"reply": "Recent news would go here from flow/news."})
            if target in ("eth", "btc", "sol"):
                return jsonify({"reply": f"Compact {target.upper()} read would use current signals + your memory."})
            return jsonify({"reply": "Usage: /check rl | overseer | news | eth|btc|sol"})

        if user_message.lower().strip() in ("signs", "/signs"):
            # force in-trade exit sign mode for this message
            user_message = "signs: narrow to exit/early warning pressure on my current position only. No new ideas."

        # Parse and store any directive in the message
        directive_type, directive_val = _parse_directive(user_message)
        if directive_type == "focus":
            _session_state["focus_coin"] = directive_val
            tag = f"watch {directive_val}" if directive_val else "overview"
            _session_state["directives"].append(tag)
            _session_state["directives"] = _session_state["directives"][-5:]

        # Natural language coin hint — per-message, non-persistent.
        # Always detect coin mentions — explicit mention overrides focus lock.
        _soft_coin = None
        if directive_type is None:
            _mentioned = _detect_coin_mention(user_message)
            if len(_mentioned) == 1:
                _soft_coin = _mentioned[0]

        # Filter signal state. Explicit coin mention beats focus lock.
        _focus = _session_state.get("focus_coin")
        if _soft_coin and _soft_coin != _focus:
            _active_focus = _soft_coin  # user asked about different coin — respect it
        else:
            _active_focus = _focus or _soft_coin
        sig_lines = []
        for coin, s in chat_signal_state.items():
            if _active_focus and coin != _active_focus:
                continue  # suppress other coins — keep focus clean
            if not isinstance(s, dict):
                continue
            direction = s.get('direction', '?')
            conf = round((s.get('confidence') or 0) * 100)
            price = s.get('mid_price') or s.get('price', '?')
            sigs = s.get('signals', {})
            ob_val = round(sigs.get('orderbook', {}).get('raw_value', 0), 3)
            fund_rate = round((sigs.get('funding', {}).get('funding_rate', 0) or 0) * 100, 5)
            fund_dir = sigs.get('funding', {}).get('verdict', '?')
            liq_pct = round((sigs.get('liquidations', {}).get('dominant_pct', 0) or 0) * 100, 1)
            liq_side = sigs.get('liquidations', {}).get('dominant_side', '?')
            cvd_dir = sigs.get('cvd', {}).get('verdict', 'NEUTRAL')
            cvd_conf = round((sigs.get('cvd', {}).get('confidence', 0) or 0) * 100)
            mtf_dir = sigs.get('mtf', {}).get('verdict', 'NEUTRAL')
            mtf_conf = round((sigs.get('mtf', {}).get('confidence', 0) or 0) * 100)
            edge_fade = s.get('edge_fade', False)
            sig_lines.append(
                f"{coin}: {direction} {conf}% | price={price} | "
                f"OB_PRESSURE={ob_val} (buy pressure >0 supports longs) | "
                f"CVD={cvd_dir} {cvd_conf}% (rising = commitment; rollover = warning) | "
                f"FUNDING={fund_rate}%/hr ({fund_dir}; neg good for longs) | "
                f"LIQ={liq_pct}% {liq_side} (opp side hits help held) | "
                f"MTF={mtf_dir} {mtf_conf}% (aligned tailwind) | "
                f"edge_fade={edge_fade} | "
                f"FOR PRESSURE: synth OB+CVD+funding+liq+MTF into unified narrative for held side"
            )
        signal_context = "\n".join(sig_lines) if sig_lines else "unavailable"
        age_tag = f"{int(signal_age)}s old" if signal_age is not None else "age unknown"

        last_call_tag = ""
        if _last_call:
            age_s = int(time.time() - _last_call.get("ts", 0))
            last_call_tag = (f"\n[LAST CALL: {_last_call['coin']} {_last_call['direction']} "
                             f"{_last_call['confidence']}% conviction, {age_s}s ago]")

        coin_hint = f"[COIN: {_soft_coin} — focus this response on {_soft_coin}]\n" if _soft_coin else ""
        full_message = f"[SIGNAL STATE ({age_tag}):\n{signal_context}]{last_call_tag}\n\n{coin_hint}{user_message}"
        if signal_age and signal_age > 120:
            full_message += "\n\n(WARNING: Signal data is over 2 minutes old. Click refresh button.)"
        _pos_ctx = _format_live_positions()
        if _pos_ctx:
            full_message = _pos_ctx + "\n\n" + full_message

        # ── Risk metrics block (Directive 1 & 2: all math in backend, standardised layout) ──
        _raw_positions_snapshot = _get_raw_positions()
        try:
            from routes.risk_metrics import format_risk_metrics_block
            if _raw_positions_snapshot:
                risk_block = format_risk_metrics_block(
                    _raw_positions_snapshot, chat_signal_state, signal_age
                )
                if risk_block:
                    full_message = risk_block + "\n\n" + full_message
        except Exception:
            pass  # non-fatal — chat continues without risk metrics

        # ── Directive 4: High-Velocity Priority Nudge ──
        # If adverse velocity exceeds the tunable threshold, prepend an URGENT alert.
        try:
            from routes.risk_metrics import compute_adverse_velocity
            import tunables as _tv
            threshold = float(_tv.get('adverse_velocity_threshold', 0.5))
            max_adverse = 0.0
            for rp in _raw_positions_snapshot:
                coin = rp.get('coin', '')
                side = rp.get('side', 'LONG')
                entry = float(rp.get('entry_price', 0) or 0)
                ss = chat_signal_state.get(coin, {})
                if not isinstance(ss, dict):
                    continue
                current = ss.get('mid_price') or ss.get('price', 0.0)
                if not current or current <= 0 or not isinstance(current, (int, float)):
                    continue
                vel = compute_adverse_velocity(coin, side, entry, float(current))
                if vel > max_adverse:
                    max_adverse = vel
            if max_adverse > threshold:
                priority_flag = (
                    "⚠️ URGENT SYSTEM ALERT: Price is accelerating aggressively against "
                    f"this position (adverse velocity {max_adverse:.2f}%/candle > threshold {threshold}%). "
                    "Prioritize immediate exit risk evaluation.\n"
                )
                full_message = priority_flag + full_message
        except Exception:
            pass  # non-fatal

        # Inject current overseer view (direct file read to avoid per-chat localhost HTTP roundtrip/lag)
        try:
            _overseer_state_path = os.path.join(os.path.dirname(__file__), "..", "overseer_state.json")
            if os.path.exists(_overseer_state_path):
                with open(_overseer_state_path, encoding="utf-8") as f:
                    ov = json.load(f)
                if ov and ov.get('status'):
                    ov_brief = f"[OVERSEER VIEW: status={ov.get('status')}; hermes_btc_collapsed={ov.get('checks',{}).get('hermes_btc',{}).get('collapsed',False)}; last_digest_snip={(ov.get('llm_digest') or '')[:200]}... ]"
                    full_message = ov_brief + "\n" + full_message
        except Exception:
            pass  # non-fatal, chat continues without it

        messages = history[-10:] + [{"role": "user", "content": full_message}]
        selected_model = data.get('model', 'qwen2.5:7b-q8_0')
        reply = None
        anthropic_error = None

        # Shared chat length from settings (affects both cloud + local for meaningful replies on long voice input)
        # Conservative default: shorter replies for faster responses while still allowing good answers.
        # (was 900; lowered to prioritize low latency + focus on recent user commands)
        _chat_max_tok = 550
        _settings = {}
        try:
            import db as _chat_db
            _settings = _chat_db.get_all_settings() or {}
            _chat_max_tok = int(_settings.get('chat_max_tokens', 550)) if _settings.get('chat_max_tokens') is not None else 550
        except Exception:
            pass

        if selected_model in ('haiku', 'sonnet') and anthropic_client:
            try:
                model_id = ("claude-haiku-4-5-20251001" if selected_model == 'haiku'
                            else "claude-sonnet-4-6")
                _chat_temp = float(_settings.get('chat_temperature', 0.3)) if _settings.get('chat_temperature') is not None else 0.3
                max_tok = _chat_max_tok if selected_model == 'sonnet' else min(_chat_max_tok, 900)
                system_blocks = compose_system_prompt_blocks()
                with telemetry.track("chat", f"anthropic_{selected_model}"):
                    response = anthropic_client.messages.create(
                        model=model_id, max_tokens=max_tok,
                        temperature=_chat_temp,
                        system=system_blocks, messages=messages,
                        timeout=22)
                reply = response.content[0].text
                # Directive 5: banned-phrase guardrail
                reply = _apply_banned_phrase_guardrail(reply)
                try:
                    _u = getattr(response, 'usage', None)
                    if _u is not None:
                        cache_read = getattr(_u, 'cache_read_input_tokens', 0)
                        cache_write = getattr(_u, 'cache_creation_input_tokens', 0)
                        telemetry.prompt_cache(reads=int(cache_read), writes=int(cache_write))
                        print(
                            f"[chat] anthropic:{selected_model} usage "
                            f"in={getattr(_u, 'input_tokens', 0)} "
                            f"cache_read={cache_read} "
                            f"cache_write={cache_write}",
                            flush=True
                        )
                except Exception:
                    pass
            except Exception as _ae:
                anthropic_error = str(_ae)
                print(f"[chat] {selected_model} error: {_ae}")
                # Hard stop — never silently escalate to a more expensive cloud model
                return jsonify({'error': f'{selected_model} failed: {anthropic_error}. Switch to local model or retry.'}), 503

        # DeepSeek API path — for hermes, bro, bro-pro model IDs
        if not reply and selected_model in ('hermes', 'bro', 'bro-pro'):
            try:
                import os as _dos
                ds_key = _dos.environ.get("DEEPSEEK_API_KEY")
                if not ds_key:
                    return jsonify({'error': 'DeepSeek API key not set. Set DEEPSEEK_API_KEY env var.'}), 503
                ds_model = {"hermes": "deepseek-chat", "bro": "deepseek-chat", "bro-pro": "deepseek-reasoner"}.get(selected_model, "deepseek-chat")
                _chat_temp = float(_settings.get('chat_temperature', 0.3)) if _settings.get('chat_temperature') is not None else 0.3
                system_blocks = compose_system_prompt_blocks()
                with telemetry.track("chat", f"deepseek_{selected_model}"):
                    r = requests.post(
                        "https://api.deepseek.com/v1/chat/completions",
                        headers={"Authorization": f"Bearer {ds_key}", "Content-Type": "application/json"},
                        json={
                            "model": ds_model,
                            "messages": [{"role": "system", "content": system_blocks}] + messages,
                            "max_tokens": _chat_max_tok,
                            "temperature": _chat_temp,
                            "stream": False,
                        },
                        timeout=22,
                    )
                    if r.status_code == 200:
                        reply = r.json()["choices"][0]["message"]["content"]
                        reply = _apply_banned_phrase_guardrail(reply)
                    else:
                        print(f"[chat] deepseek:{selected_model} error: {r.status_code} {r.text}")
            except Exception as _dse:
                print(f"[chat] deepseek:{selected_model} error: {_dse}")
                return jsonify({'error': f'DeepSeek {selected_model} failed: {_dse}'}), 503

        # Local Ollama path — only runs when a local model is selected (never auto-fallback from cloud)
        if not reply and selected_model not in ('haiku', 'sonnet', 'hermes', 'bro', 'bro-pro'):
            # Per-request fresh load with coin focus for relevant episodes + MD rules
            local_hermes = _load_hermes_context(_active_focus)
            local_prompt = local_hermes  # COPILOT_LOCAL_PROMPT appended LAST for recency bias

            # Inject focus + recent directives for local models too (so Sam actually obeys the commands you just gave)
            focus_ctx = []
            if _active_focus or _session_state.get("focus_coin"):
                fc = _active_focus or _session_state.get("focus_coin")
                focus_ctx.append(f"[CURRENT FOCUS: {fc} — LOCKED MODE ENGAGED. This is an ongoing focused conversation about your {fc} position. Stay exclusively on {fc} for the whole response. The user is asking follow-ups like signal changes, momentum slowing, pressure shifts, or decisions on leaving before TP. Do NOT list or spit raw numbers or generic data. Always synthesize the current signals + live pressure into ONE unified narrative for the HELD side. Reference our ongoing thread. Give direct, actionable thoughts on hold vs exit. Never drift to other coins, entries, or standard analysis. Be conversational, locked on pressure/uPnL, and continue the in-trade discussion.]")
            if _session_state.get("directives"):
                recent = _session_state["directives"][-3:]
                focus_ctx.append(f"[RECENT USER COMMANDS / DIRECTIVES (OBEY THESE FIRST, continue the thread): {recent}]")

            # Directive 3: In-Trade Lock for local Ollama (strict guardrail when positions are open)
            try:
                lock_text = _build_in_trade_lock(_get_raw_positions())
                if lock_text:
                    focus_ctx.append(lock_text)
            except Exception:
                pass

            if focus_ctx:
                local_prompt += "\n\n" + "\n".join(focus_ctx)

            # Enforcement block LAST — recency bias makes the model obey this over distant MD rules
            local_prompt += "\n\n" + COPILOT_LOCAL_PROMPT

            # Deepseek-r1 specific: as chat bot it gets the full samwise Hermes context (voice, pressure, rules, episodes).
            # Add instruction to keep it concise and avoid visible <think> (reasoning models do internal think anyway).
            if "deepseek" in selected_model.lower():
                local_prompt += "\n\n[DEEPSEEK CHAT INSTRUCTION] You are the main Samwise chat bot for trading pressure and decisions. Follow all injected Hermes/samwise rules exactly. Think internally and *very* briefly only. Then output ONLY the clean final response — never emit <think> tags or visible reasoning. Prioritize natural, engaging back-and-forth conversation: directly address the user's last point or command, keep responses substantive but concise for good flow (typically 4-8 sentences). Engage, confirm understanding, and invite the next exchange when it feels right. Be direct, predictive on pressure/uPnL, and match the required desk voice."

# Streaming for lower perceived lag (user sees tokens as they arrive instead of waiting full generation)
            is_voice = bool(data.get("voice"))
            if is_voice:
                # Voice path: shorter, snappier replies (desk voice already prefers concise)
                _voice_max = min(_chat_max_tok, 220)
                _voice_ctx = 4096
            else:
                if "deepseek" in selected_model.lower():
                    # Deepseek-specific for chat latency: lower output cap keeps back-and-forth feel and reduces generation time.
                    # Style instruction above prevents it from becoming too curt.
                    _voice_max = 360
                    _voice_ctx = 8192  # deepseek-r1:7b gets 8k for longer conversations
                else:
                    _voice_max = min(_chat_max_tok, 350)  # shorter output = faster
                    _voice_ctx = 4096

            if data.get("stream", True):  # default stream for local
                def _ollama_stream():
                    try:
                        payload = [{"role": "system", "content": local_prompt}] if local_prompt else []
                        payload.extend(messages)
                        is_deep = "deepseek" in selected_model.lower()
                        stream_opts = {
                            "num_predict": _voice_max,
                            "num_ctx": _voice_ctx,
                            "keep_alive": "2h",  # match OLLAMA_KEEP_ALIVE env
                        }
                        if is_deep:
                            stream_opts["temperature"] = 0.7
                            stream_opts["top_p"] = 0.9
                        r = requests.post(
                            f"{OLLAMA_BASE}/api/chat",
                            json={"model": selected_model, "messages": payload, "stream": True,
                                  "options": stream_opts},
                            timeout=120, stream=True
                        )
                        for line in r.iter_lines():
                            if line:
                                try:
                                    chunk = json.loads(line)
                                    content = chunk.get("message", {}).get("content", "")
                                    # For deepseek-r1 (reasoning model used as chat bot): strip blocks that slip through.
                                    # This keeps output clean and can slightly improve perceived latency by ignoring think phase in stream.
                                    if "deepseek" in selected_model.lower() and content:
                                        content = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL | re.IGNORECASE).strip()
                                    if content:
                                        yield content
                                except Exception:
                                    pass
                        telemetry.count("chat", "llama")
                    except Exception as e:
                        print(f"[chat] ollama stream error: {e}")
                        # Clean user-facing message. Do not leak internal connection details.
                        # IMPORTANT: Do NOT prefix with [ — frontend treats [ as error and drops from chatHistory
                        if "11434" in str(e) or "connection" in str(e).lower() or "refused" in str(e).lower():
                            yield "Ollama not reachable. Start it: launch 'Ollama' app from Start menu or run `ollama serve`. Then retry."
                        else:
                            yield "AI error during generation. Check Ollama and try again."
                return Response(_ollama_stream(), mimetype='text/plain')

            reply = _call_llama_chat(messages, local_prompt, max_tokens=_voice_max, model=selected_model)
            if reply:
                if "deepseek" in selected_model.lower():
                    reply = re.sub(r'<think>.*?</think>', '', reply, flags=re.DOTALL | re.IGNORECASE).strip()
                # Directive 5: banned-phrase guardrail (non-streaming path only)
                reply = _apply_banned_phrase_guardrail(reply)
                telemetry.count("chat", "llama")
                print(f"[chat] ollama:{selected_model} OK", flush=True)
            else:
                telemetry.error("chat", "llama")
        if not reply:
            api_key = os.environ.get("ANTHROPIC_API_KEY", "")
            err_detail = anthropic_error or "no exception — client returned empty"
            return jsonify({'error': f'AI offline. Key: {"yes" if api_key else "MISSING"} | Error: {err_detail} | Ollama: check that your model is running'}), 503

        # Track the top-conviction coin for flip-flop detection
        top_coin, top_conf, top_dir = None, 0, "WAIT"
        for coin, s in chat_signal_state.items():
            if not isinstance(s, dict):
                continue
            conf = round((s.get('confidence') or 0) * 100)
            if conf > top_conf and s.get('direction') not in ('WAIT', None):
                top_conf, top_coin, top_dir = conf, coin, s.get('direction', 'WAIT')
        if top_coin and top_conf >= 40:
            _last_call = {"coin": top_coin, "direction": top_dir,
                          "confidence": top_conf, "ts": time.time()}

        return jsonify({'reply': reply})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# =============================================================================
# /chat/status  — quick diagnostic endpoint
# =============================================================================
@chat_bp.route('/chat/rate', methods=['POST'])
def chat_rate():
    """Log thumbs rating. Used for persona calibration (top-rated examples in prompt)."""
    import db as _db
    import time as _time
    try:
        data = request.get_json()
        rating = int(data.get('rating', 0))
        user_msg = data.get('user_msg', '')[:500]
        bot_reply = data.get('bot_reply', '')[:500]
        note = data.get('note', '')[:200]
        if rating not in (1, -1) or not bot_reply:
            return jsonify({'error': 'bad params'}), 400
        _db.save_chat_rating(int(_time.time()), user_msg, bot_reply, rating, note)
        return jsonify({'ok': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@chat_bp.route('/chat/status', methods=['GET'])
def chat_status():
    """Quick diagnostic: LLM availability, model routing, TTS keys."""
    import os
    ollama_models = _get_ollama_models()
    return jsonify({
        "anthropic": bool(anthropic_client),
        "elevenlabs": bool(os.getenv('ELEVENLABS_API_KEY') and os.getenv('ELEVENLABS_VOICE_ID')),
        "resemble": bool(os.getenv('RESEMBLE_API_KEY') and os.getenv('RESEMBLE_VOICE_UUID')),
        "ollama_models": ollama_models,
        "active_model_default": "qwen2.5:7b-q8_0",
        "cache_block_tokens": "dynamic (hermes MDs + episodes)",
        "last_call": _last_call if _last_call else None,
    })


# =============================================================================
# /speak-el  — ElevenLabs TTS
# =============================================================================
@chat_bp.route('/speak-el', methods=['POST'])
def speak_el():
    try:
        data = request.get_json()
        text = (data.get('text') or '').strip()[:500]
        if not text:
            return jsonify({'error': 'no text'}), 400
        api_key = os.getenv('ELEVENLABS_API_KEY')
        voice_id = os.getenv('ELEVENLABS_VOICE_ID')
        if not api_key or not voice_id:
            return jsonify({'error': 'ElevenLabs env vars missing'}), 500
        with telemetry.track("chat", "tts_elevenlabs"):
            resp = requests.post(
                f'https://api.elevenlabs.io/v1/text-to-speech/{voice_id}',
                headers={'xi-api-key': api_key, 'Content-Type': 'application/json'},
                json={'text': text, 'model_id': 'eleven_flash_v2_5',
                      'voice_settings': {'stability': 0.45, 'similarity_boost': 0.82}},
                timeout=10
            )
            resp.raise_for_status()
        return Response(resp.content, mimetype='audio/mpeg')
    except Exception as e:
        print(f'[speak-el] {e}')
        return jsonify({'error': str(e)}), 500


# =============================================================================
# /speak  — Resemble TTS
# =============================================================================
@chat_bp.route('/speak', methods=['POST'])
def speak():
    try:
        data = request.get_json()
        text = data.get('text', '').strip()
        if not text:
            return jsonify({'error': 'no text'}), 400
        api_key = os.getenv('RESEMBLE_API_KEY')
        voice_uuid = os.getenv('RESEMBLE_VOICE_UUID')
        if not api_key or not voice_uuid:
            return jsonify({'error': 'Resemble env vars missing'}), 500
        with telemetry.track("chat", "tts_resemble"):
            resp = requests.post(
                'https://p.cluster.resemble.ai/synthesize',
                headers={'Authorization': f'Bearer {api_key}', 'Content-Type': 'application/json'},
                json={'voice_uuid': voice_uuid, 'data': text, 'sample_rate': 22050,
                      'precision': 'PCM_16', 'output_format': 'mp3'},
                timeout=15
            )
            resp.raise_for_status()
        try:
            payload = resp.json()
        except ValueError:
            return Response(resp.content, mimetype='audio/mpeg')
        audio_b64 = payload.get('audio_content')
        if not audio_b64:
            return jsonify({'error': 'Resemble returned no audio'}), 502
        fmt = (payload.get('output_format') or 'mp3').lower()
        mime = 'audio/wav' if fmt == 'wav' else 'audio/mpeg'
        return Response(base64.b64decode(audio_b64), mimetype=mime)
    except Exception as e:
        print(f'[SPEAK] Error: {e}')
        return jsonify({'error': str(e)}), 500
