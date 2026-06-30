"""
System-wide telemetry — thread-safe counters, timing aggregation, and
a consolidated `get_full_telemetry()` export for the /telemetry endpoint.

Categories:
  server   — uptime, version
  routes   — per-route request counts + error counts (fed by Flask middleware)
  cache    — delegates to state.get_cache_stats()
  signals  — per-signal timing (avg/max/last, calls, errors)
  chat     — Anthropic/Llama/TTS call counts, errors, prompt cache
  api      — HL/CoinGlass/Coingecko call counts, errors
  db       — write count, session count
  orc      — shadow feeder state, optimizer status

Usage (in routes):
    from telemetry import telemetry
    telemetry.count("chat", "anthropic")            # simple count
    telemetry.error("chat", "anthropic")            # count + error
    with telemetry.track("api", "hyperliquid"):     # timed block
        response = requests.post(...)

Usage (endpoint):
    from telemetry import telemetry
    return jsonify(telemetry.snapshot())
"""

import os
import time
import threading
from contextlib import contextmanager


class Telemetry:
    """Thread-safe telemetry singleton. Use the module-level `telemetry` instance."""

    def __init__(self):
        self._lock = threading.Lock()
        self._start = time.time()

        # ── Per-category subs: {sub_name: {"calls": int, "errors": int, "total_ms": float, "max_ms": float}}
        self._subs = {}   # category -> sub -> dict

        # ── Route counters: {endpoint: {"requests": int, "errors": int}}
        self._routes = {}

        # ── Signal timing: {signal_type: {"calls": int, "errors": int, "total_ms": float, "max_ms": float}}
        #    Separate namespace from _subs for clarity in snapshot.
        self._signal_timing = {}

        # ── Prompt cache hits
        self._prompt_cache = {"reads": 0, "writes": 0}

    # ──────────────────────────────────────────────────────────────────
    # COUNT — fast-fire counter (no timing)
    # ──────────────────────────────────────────────────────────────────
    def count(self, category: str, sub: str, n: int = 1) -> None:
        with self._lock:
            entry = self._subs.setdefault(category, {}).setdefault(sub,
                {"calls": 0, "errors": 0, "total_ms": 0.0, "max_ms": 0.0})
            entry["calls"] += n

    def error(self, category: str, sub: str) -> None:
        with self._lock:
            entry = self._subs.setdefault(category, {}).setdefault(sub,
                {"calls": 0, "errors": 0, "total_ms": 0.0, "max_ms": 0.0})
            entry["calls"] += 1
            entry["errors"] += 1

    # ──────────────────────────────────────────────────────────────────
    # TRACK — context manager (timed, auto-errors)
    # ──────────────────────────────────────────────────────────────────
    @contextmanager
    def track(self, category: str, sub: str):
        """Usage: with telemetry.track(\"api\", \"hyperliquid\"): ..."""
        t0 = time.perf_counter()
        ok = True
        try:
            yield
        except Exception:
            ok = False
            raise
        finally:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                entry = self._subs.setdefault(category, {}).setdefault(sub,
                    {"calls": 0, "errors": 0, "total_ms": 0.0, "max_ms": 0.0})
                entry["calls"] += 1
                entry["total_ms"] += elapsed_ms
                entry["max_ms"] = max(entry["max_ms"], elapsed_ms)
                if not ok:
                    entry["errors"] += 1

    # ──────────────────────────────────────────────────────────────────
    # SIGNAL TIMING — dedicated aggregator for /signals pipeline
    # ──────────────────────────────────────────────────────────────────
    def signal_time(self, signal_type: str, elapsed_ms: float) -> None:
        """Record one signal-generation timing sample."""
        with self._lock:
            entry = self._signal_timing.setdefault(signal_type,
                {"calls": 0, "errors": 0, "total_ms": 0.0, "max_ms": 0.0, "last_ms": 0.0})
            entry["calls"] += 1
            entry["total_ms"] += elapsed_ms
            entry["max_ms"] = max(entry["max_ms"], elapsed_ms)
            entry["last_ms"] = round(elapsed_ms, 2)

    def signal_error(self, signal_type: str) -> None:
        with self._lock:
            entry = self._signal_timing.setdefault(signal_type,
                {"calls": 0, "errors": 0, "total_ms": 0.0, "max_ms": 0.0, "last_ms": 0.0})
            entry["calls"] += 1
            entry["errors"] += 1

    # ──────────────────────────────────────────────────────────────────
    # ROUTE — per-endpoint request/error counters (fed by middleware)
    # ──────────────────────────────────────────────────────────────────
    def route_request(self, endpoint: str) -> None:
        with self._lock:
            entry = self._routes.setdefault(endpoint, {"requests": 0, "errors": 0})
            entry["requests"] += 1

    def route_error(self, endpoint: str) -> None:
        with self._lock:
            entry = self._routes.setdefault(endpoint, {"requests": 0, "errors": 0})
            entry["errors"] += 1

    # ──────────────────────────────────────────────────────────────────
    # PROMPT CACHE
    # ──────────────────────────────────────────────────────────────────
    def prompt_cache(self, reads: int = 0, writes: int = 0) -> None:
        with self._lock:
            self._prompt_cache["reads"] += reads
            self._prompt_cache["writes"] += writes

    # ──────────────────────────────────────────────────────────────────
    # SNAPSHOT — full system picture
    # ──────────────────────────────────────────────────────────────────
    def snapshot(self) -> dict:
        """Return a frozen snapshot of all telemetry. Thread-safe."""
        with self._lock:
            uptime = round(time.time() - self._start, 1)

            # ── Build per-sub aggregates ──
            def _sub_snapshot(d: dict) -> dict:
                out = {}
                for name, v in d.items():
                    c = v["calls"]
                    out[name] = {
                        "calls": c,
                        "errors": v["errors"],
                        "error_rate": round(v["errors"] / max(c, 1), 4),
                        "avg_ms": round(v["total_ms"] / max(c, 1), 2),
                        "max_ms": round(v["max_ms"], 2),
                    }
                return out

            # ── Signal timing snapshot ──
            signal_timing = {}
            for sig_type, v in self._signal_timing.items():
                c = v["calls"]
                signal_timing[sig_type] = {
                    "calls": c,
                    "errors": v["errors"],
                    "avg_ms": round(v["total_ms"] / max(c, 1), 2),
                    "max_ms": round(v["max_ms"], 2),
                    "last_ms": v["last_ms"],
                }

            # ── Routes snapshot ──
            routes_snapshot = {}
            total_requests = total_errors = 0
            for ep, v in self._routes.items():
                routes_snapshot[ep] = dict(v)
                total_requests += v["requests"]
                total_errors += v["errors"]

            return {
                "server": {
                    "uptime_seconds": uptime,
                    "uptime_human": f"{uptime // 3600:.0f}h {(uptime % 3600) // 60:.0f}m {uptime % 60:.0f}s",
                    "version": self._get_version(),
                },
                "routes": {
                    "total_requests": total_requests,
                    "total_errors": total_errors,
                    "endpoints": routes_snapshot,
                },
                "cache": self._get_cache_stats(),
                "signals": {
                    "timing": signal_timing,
                    "last_direction": self._get_last_direction(),
                },
                "chat": _sub_snapshot(self._subs.get("chat", {})),
                "api": _sub_snapshot(self._subs.get("api", {})),
                "db": {
                    **self._get_db_stats(),
                    "prompt_cache": dict(self._prompt_cache),
                },
                "orc": self._get_orc_state(),
                "overseer": self._get_overseer_state(),
                "chat": self._get_chat_status(),
            }

    # ──────────────────────────────────────────────────────────────────
    # Private: pull external state without locking deps
    # ──────────────────────────────────────────────────────────────────
    @staticmethod
    def _get_version() -> str:
        try:
            import server as _srv
            return getattr(_srv, "VERSION", "?")
        except Exception:
            return "?"

    @staticmethod
    def _get_cache_stats() -> dict:
        try:
            from state import get_cache_stats
            return get_cache_stats()
        except Exception:
            return {"error": "unavailable"}

    @staticmethod
    def _get_last_direction() -> dict:
        try:
            from routes.signals import _last_signals
            s = _last_signals
            if not s:
                return {}
            return {c: s[c].get("direction", "?") for c in ("BTC", "ETH", "SOL") if c in s}
        except Exception:
            return {}

    @staticmethod
    def _get_db_stats() -> dict:
        try:
            import db as _db
            sessions = len(getattr(_db, "_memory_msg_count", {}))
            db_sub = telemetry._subs.get("db", {}).get("writes", {})
            return {
                "active_sessions": sessions,
                "writes": db_sub.get("calls", 0),
                "write_errors": db_sub.get("errors", 0),
                "wal_mode": True,
                "db_path": getattr(_db, "_DB_PATH", "?"),
            }
        except Exception:
            return {"error": "unavailable"}

    @staticmethod
    def _get_orc_state() -> dict:
        try:
            from orc.shadow_feeder import get_state as _sf_get
            st = _sf_get()
            import json as _json
            opt_path = os.path.join(os.path.dirname(__file__), "orc", "optimizer_state.json")
            opt_state = "?"
            if os.path.exists(opt_path):
                with open(opt_path, encoding="utf-8") as _f:
                    opt_state = _json.load(_f).get("state", "?")
            return {
                "equity": st.get("equity"),
                "session_pnl": st.get("session_pnl"),
                "closed_trades": st.get("session_closed"),
                "win_rate": st.get("win_rate"),
                "optimizer_state": opt_state,
                "circuit_breaker": st.get("circuit_breaker", {}).get("active", False),
            }
        except Exception:
            return {"status": "unavailable"}

    @staticmethod
    def _get_overseer_state() -> dict:
        try:
            import json
            path = os.path.join(os.path.dirname(__file__), "overseer_state.json")
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    d = json.load(f)
                return {
                    "status": d.get("status", "?"),
                    "ts": d.get("human_ts", "?"),
                    "digest": d.get("llm_digest", ""),
                }
            return {"status": "pending"}
        except Exception:
            return {"status": "error"}

    @staticmethod
    def _get_chat_status() -> dict:
        """Return chat LLM availability and last call info."""
        try:
            from routes.chat import _last_call as _lc, _get_ollama_models
            last_call = _lc or {}
            age = int(time.time() - last_call.get("ts", 0)) if last_call else None
            return {
                "anthropic": bool(os.getenv("ANTHROPIC_API_KEY")),
                "elevenlabs": bool(os.getenv("ELEVENLABS_API_KEY") and os.getenv("ELEVENLABS_VOICE_ID")),
                "ollama_models_count": len(_get_ollama_models()),
                "last_call_age_s": age,
                "last_coin": last_call.get("coin") if last_call else None,
            }
        except Exception:
            return {"status": "unavailable"}


telemetry = Telemetry()
