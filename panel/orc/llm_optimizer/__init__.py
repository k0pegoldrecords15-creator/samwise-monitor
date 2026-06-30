"""orc/llm_optimizer -- offline meta-optimizer (Phase 1: observe-only).

Public API:
    run_optimizer_cycle(force: bool = False) -> dict

Cycle states:
    IDLE -> BUILDING -> VALIDATING -> APPLYING? -> COMPLETE / FAILED

Authority ladder (from optimizer_config.json or ORC_OPT_LEVEL):
    0  observe     -- log recommendation, never touch params.json
    1  recommend   -- write recommendation to lineage + log (no apply)
    >=2 auto-apply -- backup -> tunables.update() -> lineage

Configuration precedence:
    1. orc/optimizer_config.json       (static config; created with defaults)
    2. environment variables           (operator override, one-at-a-time)
    3. built-in defaults               (always present as a floor)

Environment overrides (all optional):
    ORC_OPT_LEVEL       authority_level        (default 0)
    ORC_OPT_MODEL       llm_model              (default "mistral")
    ORC_OPT_HOST        ollama host URL        (default http://127.0.0.1:11434)
    ORC_OPT_COOLDOWN    cooldown_days          (default 7)
    ORC_OPT_BOOTSTRAP   bootstrap_threshold    (default 0.60)
    ORC_OPT_MIN_TRADES  min_trades             (default 50)
    ORC_OPT_MIN_DAYS    min_days               (default 14)

Cooldown:
    A COMPLETE cycle is sticky for `cooldown_days` to prevent thrashing.
    `force=True` bypasses cooldown. FAILED / IDLE states never trigger cooldown.
    A malformed/missing human_ts on prior COMPLETE also bypasses (offline safe).

Audit:
    Every call writes one "started" line to orc/param_lineage.jsonl at entry,
    plus one terminal line on every exit (success, cooldown-skip, busy,
    insufficient_data, llm_unavailable, validator FAIL/NO_CHANGE). State
    persists to orc/optimizer_state.json (atomic write).

    Every full cycle ALSO writes a summary to orc/meta_log.jsonl containing:
      cycle_id, timestamp, summary_trades, summary_window_days, llm_response,
      validation_result, applied_changes, authority_level, status.
"""

import os
import sys
import json
import uuid
import logging
import traceback
from datetime import datetime, timezone

# Paths
_HERE = os.path.dirname(os.path.abspath(__file__))
_ORC = os.path.dirname(_HERE)
_PROJ = os.path.dirname(_ORC)
if _PROJ not in sys.path:
    sys.path.insert(0, _PROJ)

from .state_machine import State, get_state_machine, StateLockError                   # noqa: E402
from .summarizer import build_summary, InsufficientDataError                         # noqa: E402
from .llm_provider import query_llm, LLMUnavailableError                              # noqa: E402
from .validator import validate_candidate, ValidationResult, PASS, FAIL, NO_CHANGE    # noqa: E402
from .applier import apply_or_observe                                                  # noqa: E402


def _get_current_params() -> dict:
    """Load current tunable param values for inclusion in the LLM prompt.

    Python caches imports in sys.modules, so calling import tunables
    repeatedly is essentially free -- no need for a module-level variable."""
    try:
        import tunables
        return tunables.all_params()
    except Exception:
        return {}

__all__ = [
    "run_optimizer_cycle",
    "State",
    "ValidationResult",
    "PASS", "FAIL", "NO_CHANGE",
]

CONFIG_FILE = os.path.join(_ORC, "optimizer_config.json")
STATE_FILE  = os.path.join(_ORC, "optimizer_state.json")
META_LOG    = os.path.join(_ORC, "meta_log.jsonl")
LINEAGE_F   = os.path.join(_ORC, "param_lineage.jsonl")
BACKUP_F    = os.path.join(_PROJ, "params_backup.json")
OPT_LOG     = os.path.join(_ORC, "llm_optimizer.log")

_DEFAULTS = {
    "authority_level":     0,
    "llm_model":           "qwen2.5:7b-q8_0",
    "llm_fallback":        "mistral",
    "bootstrap_threshold": 0.60,
    "min_trades":          50,
    "min_days":            14,
    "cooldown_days":       7,
    "enabled":             False,
}


# ─── helpers ───────────────────────────────────────────────────────────────

def _setup_logging() -> logging.Logger:
    os.makedirs(_ORC, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(OPT_LOG),
            logging.StreamHandler(),
        ],
        force=False,
    )
    return logging.getLogger("llm_optimizer")


def _coerce_int(v, default, lo=0, hi=10_000):
    try:
        x = int(v)
    except Exception:
        return default
    if x < lo or x > hi:
        return default
    return x


def _coerce_float(v, default, lo=0.0, hi=1.0):
    try:
        x = float(v)
    except Exception:
        return default
    if x < lo or x > hi:
        return default
    return x


def _load_file_config() -> dict:
    """Read optimizer_config.json with sane clamps; fall back to defaults
    on any malformation so the cycle stays observable instead of crashing."""
    out = dict(_DEFAULTS)
    if not os.path.exists(CONFIG_FILE):
        return out
    try:
        with open(CONFIG_FILE) as f:
            data = json.load(f) or {}
    except Exception as e:
        logging.getLogger("llm_optimizer.config").warning(
            "optimizer_config.json read failed (%s); using defaults", e)
        return out

    if not isinstance(data, dict):
        return out
    if isinstance(data.get("authority_level"), int) and 0 <= data["authority_level"] <= 3:
        out["authority_level"] = data["authority_level"]
    if isinstance(data.get("llm_model"), str) and data["llm_model"].strip():
        out["llm_model"] = data["llm_model"].strip()
    if isinstance(data.get("llm_fallback"), str) and data["llm_fallback"].strip():
        out["llm_fallback"] = data["llm_fallback"].strip()
    out["bootstrap_threshold"] = _coerce_float(
        data.get("bootstrap_threshold"), _DEFAULTS["bootstrap_threshold"], 0.0, 1.0)
    out["min_trades"] = _coerce_int(
        data.get("min_trades"), _DEFAULTS["min_trades"], 1, 100_000)
    out["min_days"] = _coerce_int(
        data.get("min_days"), _DEFAULTS["min_days"], 1, 3650)
    out["cooldown_days"] = _coerce_int(
        data.get("cooldown_days"), _DEFAULTS["cooldown_days"], 0, 3650)
    return out


def _load_config() -> dict:
    """file -> env override -> defaults (always sane)."""
    cfg = _load_file_config()
    if os.getenv("ORC_OPT_LEVEL"):
        cfg["authority_level"] = _coerce_int(os.getenv("ORC_OPT_LEVEL"),
                                             cfg["authority_level"], 0, 3)
    if os.getenv("ORC_OPT_MODEL"):
        cfg["llm_model"] = os.getenv("ORC_OPT_MODEL").strip()
    if os.getenv("ORC_OPT_COOLDOWN") is not None:
        cfg["cooldown_days"] = _coerce_int(os.getenv("ORC_OPT_COOLDOWN"),
                                           cfg["cooldown_days"], 0, 3650)
    if os.getenv("ORC_OPT_BOOTSTRAP") is not None:
        cfg["bootstrap_threshold"] = _coerce_float(
            os.getenv("ORC_OPT_BOOTSTRAP"), cfg["bootstrap_threshold"], 0.0, 1.0)
    if os.getenv("ORC_OPT_MIN_TRADES") is not None:
        cfg["min_trades"] = _coerce_int(os.getenv("ORC_OPT_MIN_TRADES"),
                                        cfg["min_trades"], 1, 100_000)
    if os.getenv("ORC_OPT_MIN_DAYS") is not None:
        cfg["min_days"] = _coerce_int(os.getenv("ORC_OPT_MIN_DAYS"),
                                      cfg["min_days"], 1, 3650)
    host = os.getenv("ORC_OPT_HOST", "http://127.0.0.1:11434")
    fallback = cfg.get("llm_fallback", "mistral")
    return {
        "authority":           cfg["authority_level"],
        "authority_level":     cfg["authority_level"],
        "model":               cfg["llm_model"],
        "llm_model":           cfg["llm_model"],
        "llm_fallback":        fallback,
        "host":                host,
        "bootstrap_threshold": cfg["bootstrap_threshold"],
        "min_trades":          cfg["min_trades"],
        "min_days":            cfg["min_days"],
        "cooldown_days":       cfg["cooldown_days"],
    }


def _parse_iso(s):
    if not s:
        return None
    try:
        s2 = s.replace("Z", "+00:00") if s.endswith("Z") else s
        return datetime.fromisoformat(s2)
    except Exception:
        return None


def _within_cooldown(sm, cooldown_days: int):
    """Returns (within_cooldown, elapsed_days_or_-1). Only fires on COMPLETE."""
    try:
        full = sm.get_full()
    except Exception:
        return False, -1.0
    if full.get("state") != State.COMPLETE.value:
        return False, -1.0
    last_dt = _parse_iso(full.get("human_ts") or "")
    if last_dt is None:
        return False, -1.0
    elapsed = (datetime.now(timezone.utc) - last_dt).total_seconds() / 86400.0
    return elapsed < float(cooldown_days), elapsed


def _emit_lineage(lineage_path: str, row: dict) -> None:
    """Best-effort append; never raises."""
    os.makedirs(os.path.dirname(lineage_path) or ".", exist_ok=True)
    try:
        with open(lineage_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=str) + "\n")
    except Exception:
        pass


def _emit_meta_log(row: dict) -> None:
    """Append a cycle-level summary to orc/meta_log.jsonl."""
    os.makedirs(os.path.dirname(META_LOG) or ".", exist_ok=True)
    try:
        with open(META_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=str) + "\n")
    except Exception:
        pass


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_optimizer_enabled() -> bool:
    """Check the enabled flag in optimizer_config.json."""
    try:
        cfg = _load_file_config()
        return bool(cfg.get("enabled", False))
    except Exception:
        return False


# ─── public API ────────────────────────────────────────────────────────────

def run_optimizer_cycle(force: bool = False) -> dict:
    """Run one full optimization cycle.

    Returns a JSON-serialisable dict describing what happened. Never raises.
    Pass `force=True` to override the COMPLETE-state cooldown.
    """
    log = _setup_logging()
    cfg = _load_config()
    sm = get_state_machine(STATE_FILE)
    cycle_id = str(uuid.uuid4())

    result = {
        "status":             "FAILED",
        "summary":            None,
        "candidate":          None,
        "validation":         None,
        "applied":            False,
        "fallback_used":      False,
        "fallback_model":     None,
        "ts":                 _now_iso(),
        "cycle_id":           cycle_id,
        "authority":          cfg["authority"],
        "model":              cfg["model"],
        "cooldown_days":      cfg["cooldown_days"],
        "bootstrap_threshold":cfg["bootstrap_threshold"],
        "min_trades":         cfg["min_trades"],
        "min_days":           cfg["min_days"],
        "host":               cfg["host"],
        "cfg_source":         os.path.basename(CONFIG_FILE) if os.path.exists(CONFIG_FILE) else "none",
    }

    # Always start the audit trail with a "started" row.
    _emit_lineage(LINEAGE_F, {
        "ts": _now_iso(), "status": "started", "force": bool(force),
        "cycle_id": cycle_id,
        "authority": cfg["authority"], "model": cfg["model"],
        "config_snapshot": {k: cfg[k] for k in (
            "authority", "model", "llm_fallback", "cooldown_days",
            "bootstrap_threshold", "min_trades", "min_days", "host")}})

    # ── cooldown: only fires on COMPLETE; FAILED / IDLE never block ────────
    if not force:
        within, elapsed = _within_cooldown(sm, cfg["cooldown_days"])
        if within:
            log.info("cooldown: last COMPLETE %.2fd ago, cooldown=%dd; SKIPPED.",
                     elapsed, cfg["cooldown_days"])
            result["status"] = "SKIPPED"
            result["reason"] = (
                f"cooldown: {elapsed:.2f}d since last COMPLETE "
                f"(cooldown_days={cfg['cooldown_days']})"
            )
            _emit_lineage(LINEAGE_F, {
                "ts": _now_iso(), "status": "skipped_cooldown",
                "cycle_id": cycle_id,
                "elapsed_days": round(elapsed, 3),
                "cooldown_days": cfg["cooldown_days"],
                "authority": cfg["authority"]})
            return result

    # Already COMPLETE without force: short-circuit (pre-cooldown path).
    if sm.get_state() == State.COMPLETE and not force:
        log.info("cycle already COMPLETE; pass force=True to re-run.")
        result["status"] = "SKIPPED"
        result["reason"] = "already_complete"
        _emit_lineage(LINEAGE_F, {
            "ts": _now_iso(), "status": "skipped_complete_no_force",
            "cycle_id": cycle_id,
            "authority": cfg["authority"]})
        return result

    try:
        with sm.run_with_lock():
            # ── BUILDING ─────────────────────────────────────────────────
            sm.transition(State.BUILDING)
            log.info("[BUILDING] reading shadow logs and building summary")
            try:
                summary = build_summary(
                    orc_dir=_ORC,
                    min_trades=cfg["min_trades"], min_days=cfg["min_days"],
                )
            except InsufficientDataError as e:
                log.info("insufficient data: %s", e)
                sm.transition(State.FAILED, f"insufficient_data: {e}")
                result["status"] = "SKIPPED"
                result["reason"] = f"insufficient_data: {e}"
                _emit_lineage(LINEAGE_F, {
                    "ts": _now_iso(), "status": "skipped_insufficient_data",
                    "cycle_id": cycle_id,
                    "reason": str(e), "authority": cfg["authority"],
                    "min_trades": cfg["min_trades"],
                    "min_days": cfg["min_days"]})
                _emit_meta_log({
                    "cycle_id": cycle_id,
                    "timestamp": _now_iso(),
                    "input_summary": f"insufficient_data: {e}",
                    "llm_response": None,
                    "validation_result": None,
                    "applied_changes": None,
                    "authority_level": cfg["authority"],
                    "status": "SKIPPED",
                    "reason": str(e),
                })
                return result
            except Exception as e:
                log.error("build_summary failed: %s\n%s", e, traceback.format_exc())
                sm.transition(State.FAILED)
                result["reason"] = f"summarizer:{type(e).__name__}"
                _emit_lineage(LINEAGE_F, {
                    "ts": _now_iso(), "status": "failed_summarizer",
                    "cycle_id": cycle_id,
                    "reason": result["reason"], "authority": cfg["authority"]})
                return result
            result["summary"] = summary
            log.info("[BUILDING] summary built: %d trades, %.1fd span, %d coins",
                     summary.get("trades_total", 0),
                     summary.get("window_days", 0.0),
                     len(summary.get("per_coin", [])))

            # ── QUERYING_LLM ──────────────────────────────────────────
            sm.transition(State.QUERYING_LLM)
            fallback_model = cfg.get("llm_fallback", "mistral")
            log.info("[QUERYING_LLM] querying LLM (%s) [fallback=%s]", cfg["model"], fallback_model)
            llm_response = None
            try:
                current_params = _get_current_params()
                try:
                    candidate = query_llm(
                        summary=summary, model=cfg["model"], host=cfg["host"],
                        log_path=META_LOG, cycle_id=cycle_id,
                        current_params=current_params,
                    )
                except LLMUnavailableError as primary_err:
                    log.warning("[QUERYING_LLM] primary model (%s) failed: %s — retrying with fallback (%s)",
                                cfg["model"], primary_err, fallback_model)
                    _emit_lineage(LINEAGE_F, {
                        "ts": _now_iso(), "status": "fallback_triggered",
                        "cycle_id": cycle_id,
                        "primary_model": cfg["model"],
                        "fallback_model": fallback_model,
                        "primary_error": str(primary_err), "authority": cfg["authority"]})
                    candidate = query_llm(
                        summary=summary, model=fallback_model, host=cfg["host"],
                        log_path=META_LOG, cycle_id=cycle_id,
                        current_params=current_params,
                    )
                    result["fallback_used"] = True
                    result["fallback_model"] = fallback_model
                    result["primary_error"] = str(primary_err)
                    log.info("[QUERYING_LLM] fallback model (%s) responded successfully", fallback_model)
                llm_response = candidate.get("rationale", "")
            except LLMUnavailableError as e:
                log.warning("LLM unavailable (both primary and fallback): %s", e)
                sm.transition(State.FAILED)
                result["reason"] = "llm_unavailable_both"
                _emit_lineage(LINEAGE_F, {
                    "ts": _now_iso(), "status": "failed_llm_unavailable",
                    "cycle_id": cycle_id,
                    "reason": str(e), "authority": cfg["authority"]})
                return result
            except Exception as e:
                log.error("query_llm failed: %s\n%s", e, traceback.format_exc())
                sm.transition(State.FAILED)
                result["reason"] = f"llm:{type(e).__name__}"
                _emit_lineage(LINEAGE_F, {
                    "ts": _now_iso(), "status": "failed_llm_error",
                    "cycle_id": cycle_id,
                    "reason": result["reason"], "authority": cfg["authority"]})
                return result
            result["candidate"] = candidate
            log.info("[QUERYING_LLM] action=%s params=%s",
                     candidate.get("action", "?"),
                     list((candidate or {}).get("params", {}).keys()))

            # ── check action field ──────────────────────────────────────
            if candidate.get("action") == "NO_CHANGE" or not candidate.get("params"):
                log.info("LLM returned NO_CHANGE (%s)", candidate.get("rationale", ""))
                # NO_CHANGE = no-op; do NOT enter COMPLETE cooldown.
                # Patch A: stay IDLE so the daily scheduler can re-attempt
                # on the next cycle without burning a 7-day cooldown.
                sm.transition(State.IDLE)
                result["status"] = "NO_CHANGE"
                result["reason"] = candidate.get("rationale", "llm_no_change")
                _emit_lineage(LINEAGE_F, {
                    "ts": _now_iso(), "status": "no_change_llm",
                    "cycle_id": cycle_id,
                    "reason": result["reason"], "authority": cfg["authority"],
                    "candidate": candidate})
                _emit_meta_log({
                    "cycle_id": cycle_id,
                    "timestamp": _now_iso(),
                    "input_summary": f"{summary.get('trades_total', 0)} trades, {summary.get('window_days', 0):.1f}d",
                    "llm_response": llm_response,
                    "validation_result": None,
                    "applied_changes": None,
                    "authority_level": cfg["authority"],
                    "status": "NO_CHANGE",
                    "reason": "llm_no_change",
                })
                return result

            # ── VALIDATING ───────────────────────────────────────────────
            sm.transition(State.VALIDATING)
            log.info("[VALIDATING] running gates on candidate params")

            try:
                vr = validate_candidate(
                    summary=summary,
                    params_current=None,
                    params_candidate=(candidate or {}).get("params", {}) or {},
                    orc_dir=_ORC,
                    bootstrap_threshold=cfg["bootstrap_threshold"],
                )
            except Exception as e:
                log.error("validate_candidate failed: %s\n%s", e, traceback.format_exc())
                sm.transition(State.FAILED)
                result["reason"] = f"validator:{type(e).__name__}"
                _emit_lineage(LINEAGE_F, {
                    "ts": _now_iso(), "status": "failed_validator",
                    "cycle_id": cycle_id,
                    "reason": result["reason"], "authority": cfg["authority"]})
                return result

            result["validation"] = vr.to_dict()
            log.info("[VALIDATING] result: %s -- %s", vr.status, vr.reason)

            if vr.status == NO_CHANGE:
                # NO_CHANGE = no-op; do NOT enter COMPLETE cooldown. (Patch A)
                sm.transition(State.IDLE)
                result["status"] = "NO_CHANGE"
                result["reason"] = vr.reason or "no_change"
                _emit_lineage(LINEAGE_F, {
                    "ts": _now_iso(), "status": "no_change_validator",
                    "cycle_id": cycle_id,
                    "reason": result["reason"], "authority": cfg["authority"],
                    "validation": vr.to_dict()})
                _emit_meta_log({
                    "cycle_id": cycle_id,
                    "timestamp": _now_iso(),
                    "input_summary": f"{summary.get('trades_total', 0)} trades, {summary.get('window_days', 0):.1f}d",
                    "llm_response": llm_response,
                    "validation_result": vr.to_dict(),
                    "applied_changes": None,
                    "authority_level": cfg["authority"],
                    "status": "NO_CHANGE",
                    "reason": vr.reason,
                })
                return result
            if vr.status == FAIL:
                sm.transition(State.FAILED)
                result["status"] = "FAILED"
                result["reason"] = vr.reason or "validation_failed"
                _emit_lineage(LINEAGE_F, {
                    "ts": _now_iso(), "status": "failed_validation",
                    "cycle_id": cycle_id,
                    "reason": result["reason"], "authority": cfg["authority"],
                    "validation": vr.to_dict()})
                _emit_meta_log({
                    "cycle_id": cycle_id,
                    "timestamp": _now_iso(),
                    "input_summary": f"{summary.get('trades_total', 0)} trades, {summary.get('window_days', 0):.1f}d",
                    "llm_response": llm_response,
                    "validation_result": vr.to_dict(),
                    "applied_changes": None,
                    "authority_level": cfg["authority"],
                    "status": "FAILED",
                    "reason": vr.reason,
                })
                return result

            # ── APPLYING ─────────────────────────────────────────────────
            sm.transition(State.APPLYING)
            log.info("[APPLYING] authority=%d; candidate=%s",
                     cfg["authority"], (candidate or {}).get("params", {}))
            applied = apply_or_observe(
                authority=cfg["authority"],
                params=(candidate or {}).get("params", {}) or {},
                explanation=(candidate or {}).get("rationale", ""),
                validation_result=vr,
                backup_path=BACKUP_F,
                lineage_path=LINEAGE_F,
                reason="optimizer",
            )
            result["applied"] = applied
            sm.transition(State.COMPLETE)
            result["status"] = "COMPLETE"
            result["reason"] = "applied" if applied else (
                "observed_lvl0" if cfg["authority"] < 2 else "applied_no_changes"
            )
            log.info("[APPLYING] done; applied=%s", applied)

            _emit_meta_log({
                "cycle_id": cycle_id,
                "timestamp": _now_iso(),
                "input_summary": f"{summary.get('trades_total', 0)} trades, {summary.get('window_days', 0):.1f}d",
                "llm_response": llm_response,
                "validation_result": vr.to_dict() if hasattr(vr, 'to_dict') else None,
                "applied_changes": (candidate or {}).get("params", {}) if applied else None,
                "authority_level": cfg["authority"],
                "status": result["status"],
                "reason": result["reason"],
            })
            return result
    except StateLockError as e:
        log.warning("could not acquire lock: %s", e)
        result["status"] = "SKIPPED"
        result["reason"] = f"busy: {e}"
        _emit_lineage(LINEAGE_F, {
            "ts": _now_iso(), "status": "skipped_busy",
            "cycle_id": cycle_id,
            "reason": str(e), "authority": cfg["authority"]})
        return result


def main():
    print(json.dumps(run_optimizer_cycle(), indent=2, default=str))


if __name__ == "__main__":
    main()
