"""LLM Optimizer meta routes — trigger, status, history, revert, enable, cache-stats.

Extracted from server.py for safer surgical editing.
Uses lazy imports from orc.llm_optimizer to avoid circular dependencies.
Reads _OPTIMIZER_SCHEDULER_RUNNING from server module inside route functions.
"""

import os
import json
from datetime import datetime, timezone

from flask import Blueprint, jsonify, request

from state import get_cache_stats
from telemetry import telemetry

meta_bp = Blueprint('meta', __name__)


# =============================================================================
# /meta/optimize  — force-run an optimizer cycle
# =============================================================================
@meta_bp.route("/meta/optimize", methods=["POST"])
def meta_trigger_optimizer():
    from orc.llm_optimizer import run_optimizer_cycle
    result = run_optimizer_cycle(force=True)
    telemetry.count("orc", "cycles")
    return jsonify(result)


# =============================================================================
# /meta/status  — optimizer state, last run, last recommendation
# =============================================================================
@meta_bp.route("/meta/status")
def meta_optimizer_status():
    import server as _srv
    from orc.llm_optimizer import STATE_FILE as state_path, META_LOG as meta_log_path
    state = {}
    try:
        with open(state_path) as f:
            state = json.load(f)
    except Exception:
        pass
    last = {}
    try:
        with open(meta_log_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    last = json.loads(line)
    except Exception:
        pass
    return jsonify({
        "scheduler_running": getattr(_srv, '_OPTIMIZER_SCHEDULER_RUNNING', False),
        "state": state,
        "last_cycle": last,
    })


# =============================================================================
# /meta/history  — last N entries from meta_log.jsonl
# =============================================================================
@meta_bp.route("/meta/history")
def meta_optimizer_history():
    from orc.llm_optimizer import META_LOG as meta_log_path
    n = request.args.get("n", 20, type=int)
    n = max(1, min(n, 200))
    entries = []
    try:
        with open(meta_log_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    entries.append(json.loads(line))
    except Exception:
        pass
    return jsonify({"total": len(entries), "entries": entries[-n:]})


# =============================================================================
# /meta/revert  — revert params.json to last applied lineage entry
# =============================================================================
@meta_bp.route("/meta/revert", methods=["POST"])
def meta_revert():
    if request.remote_addr not in ('127.0.0.1', '::1'):
        return jsonify({"ok": False, "error": "localhost only"}), 403
    from orc.llm_optimizer import STATE_FILE, LINEAGE_F
    proj_root = os.path.dirname(os.path.dirname(STATE_FILE))
    params_path = os.path.join(proj_root, "params.json")
    try:
        with open(LINEAGE_F) as f:
            rows = [json.loads(l) for l in f if l.strip()]
    except Exception as e:
        return jsonify({"ok": False, "error": f"lineage read: {e}"}), 500
    applied = [r for r in reversed(rows)
               if r.get("status") == "applied"
               or r.get("status") == "manual_update"
               or r.get("applied") is True]
    if not applied:
        return jsonify({"ok": False, "error": "no applied lineage entry"}), 404
    row = applied[0]
    old = row.get("old_values") or row.get("params") or {}
    if not old:
        return jsonify({"ok": False, "error": "applied row has no old_values"}), 409
    try:
        with open(params_path) as f:
            cur = json.load(f) or {}
        for k, v in old.items():
            cur[k] = v
        tmp = params_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(cur, f, indent=2)
        os.replace(tmp, params_path)
    except Exception as e:
        return jsonify({"ok": False, "error": f"rewrite failed: {e}"}), 500
    lock_path = STATE_FILE + ".lock"
    try:
        if os.path.exists(lock_path):
            os.unlink(lock_path)
    except Exception:
        pass
    try:
        with open(LINEAGE_F, "a") as f:
            f.write(json.dumps({
                "ts": datetime.now(timezone.utc).isoformat(),
                "status": "manual_revert", "applied": False,
                "old_values": cur, "new_values": old,
                "source": "server.meta_revert",
                "rationale_reverted": row.get("rationale", ""),
            }, default=str) + "\n")
    except Exception:
        pass
    return jsonify({
        "ok": True,
        "reverted_to": old,
        "lineage_ts": row.get("ts"),
        "rationale_reverted": row.get("rationale", ""),
    })


# =============================================================================
# /meta/hermes/crons  — live list of registered Hermes-Agent-* scheduled tasks
# (so they "appear" inside the desktop app / chat context)
# =============================================================================
@meta_bp.route("/meta/hermes/crons")
def meta_hermes_crons():
    import subprocess
    import json as _json
    try:
        # Query via PowerShell for full info (works on Windows)
        ps = '''
$tasks = Get-ScheduledTask | Where-Object { $_.TaskName -like "Hermes-Agent-*" }
$result = @()
foreach ($t in $tasks) {
    $info = Get-ScheduledTaskInfo -TaskName $t.TaskName
    $action = ($t.Actions | Select-Object -First 1)
    $result += [pscustomobject]@{
        name = $t.TaskName
        state = $t.State.ToString()
        last_run = if ($info.LastRunTime) { $info.LastRunTime.ToString("o") } else { $null }
        next_run = if ($info.NextRunTime) { $info.NextRunTime.ToString("o") } else { $null }
        last_result = $info.LastTaskResult
        execute = $action.Execute
        arguments = $action.Arguments
    }
}
$result | ConvertTo-Json -Depth 4 -Compress
'''
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", ps],
            text=True,
            timeout=20,
            stderr=subprocess.DEVNULL
        ).strip()
        crons = _json.loads(out) if out else []
        if isinstance(crons, dict):
            crons = [crons]
        return jsonify({"ok": True, "count": len(crons), "crons": crons})
    except Exception as e:
        return jsonify({"ok": False, "count": 0, "crons": [], "error": str(e)}), 500


# =============================================================================
# /meta/enable  — toggle optimizer `enabled` flag in config
# =============================================================================
@meta_bp.route("/meta/enable", methods=["POST"])
def meta_enable():
    if request.remote_addr not in ('127.0.0.1', '::1'):
        return jsonify({"ok": False, "error": "localhost only"}), 403
    from orc.llm_optimizer import CONFIG_FILE
    body = request.get_json(silent=True) or {}
    want = body.get("enabled")
    if not isinstance(want, bool):
        return jsonify({"ok": False, "error": "body.enabled must be bool"}), 400
    try:
        with open(CONFIG_FILE) as f:
            cfg = json.load(f) or {}
        cfg["enabled"] = bool(want)
        tmp = CONFIG_FILE + ".tmp"
        with open(tmp, "w") as f:
            json.dump(cfg, f, indent=2)
        os.replace(tmp, CONFIG_FILE)
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500
    return jsonify({"ok": True, "enabled": bool(want)})


# =============================================================================
# /cache-stats  — hit/miss/set counters for the Flask-Caching layer
# =============================================================================
@meta_bp.route("/cache-stats")
def cache_stats():
    return jsonify(get_cache_stats())


# =============================================================================
# /telemetry  — consolidated system health snapshot
# =============================================================================
@meta_bp.route("/telemetry")
def full_telemetry():
    snap = telemetry.snapshot()
    try:
        from signals.oi_signal import _snapshot as _oi_snap
        import time
        now = time.time()
        oi_ages = {}
        for coin, data in _oi_snap.items():
            oi_ages[coin] = round(now - data.get("ts", 0), 1)
        snap["oi_signal_age_seconds"] = oi_ages
    except Exception:
        snap["oi_signal_age_seconds"] = "unavailable"
    return jsonify(snap)
