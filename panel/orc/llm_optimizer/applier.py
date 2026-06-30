"""applier.py -- apply or merely observe a validated candidate parameter set.

Authority ladder (env ORC_OPT_LEVEL):
    0  observe only  (DEFAULT)  -- log recommendation, never touch params
    1  notify only              -- same as 0 (Phase 2 may add a toast)
    >=2 apply                   -- backup -> tunables.update() -> lineage

Every cycle APPENDS one JSON line to orc/param_lineage.jsonl describing:
    ts, authority, status (observed|notified|applied|apply_failed),
    params, rationale, validation_summary, error, source.

Backup file lives at <project_root>/params_backup.json and is overwritten
in place each successful apply. Restore-from-backup is best-effort: only
triggers if the current params.json is unparseable.
"""

from __future__ import annotations

import os
import sys
import json
import shutil
import logging
from datetime import datetime, timezone

LOG = logging.getLogger("llm_optimizer.applier")

LVL_OBSERVE = 0
LVL_NOTIFY  = 1
LVL_APPLY   = 2

_PARAMS_FILE = "params.json"


def apply_or_observe(authority: int, params: dict, explanation: str,
                     validation_result, backup_path: str, lineage_path: str,
                     reason: str = "optimizer") -> bool:
    """Returns True iff tunables.update() was actually called.

    Always appends one lineage row (observed/notified/applied/apply_failed).
    """
    applied = False
    status  = "observed"
    err: str | None = None

    # Capture old values before any mutation.
    old_values = _read_current_params_backup(backup_path)

    if authority >= LVL_APPLY and params:
        try:
            _ensure_backup(backup_path)
            import tunables  # late import keeps applier importable even if
                              # tunables.py is missing in a stripped-down env
            tunables.update(params)
            status = "applied"
            applied = True
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            status = "apply_failed"
            LOG.exception("tunables.update failed; will attempt restore-from-backup")
            _maybe_restore_backup(backup_path)
    elif authority >= LVL_NOTIFY and params:
        status = "notified"
    else:
        status = "observed"

    new_values = params or {}
    _append_lineage(lineage_path, {
        "ts":         _iso_now(),
        "authority":  int(authority),
        "status":     status,
        "applied":    applied,
        "old_values": old_values,
        "new_values": new_values,
        "params":     new_values,
        "rationale":  explanation or "",
        "reason":     reason,
        "validation": validation_result.to_dict() if hasattr(validation_result, "to_dict") else None,
        "validation_scores": validation_result.to_dict() if hasattr(validation_result, "to_dict") else None,
        "error":      err,
        "source":     "llm_optimizer.run_optimizer_cycle",
    })
    LOG.info("applier: status=%s applied=%s params=%s", status, applied, list(new_values.keys()))
    return applied


def append_manual_lineage(lineage_path: str, old_values: dict, new_values: dict,
                          reason: str = "manual") -> None:
    """Append a manual param-change row to param_lineage.jsonl.
    Called by the server when a user updates params via the dashboard.
    """
    changed = {k: new_values[k] for k in new_values if k in old_values and new_values[k] != old_values[k]}
    if not changed:
        return
    _append_lineage(lineage_path, {
        "ts":         _iso_now(),
        "authority":  0,
        "status":     "manual_update",
        "applied":    True,
        "old_values": {k: old_values.get(k) for k in changed},
        "new_values": changed,
        "params":     changed,
        "rationale":  "manual dashboard update",
        "reason":     reason,
        "validation": None,
        "validation_scores": None,
        "error":      None,
        "source":     "server.api_update_tunables",
    })


# ─── helpers ───────────────────────────────────────────────────────────────

def _proj_root_from_backup(backup_path: str) -> str:
    # backup_path = <proj_root>/params_backup.json
    return os.path.dirname(os.path.abspath(backup_path))


def _read_current_params_backup(backup_path: str) -> dict:
    """Read current params.json to capture pre-apply values."""
    params_json = os.path.join(_proj_root_from_backup(backup_path), _PARAMS_FILE)
    try:
        with open(params_json) as f:
            return json.load(f) or {}
    except Exception:
        return {}


def _ensure_backup(backup_path: str) -> None:
    params_json = os.path.join(_proj_root_from_backup(backup_path), _PARAMS_FILE)
    if not os.path.exists(params_json):
        return
    try:
        os.makedirs(os.path.dirname(backup_path) or ".", exist_ok=True)
        shutil.copy2(params_json, backup_path)
        LOG.info("backup written: %s", backup_path)
    except Exception as e:
        LOG.warning("backup write failed (%s): %s", backup_path, e)


def _maybe_restore_backup(backup_path: str) -> None:
    """Restore params.json from backup ONLY if the current copy is unparseable."""
    if not os.path.exists(backup_path):
        return
    proj_root = _proj_root_from_backup(backup_path)
    current = os.path.join(proj_root, _PARAMS_FILE)
    try:
        with open(current) as f:
            json.load(f)
        return   # current file is valid; leave it alone
    except Exception:
        try:
            shutil.copy2(backup_path, current)
            LOG.warning("restored params.json from backup (previous file was corrupt)")
        except Exception as e:
            LOG.error("could not restore params.json from backup: %s", e)


def _append_lineage(path: str, row: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=str) + "\n")
    except Exception as e:
        LOG.warning("could not append lineage to %s: %s", path, e)


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()
