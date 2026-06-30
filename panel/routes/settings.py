"""Settings, params, and session routes.

Extracted from server.py for safer surgical editing.
Uses lazy imports to avoid circular dependencies.
"""

import os
import json
from datetime import datetime, timezone

from flask import Blueprint, jsonify, request

settings_bp = Blueprint('settings', __name__)


# =============================================================================
# /api/settings  — app settings GET/POST
# =============================================================================
@settings_bp.route('/api/settings', methods=['GET', 'POST'])
def api_settings():
    import db as _db_mod
    if request.method == 'POST':
        data = request.get_json(silent=True) or {}
        _db_mod.save_settings_tx(data)
        return jsonify({'status': 'ok', 'saved': list(data.keys())})
    return jsonify(_db_mod.get_all_settings())


# =============================================================================
# /params  — live trading params GET/POST
# =============================================================================
@settings_bp.route('/params', methods=['GET', 'POST'])
def params_route():
    import tunables
    if request.method == 'POST':
        data = request.get_json(silent=True) or {}
        return jsonify(tunables.update(data))
    return jsonify(tunables.all_params())


# =============================================================================
# /api/update_tunables  — receive live tunables from frontend
# =============================================================================
@settings_bp.route('/api/update_tunables', methods=['POST'])
def api_update_tunables():
    import tunables
    try:
        data = request.get_json()
        if not data:
            return jsonify({"status": "error", "message": "Missing payload"}), 400
        sanitized_data = {}
        for key, value in data.items():
            if value is not None and value != "":
                sanitized_data[key] = float(value)
        tunables.update(sanitized_data)
        try:
            from orc.llm_optimizer.applier import append_manual_lineage
            lin_path = os.path.join(os.path.dirname(__file__), "..", "orc", "param_lineage.jsonl")
            append_manual_lineage(lin_path, {}, sanitized_data, reason="manual")
        except Exception:
            pass
        return jsonify({"status": "success", "message": "Parameters updated live."}), 200
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


# =============================================================================
# /refresh  — no-op refresh status
# =============================================================================
@settings_bp.route('/refresh')
def refresh():
    return {"status": "refreshing"}


# =============================================================================
# /session  — get session log
# =============================================================================
@settings_bp.route('/session')
def get_session():
    from logger import get_session_log
    return jsonify(get_session_log())


# =============================================================================
# /session/start  — start copilot session
# =============================================================================
@settings_bp.route('/session/start', methods=['POST'])
def session_start():
    import state_io
    try:
        state_io.update_section("copilot", {"session_active": True})
    except Exception as e:
        print(f"[session] start state write failed: {e}")
    return jsonify({"status": "started", "timestamp": datetime.now(timezone.utc).isoformat()})


# =============================================================================
# /session/end  — end copilot session
# =============================================================================
@settings_bp.route('/session/end', methods=['POST'])
def session_end():
    import state_io
    try:
        state_io.update_section("copilot", {"session_active": False})
    except Exception as e:
        print(f"[session] end state write failed: {e}")
    return jsonify({"status": "ended", "timestamp": datetime.now(timezone.utc).isoformat()})
