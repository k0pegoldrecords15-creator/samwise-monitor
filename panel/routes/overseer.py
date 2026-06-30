"""
Overseer route — /overseer/state reads the overseer_state.json report.

Registered in server.py alongside other blueprints.
"""

import os
import json

from flask import Blueprint, jsonify

overseer_bp = Blueprint('overseer', __name__)

_STATE_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "overseer_state.json")


@overseer_bp.route("/overseer/state")
def overseer_state():
    try:
        if os.path.exists(_STATE_PATH):
            with open(_STATE_PATH, encoding="utf-8") as f:
                data = json.load(f)
            return jsonify(data)
        return jsonify({"status": "starting", "note": "first run pending"})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500
