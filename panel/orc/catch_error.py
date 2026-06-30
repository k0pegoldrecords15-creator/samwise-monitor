"""Catch the exact traceback for the /shadow/state error."""
import sys, os, json, traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Load Flask app
from server import app

# Inject a wrapper that captures the traceback
import routes.signals as rs
import flask

_original = rs.shadow_state

def _wrapped():
    try:
        return _original()
    except Exception as e:
        tb = traceback.format_exc()
        print(f"UNCAUGHT ERROR: {e}")
        print(tb)
        return flask.jsonify({"error": str(e), "traceback": tb}), 200

rs.shadow_state = _wrapped

with app.test_client() as client:
    resp = client.get('/shadow/state')
    data = json.loads(resp.data)
    if data.get("error") or data.get("traceback"):
        print("=== ERROR ===")
        print("Error:", data.get("error"))
        print("Traceback:", data.get("traceback"))
    elif data.get("equity"):
        print(f"SUCCESS! equity={data['equity']}, session_closed={data.get('session_closed')}")
        rs_ = data.get('rl_shadow', {})
        print(f"rl_equity={rs_.get('equity')}")
    else:
        print("Unknown response:", json.dumps(data, indent=2)[:2000])
