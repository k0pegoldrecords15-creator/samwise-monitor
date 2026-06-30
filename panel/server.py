#!/usr/bin/env python3
VERSION = "1.11.0"   # flask-caching + waitress migration
import os
import sys
import json
import time
from datetime import datetime, timedelta, timezone
from dotenv import load_dotenv
import threading

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))   # parent (for parent/.env, parent/signals/samwise_advisor)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))                          # panel/ last - this dir's cache.py wins
# Load .env from project root regardless of launch directory
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
load_dotenv(os.path.join(_ROOT, '.env'))

from flask import Flask, render_template, request, redirect

static_folder = os.path.join(os.path.dirname(__file__), 'static')
app = Flask(__name__, static_folder=static_folder, static_url_path='/static', template_folder=os.path.join(os.path.dirname(__file__), 'templates'))
app.config['TEMPLATES_AUTO_RELOAD'] = True

# Import shared state module — loads signal helpers, _advise, audit etc.
from state import cache
from state import (
    _advise, _append_audit, _htf_bias,
    signal_state, session_liq_average, price_history,
    get_cvd_signal, compute_mtf_signal,
    detect_edge_fade, generate_narrative,
    update_signal_state, calculate_momentum,
    generate_timing_verdict, get_size_tier,
    calculate_break_even, compute_conviction,
)

# -------------------------------------------------------------------
# CACHE INIT — flask-caching with in-process backend
# -------------------------------------------------------------------
cache.init_app(app, config={'CACHE_TYPE': 'SimpleCache'})

# -------------------------------------------------------------------
# AFTER REQUEST
# -------------------------------------------------------------------
@app.after_request
def _tel_finish(resp):
    from telemetry import telemetry as _tel
    ep = request.endpoint or 'unknown'
    _tel.route_request(ep)
    if resp.status_code >= 400:
        _tel.route_error(ep)
    # No-cache headers
    resp.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    resp.headers['Pragma'] = 'no-cache'
    resp.headers['Expires'] = '0'
    return resp

# -------------------------------------------------------------------
# ROUTES
# -------------------------------------------------------------------
@app.route('/')
def index():
    return render_template('index.html', version=VERSION)

@app.route('/dev')
def index_dev():
    return render_template('_mock.html', version=VERSION)

@app.route('/dev/mock')
def dev_mock():
    return redirect('/dev')

@app.route('/dev/v2')
def dev_v2():
    # v2 archived — flat baseline with all 5 pro indicators
    return render_template('_mock_v2.html', version=VERSION)

@app.route('/dev/v3')
def dev_v3():
    # v3 archived — animations + scanlines polish
    return render_template('_mock_v3_archive.html', version=VERSION)

@app.route('/dev/compare')
def dev_compare():
    # Side-by-side: v2 / v3 / v4 in iframes
    return render_template('_compare.html', version=VERSION)

# -------------------------------------------------------------------
# LLM OPTIMIZER SCHEDULER
# -------------------------------------------------------------------
_OPTIMIZER_CONFIG = os.path.join(os.path.dirname(__file__), "orc", "optimizer_config.json")
_OPTIMIZER_SCHEDULER_RUNNING = False

def _run_optimizer_scheduled():
    """Background scheduler: runs optimizer daily at 02:00 UTC if enabled."""
    global _OPTIMIZER_SCHEDULER_RUNNING
    while True:
        now = datetime.now(timezone.utc)
        target = now.replace(hour=2, minute=0, second=0, microsecond=0)
        if now >= target:
            target = target + timedelta(days=1)
        sleep_seconds = (target - now).total_seconds()
        time.sleep(sleep_seconds)
        try:
            with open(_OPTIMIZER_CONFIG) as f:
                cfg = json.load(f)
            if not cfg.get("enabled", False):
                continue
        except Exception:
            continue
        try:
            from orc.llm_optimizer import run_optimizer_cycle
            run_optimizer_cycle()
        except Exception:
            pass

# Start scheduler daemon thread
_opt_thread = threading.Thread(target=_run_optimizer_scheduled, daemon=True)
_opt_thread.start()
_OPTIMIZER_SCHEDULER_RUNNING = True

# Opportunistic trade-volume trigger (Patch B)
try:
    from orc.llm_optimizer.trade_trigger import start as _opt_trade_trigger_start
    _opt_trade_trigger_thread = _opt_trade_trigger_start()
except Exception as _trig_e:
    print(f"[ORC] trade trigger not started: {_trig_e}")

# Overseer — background AI health monitor
try:
    from overseer import start as _start_overseer
    _overseer_thread = _start_overseer()
    print(f"[overseer] background thread started (PID={_overseer_thread.ident})")
except Exception as _ov_e:
    print(f"[overseer] failed to start: {_ov_e}")

# -------------------------------------------------------------------
# BLUEPRINT REGISTRATION — extracted route modules
# -------------------------------------------------------------------
from routes.market import market_bp
from routes.chat import chat_bp
from routes.settings import settings_bp
from routes.meta import meta_bp
from routes.signals import signals_bp
from routes.overseer import overseer_bp

app.register_blueprint(market_bp)
app.register_blueprint(chat_bp)
app.register_blueprint(settings_bp)
app.register_blueprint(meta_bp)
app.register_blueprint(signals_bp)
# --- Activate DeepSeek R1 for verification backend (2026-06-29) ---
try:
    from verify.runner import set_ollama_deepseek_backend
    set_ollama_deepseek_backend()
    print('[R1] DeepSeek R1 verification backend activated')
except Exception as _r1e:
    print(f'[R1] Could not activate R1 backend: {_r1e} — falling back to stub')

app.register_blueprint(overseer_bp)