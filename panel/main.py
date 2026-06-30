#!/usr/bin/env python3
import sys
import os
import socket
import time
import traceback
from datetime import datetime

# ==============================================================================
# BACKGROUND SERVICE LAUNCHER
# Starts Ollama, RL rotator, news pipeline, and Telegram notifier as subprocesses.
# All are non-blocking (Popen). Killed automatically when main.py exits.
# ==============================================================================
import subprocess
import signal
import atexit
import requests
import threading

_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT   = os.path.dirname(_ROOT_DIR)   # SAMWISE_MONITOR/
_bg_procs = []

def _kill_bg():
    for p in _bg_procs:
        try:
            p.terminate()
        except Exception:
            pass

atexit.register(_kill_bg)


def _is_port_open(host, port):
    import socket as _s
    sock = _s.socket(_s.AF_INET, _s.SOCK_STREAM)
    sock.settimeout(1)
    result = sock.connect_ex((host, port)) == 0
    sock.close()
    return result


def _launch(label, cmd, cwd=None):
    """Start a background subprocess. Print PID on success, warn on failure."""
    try:
        kwargs = dict(cwd=cwd or _ROOT_DIR)
        if sys.platform == 'win32':
            kwargs['creationflags'] = subprocess.CREATE_NEW_PROCESS_GROUP
        p = subprocess.Popen(cmd, **kwargs)
        _bg_procs.append(p)
        print('[startup] %s started (PID=%d)' % (label, p.pid))
        return p
    except Exception as e:
        print('[startup] %s FAILED: %s' % (label, e))
        return None


def _start_background_services():
    # 1. Ollama — skip if already serving on :11434
    if _is_port_open('127.0.0.1', 11434):
        print('[startup] Ollama already running on :11434 — skipping')
    else:
        # Windows: use full path to the installed exe (more reliable than PATH).
        # Simply invoking ollama commands can auto-start the server on Windows.
        ollama_exe = r"C:\Users\thugz\AppData\Local\Programs\Ollama\ollama.exe"
        if os.path.exists(ollama_exe):
            print('[startup] Using full Ollama exe path for reliability')
            # Run a no-op list first — on Windows this often triggers the full server start
            try:
                subprocess.Popen([ollama_exe, 'list'], creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
            except Exception:
                pass
            _launch('Ollama', [ollama_exe, 'serve'])
        else:
            _launch('Ollama', ['ollama', 'serve'])

        # More patient wait on Windows (cold start of Ollama can take 30-90s+)
        print('[startup] Waiting for Ollama on 127.0.0.1:11434 ...')
        for _ in range(60):
            if _is_port_open('127.0.0.1', 11434):
                print('[startup] Ollama ready')
                break
            time.sleep(1)
        else:
            print('[startup] WARNING: Ollama not responding after 60s. Try launching the Ollama desktop app manually.')

       # Pre-warm the intended model set so chat + overseer health + tuning are snappy
    # (prevents 10-30s cold loads on first use of mistral/qwen after deepseek residency)
    # Run non-blocking so server startup isn't delayed.
    def _prewarm_models():
        OLLAMA_BASE = "http://127.0.0.1:11434"
        for m in ("llama3.2:1b"):
            try:
                requests.post(
                    f"{OLLAMA_BASE}/api/generate",
                    json={
                        "model": m,
                        "prompt": "warmup",
                        "stream": False,
                        "options": {"num_predict": 1, "num_ctx": 4096}, # Match runtime num_ctx (was 8192, reduced for VRAM + consistency)
                        "keep_alive": "2h",                            # Match OLLAMA_KEEP_ALIVE env + runtime expectations
                    },
                    timeout=25,
                )
                print(f"[startup] prewarmed {m}")
            except Exception:
                print(f"[startup] prewarm skipped/failed for {m}")
    threading.Thread(target=_prewarm_models, daemon=True).start()


    # 2. RL training rotator — DISABLED to reduce CPU (uncomment if needed for training)
    # _launch('RL rotator', [sys.executable, 'training/rotate_train.py'])

    # 3. News pipeline — DISABLED to reduce load (uncomment if needed)
    # _launch('News pipeline', [sys.executable, 'run.py'],
    #         cwd=os.path.join(_ROOT_DIR, 'news_pipeline'))

    # 4. Telegram notifier — DISABLED (uncomment if needed)
    # _launch('Telegram notifier', [sys.executable, 'scripts/telegram_notify.py'])


# Working directory must be project root (avoids panel/ stub shadowing)
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())

# ==============================================================================
# PRE-FLIGHT FILE INTEGRITY CHECK
# Runs before any app imports. Strips null bytes (Windows corruption vector)
# from all .py and .html files, then AST-checks all Python.
# Silent on clean run. Loud on problems. Never crashes boot.
# ==============================================================================
try:
    import glob as _glob, ast as _ast

    _py_files   = _glob.glob("**/*.py", recursive=True)
    _html_files = _glob.glob("templates/*.html")
    _stripped   = []
    _ast_errors = []

    _NULL = bytes([0])  # avoid literal \x00 so this script cannot strip itself
    for _f in _py_files + _html_files:
        try:
            _raw = open(_f, "rb").read()
            if _NULL in _raw:
                open(_f, "wb").write(_raw.replace(_NULL, b""))
                _stripped.append((_f, _raw.count(_NULL)))
        except Exception as _fe:
            print(f"[preflight] WARNING: could not scan {_f}: {_fe}")

    if _stripped:
        print("[preflight] NULL BYTES STRIPPED:")
        for _f, _n in _stripped:
            print(f"  {_f}  ({_n} bytes removed)")
    else:
        print("[preflight] File integrity OK — no null bytes.")

    for _f in _py_files:
        try:
            _ast.parse(open(_f, encoding="utf-8").read())
        except SyntaxError as _se:
            _ast_errors.append((_f, str(_se)))

    if _ast_errors:
        print("[preflight] AST ERRORS — fix before trading:")
        for _f, _err in _ast_errors:
            print(f"  {_f}: {_err}")
    else:
        print(f"[preflight] AST OK — {len(_py_files)} Python files clean.")

except Exception as _pf_err:
    print(f"[preflight] check failed (non-fatal): {_pf_err}")

# ==============================================================================
# SMART AUTOMATIC VERSION INCREMENTOR (Bumps only on file modification)
# ==============================================================================
try:
    import re
    server_file_path = os.path.join("panel", "server.py")
    marker_file_path = ".last_build"
    _watch_files = [
        os.path.join("panel", "server.py"),
        os.path.join("panel", "state.py"),
        os.path.join("panel", "telemetry.py"),
        os.path.join("panel", "routes", "chat.py"),
        os.path.join("panel", "routes", "signals.py"),
    ]

    if os.path.exists(server_file_path):
        current_mod_time = max((os.path.getmtime(f) for f in _watch_files if os.path.exists(f)), default=0.0)
        last_mod_time = 0.0

        if os.path.exists(marker_file_path):
            with open(marker_file_path, "r") as m:
                try:
                    last_mod_time = float(m.read().strip())
                except ValueError:
                    last_mod_time = 0.0

        if current_mod_time > last_mod_time:
            with open(server_file_path, "r", encoding="utf-8") as f:
                content = f.read()

            match = re.search(r'VERSION\s*=\s*"(\d+)\.(\d+)\.(\d+)"', content)
            if match:
                major, minor, patch = match.groups()
                new_patch = int(patch) + 1
                new_version_str = 'VERSION = "' + major + '.' + minor + '.' + str(new_patch) + '"'

                updated_content = re.sub(r'VERSION\s*=\s*"\d+\.\d+\.\d+"', new_version_str, content)

                with open(server_file_path, "w", encoding="utf-8") as f:
                    f.write(updated_content)

                new_mod_time = os.path.getmtime(server_file_path)
                with open(marker_file_path, "w") as m:
                    m.write(str(new_mod_time))

                print("[ORC] Changes detected. Auto-incremented version to " + major + "." + minor + "." + str(new_patch))
        else:
            print("[ORC] No code changes detected. Version tracking remains frozen.")
except Exception as e:
    print("[ORC] Version auto-increment failed (non-fatal): " + str(e))

# ==============================================================================
# Auto-archive shadow_trades.csv on every start -- keeps runs separate.
# Wrapped: this step must NEVER crash boot. A missing/locked CSV is harmless.
_CSV = os.path.join("orc", "shadow_trades.csv")
try:
    if os.path.exists(_CSV) and os.path.getsize(_CSV) > 0:
        _ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        _archive = os.path.join("orc", "shadow_trades_" + _ts + ".csv")
        os.replace(_CSV, _archive)
        print("[ORC] archived previous run -> " + _archive)
except Exception as _e:
    print("[ORC] archive skipped (non-fatal): " + str(_e))

if __name__ == '__main__':
    PORT = 5000
    MAX_RESTARTS = 20

    # Keep Ollama models loaded between calls to avoid cold-start timeouts
    os.environ['OLLAMA_KEEP_ALIVE'] = '2h'
    # Lower context for 8GB VRAM + 16GB RAM to avoid lag/swap (4096 for low load)
    os.environ['OLLAMA_CONTEXT_LENGTH'] = '4096'
    os.environ['OLLAMA_FLASH_ATTENTION'] = '1'  # optimize memory

    _start_background_services()

    # Pre-flight: is port 5000 already taken?
    _probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    if _probe.connect_ex(('127.0.0.1', PORT)) == 0:
        _probe.close()
        print("")
        print("[!] Port " + str(PORT) + " is ALREADY IN USE -- another Samwise instance is running.")
        print("    Close it (or kill the python process) before starting a new one.")
        print("    PowerShell:  Get-Process python | Stop-Process")
        print("")
        sys.exit(1)
    _probe.close()

    _restarts = 0
    while _restarts <= MAX_RESTARTS:
        try:
            from server import app, VERSION
        except Exception:
            from server import app
            VERSION = "?"

        print("=" * 48)
        print(" SAMWISE GAM.ETH  v" + str(VERSION))
        print(" -> http://localhost:" + str(PORT))
        if _restarts > 0:
            print(" [watchdog] restart " + str(_restarts) + "/" + str(MAX_RESTARTS))
        print("=" * 48)

        from waitress import serve
        try:
            serve(app, host='127.0.0.1', port=PORT, threads=8)
            break
        except KeyboardInterrupt:
            print("\n[!] Stopped by user.")
            break
        except Exception as _e:
            _restarts += 1
            _ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            _tb = traceback.format_exc()
            _msg = "[" + _ts + "] [watchdog] crash " + str(_restarts) + ": " + str(_e) + "\n" + _tb
            print(_msg)
            try:
                os.makedirs("logs", exist_ok=True)
                with open(os.path.join("logs", "samwise.log"), "a", encoding="utf-8") as _lf:
                    _lf.write(_msg + "\n")
            except Exception:
                pass
            if _restarts >= MAX_RESTARTS:
                print("[watchdog] MAX_RESTARTS reached. Giving up.")
                break
            import time as _time
            _time.sleep(3)
