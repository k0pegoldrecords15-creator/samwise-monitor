"""Wrapper: strips Hermes from env, then runs train.py.
Saves output to panel/logs/retrain_btc_TIMESTAMP.log.
"""
import sys, os, subprocess, datetime

PANEL = r"C:\Users\thugz\Desktop\SAMWISE_MONITOR\panel"
TRAIN = os.path.join(PANEL, "training", "train.py")
TS = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
LOGFILE = os.path.join(PANEL, "logs", f"retrain_btc_{TS}.log")

# Build CLEAN environment — strip Hermes from PYTHONPATH + PATH
clean_env = os.environ.copy()
clean_env["PYTHONPATH"] = ""
clean_env.pop("PYTHONHOME", None)
# Clean PATH
clean_env["PATH"] = os.pathsep.join([
    p for p in clean_env.get("PATH", "").split(os.pathsep)
    if "hermes" not in p.lower() and ".hermes" not in p.lower()
])

os.chdir(PANEL)
print(f"Starting BTC retrain → {LOGFILE}")

with open(LOGFILE, "w") as log:
    result = subprocess.run(
        [sys.executable, TRAIN, "--coin", "BTC"],
        cwd=PANEL,
        env=clean_env,
        stdout=log,
        stderr=subprocess.STDOUT,
        timeout=7200,
    )

print(f"EXIT: {result.returncode} | LOG: {LOGFILE}")
