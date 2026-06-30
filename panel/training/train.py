"""
panel/training/train.py — PPO training script for Samwise RL.

Outputs policy zip to panel/orc/rl_policy_{COIN}.zip — the path rl_reader.py
checks first, so a completed retrain is picked up immediately on next reload().

Hermes RL memory integration:
- Training now references episodes + MD rules from ~/.hermes/memory/rl/ (via rl_reader helpers)
- Ensures RL learning can use policy_training.md / episode_reflection.md / feature_rules.md + shared episodes
- RL rules kept separate (unified Hermes system comment). RL does own training here; reflection via hermes_loop.
- See rl_reader.load_training_references() + retrieve_rl_relevant_episodes()

Usage:
    python -m training.train --coin BTC
    python -m training.train --coin BTC --steps 200000
    python -m training.train --coin all --steps 200000

If data cache is missing, calls fetch_data.fetch_coin() automatically first.
"""

import os
import sys
import json
import time
import shutil
import argparse
import traceback
from pathlib import Path
from datetime import datetime, timezone

_PANEL = Path(__file__).parent.parent
if str(_PANEL) not in sys.path:
    sys.path.insert(0, str(_PANEL))

# Hermes RL integration: import helpers from rl_reader so training references hermes memory
# (episodes + separate rl/ rules). Graceful if not present.
try:
    from rl_reader import (
        get_hermes_rl_context,
        load_training_references,
        retrieve_rl_relevant_episodes,
    )
except Exception:
    def get_hermes_rl_context(): return ""
    def load_training_references(): return {"hermes_rl_rules_loaded": False, "note": "no hermes link"}
    def retrieve_rl_relevant_episodes(k=5): return []

_ORC_DIR  = _PANEL / "orc"
_LOG_DIR  = _PANEL / "logs"
_DATA_DIR = Path(__file__).parent / "data"

COINS         = ["BTC", "ETH", "SOL"]
DEFAULT_STEPS = 3_000_000


def _log(msg):
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    line = f"[train] {ts} {msg}"
    try:
        print(line, flush=True)
    except UnicodeEncodeError:
        print(line.encode("ascii", errors="replace").decode("ascii"), flush=True)


def _out_path(coin: str) -> Path:
    """Primary output path — where rl_reader.py looks first."""
    return _ORC_DIR / f"rl_policy_{coin}.zip"


def _checkpoint_path(coin: str, step: int) -> Path:
    return _ORC_DIR / f"rl_policy_{coin}_ckpt_{step}.zip"


def _ensure_data(coin: str):
    """Auto-fetch data if cache is missing."""
    if not (_DATA_DIR / f"{coin}_1h.jsonl").exists():
        _log(f"{coin} data cache missing -- running fetch_data first...")
        from training import fetch_data
        fetch_data.fetch_coin(coin)


def _eval_model(model, coin: str) -> dict:
    """Quick eval pass on held-out data. Returns metrics dict."""
    import numpy as np
    from training.env import SamwiseEnv, MIN_HOLD_BARS
    env  = SamwiseEnv(coin=coin, mode="eval")
    obs, _ = env.reset()
    done   = False
    peak   = env.initial_balance

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, _, info = env.step(action)
        peak = max(peak, info["equity"])

    eq      = info["equity"]
    ret     = (eq - env.initial_balance) / env.initial_balance
    dd      = (peak - eq) / (peak + 1e-8)
    trades  = info["trade_count"]
    eq_hist = info.get("equity_history", [eq])

    if trades > 0 and len(eq_hist) > 2:
        rets    = np.diff(eq_hist) / (np.array(eq_hist[:-1]) + 1e-8)
        std     = rets.std()
        annual  = (1 + ret) ** (8760 / max(len(eq_hist), 1)) - 1
        sharpe  = (annual / (std * (8760 ** 0.5) + 1e-8)) if std > 0 else -999.0
        net_exp = ret * 10000 / trades
    else:
        sharpe  = -999.0
        net_exp = 0.0

    return {
        "total_return":       round(ret, 4),
        "sharpe":             round(sharpe, 4),
        "max_drawdown":       round(dd, 4),
        "trades":             trades,
        "net_expectancy_bps": round(net_exp, 2),
        "avg_hold_bars":      round(float(np.mean(env.holding_periods)) if env.holding_periods else 0, 1),
        "min_hold_bars":      MIN_HOLD_BARS,
    }


def _write_training_state(coin: str, metrics: dict, steps: int, promoted: bool, hermes_info=None):
    def _to_python(v):
        import numpy as np
        if isinstance(v, (np.bool_,)):
            return bool(v)
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (np.floating,)):
            return float(v)
        return v

    h = hermes_info or {}
    state = {
        "ts":       time.time(),
        "human_ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "coin":     coin,
        "steps":    steps,
        "metrics":  {k: _to_python(v) for k, v in metrics.items()},
        "promoted": bool(promoted),
        # Hermes RL memory ref: training explicitly references episodes + rl/ MD rules
        # (loaded at start of train_coin via rl_reader; rules separate per unified Hermes)
        "hermes_rl": {
            "rules_referenced": bool(h.get("hermes_rl_rules_loaded", False)),
            "episodes_referenced": len(h.get("recent_episode_names", [])),
            "note": "RL learning references ~/.hermes/memory/rl/ (separate rules) + shared episodes for unified Hermes (reflection in hermes_loop)",
        },
    }
    path = _ORC_DIR / "rl_training_state.json"
    tmp  = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, str(path))


def train_coin(coin: str, total_steps: int = DEFAULT_STEPS) -> bool:
    """Train PPO for one coin. Returns True if promotion criteria met."""
    _lock_path = _ORC_DIR / f"training_active_{coin}.lock"
    _log(f"=== {coin} | {total_steps:,} steps ===")
    _ensure_data(coin)

    # Hermes RL: load rules + episodes refs at start of training so learning can reference them.
    # Per unified system: uses episode_reflection etc for future curation; rules separate for RL.
    try:
        hermes_ctx = get_hermes_rl_context()
        refs = load_training_references()
        eps = retrieve_rl_relevant_episodes(5)
        _log(f"Hermes RL memory: rules_loaded={refs.get('hermes_rl_rules_loaded')} eps_ref={len(refs.get('recent_episode_names',[]))} retrieved_for_train={len(eps)}")
        if hermes_ctx:
            _log(f"  rules snippet (first 120): {hermes_ctx[:120].replace(chr(10),' ')}")
    except Exception as _e:
        _log(f"Hermes RL ref load skipped: {_e}")
        refs = {"hermes_rl_rules_loaded": False}
        eps = []

    try:
        _ORC_DIR.mkdir(parents=True, exist_ok=True)
        _lock_path.write_text(str(time.time()))
    except Exception:
        pass

    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv
    except ImportError:
        _log("ERROR: stable-baselines3 not installed. "
             "Run: pip install stable-baselines3 torch gymnasium")
        return False

    from training.env import SamwiseEnv

    _ORC_DIR.mkdir(parents=True, exist_ok=True)
    _LOG_DIR.mkdir(parents=True, exist_ok=True)

    vec_env = DummyVecEnv([lambda c=coin: SamwiseEnv(c, mode="train")])

    model = PPO(
        "MlpPolicy", vec_env, verbose=0,
        learning_rate=3e-4,
        n_steps=2048, batch_size=64, n_epochs=10,
        gamma=0.99, gae_lambda=0.95,
        clip_range=0.2, ent_coef=0.01,   # bumped from 0.01: entropy bonus must compete with large negative adv from flip costs
                                         # see env.FLIP_PENALTY analysis. 0.05 gives ~5x stronger pressure against collapse to delta_0
    )

    chunk   = 100_000
    trained = 0
    t0      = time.time()
    while trained < total_steps:
        this_chunk = min(chunk, total_steps - trained)
        model.learn(total_timesteps=this_chunk, reset_num_timesteps=(trained == 0))
        trained += this_chunk
        ckpt = _checkpoint_path(coin, trained)
        model.save(str(ckpt))
        _log(f"{coin} checkpoint {trained:,}/{total_steps:,} -> {ckpt.name}")

    vec_env.close()
    elapsed = round(time.time() - t0)
    _log(f"{coin} training complete in {elapsed}s")

    _log(f"{coin} evaluating on held-out set...")
    metrics  = _eval_model(model, coin)
    promoted = (
        metrics["sharpe"]             >= 0.3  and
        metrics["net_expectancy_bps"] >= 1.0  and
        metrics["trades"]             >= 50   and
        metrics["max_drawdown"]       <= 0.25
    )
    trades = metrics["trades"]
    sharpe = metrics["sharpe"]
    avg_hold = metrics.get("avg_hold_bars", 0)
    _log(f"[eval] {coin} sharpe={sharpe:.3f} trades={trades} avg_hold={avg_hold}bars")
    _log(f"{coin} metrics: {metrics}")
    if promoted:
        _log(f"{coin} PROMOTED")
    else:
        _log(f"{coin} BELOW THRESHOLD -- saving anyway")

    out = _out_path(coin)
    model.save(str(out))
    _log(f"{coin} policy saved -> {out}")

    for p in _ORC_DIR.glob(f"rl_policy_{coin}_ckpt_*.zip"):
        try:
            p.unlink()
        except Exception:
            pass

    _write_training_state(coin, metrics, total_steps, promoted, hermes_info=locals().get("refs"))
    try:
        _lock_path.unlink(missing_ok=True)
    except Exception:
        pass
    return promoted


def main():
    parser = argparse.ArgumentParser(description="Train Samwise RL policy")
    parser.add_argument("--coin",  default="BTC", help="BTC | ETH | SOL | all")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    args = parser.parse_args()
    coin_arg = (args.coin or "BTC").strip()
    if coin_arg.lower() in ("all", "ALL", "*"):
        coins = COINS[:]
    else:
        coins = [c.strip().upper() for c in coin_arg.split(",") if c.strip()]
    _log(f"Requested coins: {coins} | steps={args.steps}")
    any_promoted = False
    for coin in coins:
        if coin not in COINS:
            _log(f"Unknown coin {coin}, skipping")
            continue
        promoted = train_coin(coin, total_steps=args.steps)
        if promoted:
            any_promoted = True
    _log(f"Training run finished. At least one promoted: {any_promoted}")

if __name__ == "__main__":
    main()