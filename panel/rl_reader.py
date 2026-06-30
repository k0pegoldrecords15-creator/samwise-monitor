"""
rl_reader.py -- read-only inference wrapper for the HERMES RL policy (PPO / Stable-Baselines3).

Gives Samwise an INDEPENDENT 1h-timeframe directional read on a coin. READ ONLY:
it never opens a trade and never touches Orc. Mirrors hermes_live_runner.build_live_features
+ predict so the observation matches training exactly.

GRACEFUL BY DESIGN: if torch / stable_baselines3 / the policy file are missing, every call
returns WAIT with available=False, so the dashboard is never affected. To enable on Windows:
    pip install torch stable-baselines3 gymnasium
and make sure a trained policy zip exists at one of the paths in _POLICY_CANDIDATES below
(or set the RL_POLICY_PATH env var).

Action map (from hermes_rl_env): 0 = WAIT, 1 = LONG, 2 = SHORT.
Trained on Binance BTC/ETH/SOL 1h bars; only a BTC policy exists today.
"""
import os
import sys
import time
import json
import threading
from datetime import datetime, timezone

import math
import numpy as np

# --- canonical feature module lives in the HERMES RL project; import it directly
#     (do NOT copy it -- its own docstring warns that any drift corrupts policy inputs) ---
_RL_SRC_D = r"D:\HXRMES\02 Projects\TRADING ALGORITHM\HERMES RL"
_RL_SRC_C = r"C:\Users\thugz\Desktop\HXRMES\02 Projects\TRADING ALGORITHM\_ARCHIVE_cleanup_2026-06-13\_ARCHIVE_[Code]"

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

_TRAINING_DIR = os.path.join(_PROJECT_ROOT, "training")
if _TRAINING_DIR not in sys.path:
    sys.path.insert(0, _TRAINING_DIR)

for path in (_RL_SRC_D, _RL_SRC_C):
    if os.path.exists(path) and path not in sys.path:
        sys.path.insert(0, path)

WINDOW = 60          # policy expects a 60-bar window
CACHE_TTL = 60       # 1h system -> a 60s cache is plenty
try:
    from tunables import get as _tunables_get
    ENTROPY_COLLAPSE_THRESHOLD = float(_tunables_get("RL_ENTROPY_COLLAPSE_THRESHOLD", 0.10))
except Exception:
    ENTROPY_COLLAPSE_THRESHOLD = 0.10  # normalized entropy below this = policy collapsed
RL_COINS = {"BTC", "ETH", "SOL"}   # trained policies enabled for all three

_RL_LOG = os.path.join(_PROJECT_ROOT, "orc", "rl_reads.jsonl")

_models = {}
_models_tried = set()
_load_errors = {}   # surfaced in status() so the UI can show WHY a load failed
_lock = threading.Lock()
_cache = {}   # coin -> (ts, result)

# ========== Hermes memory integration for RL (unified Hermes system) ==========
# RL has *its own separate rules* in project hermes/memory/rl/ (inside SAMWISE) or fallback.
# Distinct from samwise/ and overseer/. This module loads them so:
#   - reads can log with Hermes context
#   - training can reference episodes + MD rules (policy_training, episode_reflection, feature_rules)
#   - reflection via hermes_loop.py can use RL rules
# Fits: RL training (own) + hermes_loop for reflection; episodes shared; no ORC changes.
# See SAMWISE/hermes/PIPELINE.md and memory/rl/README.md.
import pathlib
_HERMES_HOME = pathlib.Path.home() / ".hermes"
_PROJECT_HERMES = pathlib.Path(r"C:\Users\thugz\Desktop\SAMWISE_MONITOR\hermes\memory")
_RL_MEM_DIR = _PROJECT_HERMES / "rl" if (_PROJECT_HERMES / "rl").exists() and any((_PROJECT_HERMES / "rl").iterdir()) else _HERMES_HOME / "memory" / "rl"

def _load_rl_hermes_rules() -> str:
    """Dynamically load RL rules from project or ~/.hermes/memory/rl/ (STRICT explicit list).
    Mirrors pattern in routes/chat.py (samwise) and overseer/__init__.py (overseer).
    Used for logging reads + exposing to training for reference.
    Ensures RL only receives the exact custom instructions it needs.
    """
    parts = []
    if _RL_MEM_DIR.exists():
        for name in ("README.md", "policy_training.md", "episode_reflection.md", "feature_rules.md"):
            p = _RL_MEM_DIR / name
            if p.exists():
                try:
                    content = p.read_text(encoding="utf-8").strip()
                    if content:
                        key = "RL_" + name.replace(".md", "").upper()
                        parts.append(f"[{key}]\n{content}\n")
                except Exception:
                    pass
    if parts:
        return "[HERMES RL RULES]\n" + "\n".join(parts) + "\n"
    return ""

_RL_RULES = _load_rl_hermes_rules()

# ========== Feature import: prefer panel/training/features.py, fall back to archive ==========
try:
    from training.features import compute_features, FEATURE_NAMES
    print("[rl] features loaded from panel/training/features.py")
except ImportError:
    try:
        from hermes_rl_features import compute_features, FEATURE_NAMES
        print("[rl] features loaded from archive (fallback)")
    except ImportError:
        compute_features = None
        FEATURE_NAMES = []
        print("[rl] hermes_rl_features not found – RL reads disabled")


def _policy_path(coin):
    coin = coin.upper()
    env_path = os.environ.get(f"RL_POLICY_PATH_{coin}") or os.environ.get("RL_POLICY_PATH")
    if env_path and os.path.exists(env_path):
        return env_path
    
    # Look inside orc/ folder relative to this file
    local_path = os.path.join(_PROJECT_ROOT, "orc", f"rl_policy_{coin}.zip")
    if os.path.exists(local_path):
        return local_path
    if coin == "BTC":
        generic_path = os.path.join(_PROJECT_ROOT, "orc", "rl_policy.zip")
        if os.path.exists(generic_path):
            return generic_path
    
    # Fallback – check the original absolute paths (keep them for now, but log a warning)
    candidates = []
    if coin == "BTC":
        candidates.extend([
            r"D:\HXRMES\02 Projects\TRADING ALGORITHM\HERMES RL\policy_v7.zip",
            r"C:\Users\thugz\Desktop\HXRMES\02 Projects\TRADING ALGORITHM\_ARCHIVE_cleanup_2026-06-13\_ARCHIVE_[Code]\checkpoints_BTC\policy_v7.zip"
        ])
    elif coin == "ETH":
        candidates.extend([
            r"C:\Users\thugz\Desktop\HXRMES\02 Projects\TRADING ALGORITHM\_ARCHIVE_cleanup_2026-06-13\_ARCHIVE_[Code]\policy_ETH_v5.zip"
        ])
    elif coin == "SOL":
        candidates.extend([
            r"C:\Users\thugz\Desktop\HXRMES\02 Projects\TRADING ALGORITHM\_ARCHIVE_cleanup_2026-06-13\_ARCHIVE_[Code]\policy_SOL_v5.zip"
        ])
    for p in candidates:
        if os.path.exists(p):
            print(f"[rl] using fallback path {p}")
            return p
    return None


def _load_model(coin):
    global _models, _models_tried, _load_errors
    if coin in _models:
        return _models[coin]
    if coin in _models_tried:
        return None
    _models_tried.add(coin)
    try:
        from stable_baselines3 import PPO
    except Exception as e:
        _load_errors[coin] = f"stable-baselines3/torch import failed: {e}"
        print(f"[rl] [{coin}] {_load_errors[coin]}")
        return None
    path = _policy_path(coin)
    if not path:
        _load_errors[coin] = f"no policy zip found for {coin}"
        print(f"[rl] [{coin}] {_load_errors[coin]}")
        return None
    # custom_objects bypasses schedule/version deserialization mismatches across SB3 versions.
    shim = {"learning_rate": 0.0, "lr_schedule": (lambda _: 0.0), "clip_range": (lambda _: 0.0)}
    try:
        _models[coin] = PPO.load(path, device="cpu", custom_objects=shim)
        _load_errors.pop(coin, None)
        print(f"[rl] [{coin}] policy loaded from {path} | obs {_models[coin].observation_space.shape} | actions {_models[coin].action_space.n}")
    except Exception as e:
        _load_errors[coin] = f"{type(e).__name__}: {e}"
        print(f"[rl] [{coin}] policy load failed -- {_load_errors[coin]}")
        _models.pop(coin, None)
    return _models.get(coin)


def _build_obs(coin, n_exp=None):
    """Replicates hermes_live_runner.build_live_features but sourced from Hyperliquid 1h candles.
    n_exp = feature width the loaded policy expects (adapt 24->20 if needed)."""
    # ========== PATCH: if features missing, bail ==========
    if compute_features is None:
        return None

    from api import hyperliquid

    raw = hyperliquid.fetch_candles(coin, interval="1h", count=WINDOW)
    if not raw or len(raw) < 2:
        return None
    ohlcv = [{
        "timestamp": int((c.get("t") or 0) / 1000),   # HL ms -> s
        "open": c.get("o", 0.0), "high": c.get("h", 0.0),
        "low": c.get("l", 0.0), "close": c.get("c", 0.0), "volume": c.get("v", 0.0),
    } for c in raw]
    funding = [{"timestamp": o["timestamp"], "funding_rate": 0.0} for o in ohlcv]

    feats = compute_features(ohlcv, funding, [])
    if feats.shape[0] < 1:
        return None

    # Adapt feature width to the loaded policy. policy_v7 was trained on 20 features,
    # before the 4 cyclical time-features (hour/day sin-cos) were added (current = 24).
    if n_exp and feats.shape[1] != n_exp:
        if feats.shape[1] == 24 and n_exp == 20:
            # DYNAMIC PATCH FOR FEATURE DRIFT: Supports hour_sin, hour_cos renames/drift variations
            drop_candidates = {
                "hour_sin", "hour_cos", "day_sin", "day_cos",
                "hr_sin", "hr_cos", "dy_sin", "dy_cos"
            }
            drop_indices = set()
            for name in drop_candidates:
                if name in FEATURE_NAMES:
                    drop_indices.add(FEATURE_NAMES.index(name))
            
            # Substring key checking fallback if some names are prefixed/suffixed differently
            if len(drop_indices) < 4:
                for idx, name in enumerate(FEATURE_NAMES):
                    name_lower = name.lower()
                    if any(sub in name_lower for sub in ["hour_sin", "hour_cos", "day_sin", "day_cos", "hr_sin", "hr_cos", "dy_sin", "dy_cos", "sin", "cos"]):
                        if len(drop_indices) < 4:
                            drop_indices.add(idx)

            # Define selected columns to keep
            keep_indices = [i for i in range(feats.shape[1]) if i not in drop_indices]
            
            # Direct backup safety guard to output exactly 20 features if misalignment still occurs
            if len(keep_indices) != 20:
                keep_indices = list(range(20))
                
            feats = feats[:, keep_indices]
        elif feats.shape[1] == 27 and n_exp == 26:
            # Backward-compat: policy trained before fear_greed_norm was added (col 23).
            # Drop col 23 so old policy receives the 26 features it expects.
            feats = np.delete(feats, 23, axis=1)
        else:
            print(f"[rl] feature width {feats.shape[1]} != model {n_exp}; cannot adapt")
            return None

    width = feats.shape[1]
    if feats.shape[0] < WINDOW:
        pad = np.zeros((WINDOW - feats.shape[0], width), dtype=np.float32)
        obs = np.vstack([pad, feats])
    else:
        obs = feats[-WINDOW:].copy()
    obs = np.nan_to_num(obs.astype(np.float32), 0.0)
    return obs


def _predict(model, obs):
    """Run inference. Returns (action, confidence, entropy_norm, collapsed).

    confidence  = raw P(action) if healthy, else entropy_norm if collapsed.
    entropy_norm = normalized Shannon entropy of action distribution (0=collapsed, 1=uniform).
    collapsed   = True when entropy_norm < ENTROPY_COLLAPSE_THRESHOLD (policy stuck).
    """
    action, _ = model.predict(obs, deterministic=True)
    conf = 0.0
    entropy_norm = 0.0
    collapsed = False
    try:
        import torch
        obs_t, _ = model.policy.obs_to_tensor(obs)
        with torch.no_grad():
            dist = model.policy.get_distribution(obs_t)
            probs = dist.distribution.probs.cpu().numpy().ravel()
        raw_conf = float(probs[int(action)])

        # Normalized Shannon entropy: 0 = fully collapsed, 1 = uniform
        n = len(probs)
        max_entropy = math.log(n) if n > 1 else 1.0
        entropy = -sum(float(p) * math.log(float(p) + 1e-10) for p in probs)
        entropy_norm = round(entropy / max_entropy, 3)

        collapsed = entropy_norm < ENTROPY_COLLAPSE_THRESHOLD
        # Collapsed policies report entropy_norm as confidence so they stay below go_conf
        conf = entropy_norm if collapsed else raw_conf
    except Exception:
        conf = 0.0
        entropy_norm = 0.0
        collapsed = False
    return int(action), conf, entropy_norm, collapsed


def _log_read(result):
    try:
        entry = {
            "ts": time.time(),
            "iso": datetime.now().isoformat(),
            **result,
            # Hermes RL memory: log reads with context so episodes + rl_reads can be interpreted
            # using loaded MD notes (episode_reflection.md etc). Ties into unified system.
            "hermes_rl_rules_ref": bool(_RL_RULES),
            "hermes_context": "rl/ rules from hermes memory loaded for interpretation" if _RL_RULES else "",
        }
        with open(_RL_LOG, "a") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception:
        pass


def read(coin):
    """Return RL's independent read: {coin, read, confidence, available}."""
    coin = (coin or "").upper()
    now = time.time()
    cached = _cache.get(coin)
    if cached and (now - cached[0]) < CACHE_TTL:
        return cached[1]

    result = {"coin": coin, "read": "WAIT", "confidence": 0.0, "available": False}
    if coin in RL_COINS:
        with _lock:
            model = _load_model(coin)
            if model is not None:
                try:
                    n_exp = int(model.observation_space.shape[-1])
                    obs = _build_obs(coin, n_exp)
                    if obs is not None:
                        action, conf, entropy_norm, collapsed = _predict(model, obs)
                        result = {
                            "coin": coin,
                            "read": {0: "WAIT", 1: "LONG", 2: "SHORT"}.get(action, "WAIT"),
                            "confidence": round(float(conf), 3),
                            "entropy": entropy_norm,
                            "collapsed": collapsed,
                            "available": True,
                        }
                        _log_read(result)
                        # On notable RL state (collapse or low conf) write structured episode tagged #type:rl_read
                        # so hermes_loop retrieve and training can reference it as part of unified memory.
                        if collapsed or (conf < 0.2):
                            try:
                                write_rl_episode(coin, result.get("read", "WAIT"), conf,
                                                 {"entropy": entropy_norm, "collapsed": collapsed, "from_read": True})
                            except Exception:
                                pass
                except Exception as e:
                    result["error"] = str(e)
    _cache[coin] = (now, result)
    return result


def status():
    """Model / dependency status for the RL tab. No fake values -- reflects reality."""
    torch_ok = False
    try:
        import torch          # noqa: F401
        import stable_baselines3  # noqa: F401
        torch_ok = True
    except Exception:
        torch_ok = False
    
    loaded_coins = []
    if torch_ok:
        for coin in RL_COINS:
            if _load_model(coin) is not None:
                loaded_coins.append(coin)
    
    btc_model = _models.get("BTC")
    return {
        "torch_installed": torch_ok,
        "loaded": len(loaded_coins) > 0,
        "policy_path": _policy_path("BTC"),
        "obs_shape": list(btc_model.observation_space.shape) if btc_model else None,
        "action_n": int(btc_model.action_space.n) if btc_model else None,
        "coins": sorted(RL_COINS),
        "window": WINDOW,
        "load_error": _load_errors.get("BTC"),
        "loaded_coins": loaded_coins,
        # Hermes RL memory status (separate rules loaded for unified system)
        "hermes_rl_rules_loaded": bool(_RL_RULES),
        "hermes_rl_mem_dir": str(_RL_MEM_DIR),
    }


def training_state():
    """Last training run metrics, written by the RL trainer to rl_training_state.json."""
    # Primary: panel/orc/ (written by panel/training/train.py)
    primary = os.path.join(_PROJECT_ROOT, "orc", "rl_training_state.json")
    try:
        if os.path.exists(primary):
            with open(primary, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    # Fallback: legacy archive paths
    for root in (_RL_SRC_D, _RL_SRC_C):
        path = os.path.join(root, "rl_training_state.json")
        try:
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    return json.load(f)
        except Exception:
            pass
    return {}


def reload(coin: str) -> bool:
    """Hot-swap the loaded policy for a coin after retraining.
    Clears the model cache so the next read() call loads the new zip.
    Returns True if model was previously loaded (False if it wasn't loaded yet).
    """
    coin = (coin or "").upper()
    with _lock:
        was_loaded = coin in _models
        _models.pop(coin, None)
        _models_tried.discard(coin)
        _load_errors.pop(coin, None)
        _cache.pop(coin, None)
    if was_loaded:
        print(f"[rl] [{coin}] model cache cleared -- will reload on next read()")
    return was_loaded


def reload_all() -> list:
    """Hot-swap all loaded policies. Returns list of coins that were reloaded."""
    return [coin for coin in list(RL_COINS) if reload(coin)]


def recent_log(n=25):
    """Tail the shadow-read log + tally direction counts. Empty until the model runs."""
    out = {"reads": [], "counts": {"LONG": 0, "SHORT": 0, "WAIT": 0}, "total": 0}
    try:
        if os.path.exists(_RL_LOG):
            with open(_RL_LOG) as f:
                lines = f.readlines()
            out["total"] = len(lines)
            for ln in lines:
                try:
                    r = json.loads(ln)
                    d = r.get("read", "WAIT")
                    out["counts"][d] = out["counts"].get(d, 0) + 1
                except Exception:
                    pass
            for ln in lines[-n:][::-1]:
                try:
                    out["reads"].append(json.loads(ln))
                except Exception:
                    pass
    except Exception:
        pass


# ========== Hermes RL helpers: allow training + reflection to reference episodes + MD rules ==========
def get_hermes_rl_context() -> str:
    """Return the loaded [HERMES RL RULES] block (from memory/rl/*.md).
    Used by training/train.py so RL learning references the MD rules (policy, features, reflection).
    """
    return _RL_RULES or ""


def retrieve_rl_relevant_episodes(k: int = 10):
    """Retrieve recent episodes relevant to RL (mirrors enhanced retrieve() in ~/.hermes/hermes_loop.py).
    Pulls episodes carrying #rl , #outcome , #type:* or recent ones. Enables training curation.
    Ties RL to shared Hermes episodes for unified memory (separate rules still apply).
    """
    eps_dir = _HERMES_HOME / "memory" / "episodes"
    hits = []
    if not eps_dir.exists():
        return hits
    for f in sorted(eps_dir.glob("*.md"), reverse=True):
        try:
            t = f.read_text(errors="ignore")
            tl = t.lower()
            relevant = any(x in tl for x in ["#rl", "#type:rl", "#outcome:", "rl read", "policy", "#type:shadow", "#type:reflection"])
            if relevant or len(hits) < 3:  # always take at least some recent for context
                hits.append({"name": f.name, "content": t[:800]})
            if len(hits) >= k:
                break
        except Exception:
            pass
    return hits


def load_training_references():
    """Called by RL training to ensure it can reference episodes and MD rules.
    Returns dict with rules presence + episode names. Per task: make RL learning reference hermes memory.
    """
    eps_dir = _HERMES_HOME / "memory" / "episodes"
    ep_names = []
    if eps_dir.exists():
        ep_names = sorted([f.name for f in eps_dir.glob("*.md")], reverse=True)[:20]
    return {
        "hermes_rl_rules_loaded": bool(_RL_RULES),
        "rules_source": str(_RL_MEM_DIR),
        "recent_episode_names": ep_names[:5],
        "episode_count": len(ep_names),
        "note": "RL training references hermes memory/rl/ rules + shared episodes (unified system, RL rules kept separate)",
    }


def write_rl_episode(coin: str, read: str, confidence: float, extra: dict = None):
    """Optional: write a structured RL read as Hermes episode (tagged for retrieve).
    Use for key events (e.g. collapse) so hermes_loop / overseer can reflect on them.
    Does not duplicate rl_reads.jsonl (which now also carries hermes_context).
    """
    try:
        eps_dir = _HERMES_HOME / "memory" / "episodes"
        eps_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc)  # reuse import
        fname = eps_dir / (ts.strftime("%Y%m%d_%H%M%S_") + f"{ts.microsecond:06d}_rl_{coin}.md")
        ctx = get_hermes_rl_context()[:300].replace("\n", " ")
        content = (
            f"# Episode {ts.isoformat()}\n"
            f"Coin: {coin}\n"
            f"Action: RL READ {read}\n"
            f"Signal Confidence: {confidence}\n"
            f"Outcome: N/A (read-only inference)\n"
            f"Tags: #coin:{coin} #type:rl_read #hermes:rl #rl\n"
            f"\n## RL Read\n{read} conf={confidence}\n"
            f"\n## Hermes RL Context (rules)\n{ctx}\n"
        )
        if extra:
            content += f"\n## Extra\n{json.dumps(extra, indent=2)}\n"
        fname.write_text(content)
        return str(fname)
    except Exception:
        return None


# =====================================================================
# DIFFQUANT INTEGRATION
# Differentiable Sharpe policy: 1-layer LSTM(32) + dir * sigmoid gate
# 8 features (BTC-centric), 96-bar context (24h of 15-min data)
# Trained: h=48 (12h swing hold), hybrid loss, seed 6
# Best model: ~/Desktop/scripts/dq_output/h48_s6/best.pth
# =====================================================================

DQ_POLICY_PATH = os.path.expanduser("~/Desktop/scripts/dq_output/h48_s6/best.pth")
DQ_WINDOW = 96
DQ_CACHE_TTL = 60

_dq_model = None
_dq_loaded = False
_dq_load_error = None
_dq_cache = {}
_dq_log = os.path.join(_PROJECT_ROOT, "orc", "dq_reads.jsonl")


def _load_dq_model():
    """Lazy-load DiffQuant policy. Graceful: returns None on any failure."""
    global _dq_model, _dq_loaded, _dq_load_error
    if _dq_loaded:
        return _dq_model
    path = DQ_POLICY_PATH
    if not path or not os.path.exists(path):
        _dq_load_error = f"DQ policy not found at {path}"
        print(f"[dq] {_dq_load_error}")
        return None
    try:
        import torch
        import torch.nn as nn

        class _DQPolicy(nn.Module):
            """1-layer LSTM(32) + dir * sigmoid gate — matches diffquant_train.py."""
            def __init__(self, n_feats=8):
                super().__init__()
                self.lstm = nn.LSTM(n_feats, 32, batch_first=True, num_layers=1)
                self.head_dir = nn.Linear(32, 1)
                self.head_gate = nn.Linear(32, 1)
                nn.init.constant_(self.head_gate.bias, -0.5)
            def forward(self, seq):
                out, _ = self.lstm(seq)
                h = out[:, -1, :]
                return torch.tanh(self.head_dir(h)) * torch.sigmoid(self.head_gate(h))

        model = _DQPolicy(8)
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.eval()
        _dq_model = model
        _dq_loaded = True
        _dq_load_error = None
        print(f"[dq] loaded from {path} | {sum(p.numel() for p in model.parameters())} params")
    except Exception as e:
        _dq_load_error = f"{type(e).__name__}: {e}"
        print(f"[dq] load failed — {_dq_load_error}")
        _dq_model = None
        _dq_loaded = False
    return _dq_model


def _build_dq_features(coin):
    """Build 8 DiffQuant features from 15-min Hyperliquid candles.

    BTC-centric features (coin index 0 in multi-coin layout):
      0  close / mean(close)
      1  close log-return
      2  (high - low) / close
      3  (high - close) / close
      4  (close - low) / close
      5  rolling std of returns (48-bar)
      6  ETH close return
      7  SOL close return
    """
    from api import hyperliquid

    coins = ["BTC", "ETH", "SOL"]
    raw_list = []
    for c in coins:
        raw = hyperliquid.fetch_candles(c, interval="15m", count=DQ_WINDOW + 48)
        if not raw or len(raw) < DQ_WINDOW:
            print(f"[dq] insufficient {c} 15m data ({len(raw) if raw else 0} bars)")
            return None
        raw_list.append(raw)

    T = min(len(r) for r in raw_list)
    if T < DQ_WINDOW:
        return None

    closes = np.array(
        [[r[i]["c"] for r in raw_list] for i in range(T)], dtype=np.float64
    )
    highs = np.array(
        [[r[i]["h"] for r in raw_list] for i in range(T)], dtype=np.float64
    )
    lows = np.array(
        [[r[i]["l"] for r in raw_list] for i in range(T)], dtype=np.float64
    )

    btc = 0
    rets = np.diff(closes, prepend=closes[:1], axis=0) / (closes + 1e-10)
    hi_lo = (highs - lows) / (closes + 1e-10)
    hi_c = (highs - closes) / (closes + 1e-10)
    lo_c = (closes - lows) / (closes + 1e-10)
    roll_vol = np.array([np.std(rets[max(0, i - 48):i + 1, btc]) for i in range(T)])

    feats = np.column_stack([
        closes[:, btc] / np.mean(closes[:, btc]),
        rets[:, btc],
        hi_lo[:, btc],
        hi_c[:, btc],
        lo_c[:, btc],
        roll_vol,
        rets[:, 1],
        rets[:, 2],
    ])
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)

    # Per-window z-score (same principle as normalize_context from training)
    m, s = feats.mean(axis=0, keepdims=True), feats.std(axis=0, keepdims=True) + 1e-8
    feats = ((feats - m) / s).astype(np.float32)

    # Take last DQ_WINDOW bars for inference
    return feats[-DQ_WINDOW:]


def _dq_predict(model, obs):
    """DiffQuant forward pass + hysteresis mapping.

    Maps continuous position ∈ (-1, +1):
      > +0.15 → LONG
      < -0.15 → SHORT
      |pos| < 0.05 → WAIT (dead-zone)
      0.05–0.15 → WAIT (hysteresis)
    """
    import torch
    with torch.no_grad():
        w = torch.from_numpy(obs).unsqueeze(0).float()
        pos = model(w).item()

    if pos > 0.15:
        read = "LONG"
    elif pos < -0.15:
        read = "SHORT"
    else:
        read = "WAIT"
    return read, round(abs(pos), 3), round(pos, 4)


def dq_read(coin):
    """DiffQuant read — same return contract as read() with position + source fields.

    Currently BTC-only (model trained on BTC-centric features). ETH/SOL models
    require per-coin training (see STEP 3 in SYSTEM-HANDOFF).
    """
    coin = (coin or "").upper()
    if coin != "BTC":
        return {"coin": coin, "read": "WAIT", "confidence": 0.0, "available": False,
                "source": "dq", "note": "DQ is BTC-only; train per-coin model for others"}
    now = time.time()
    cached = _dq_cache.get(coin)
    if cached and (now - cached[0]) < DQ_CACHE_TTL:
        return cached[1]

    result = {"coin": coin, "read": "WAIT", "confidence": 0.0, "available": False, "source": "dq"}
    model = _load_dq_model()
    if model is not None:
        try:
            obs = _build_dq_features(coin)
            if obs is not None:
                read, conf, pos = _dq_predict(model, obs)
                result = {
                    "coin": coin,
                    "read": read,
                    "confidence": conf,
                    "position": pos,
                    "available": True,
                    "source": "dq",
                }
                try:
                    with open(_dq_log, "a") as f:
                        f.write(json.dumps({"ts": now, "iso": datetime.now().isoformat(), **result}) + "\n")
                except Exception:
                    pass
        except Exception as e:
            result["error"] = str(e)
    _dq_cache[coin] = (now, result)
    return result


def dq_status():
    """DiffQuant model status for dashboards and monitoring."""
    model = _load_dq_model()
    return {
        "dq_available": model is not None,
        "dq_policy_path": DQ_POLICY_PATH,
        "dq_load_error": _dq_load_error,
        "dq_window": DQ_WINDOW,
        "dq_n_feats": 8,
    }
