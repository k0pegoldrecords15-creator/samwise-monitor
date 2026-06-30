"""
panel/training/env.py — Samwise RL gymnasium environment v2.

Loads 1h candles from panel/training/data/{COIN}_1h.jsonl (written by fetch_data.py).
Observation: (60, 26) float32 window of normalized features.
Action:       Discrete(3) — 0=WAIT/FLAT, 1=LONG, 2=SHORT.
Reward:       PnL-based with overtrading penalty + drawdown penalty.

Agent state features (position, holding_bars, unrealized_pnl) are injected
into the last row of each observation at step time (indices 23, 24, 25).
"""

import os
import json
import gymnasium as gym
import numpy as np
from pathlib import Path

from training.features import compute_features, N_FEATURES

_DATA_DIR = Path(__file__).parent / "data"

# Indices of agent-state slots in FEATURE_NAMES (must match features.py)
_IDX_POSITION      = 26
_IDX_HOLDING_BARS  = 27
_IDX_UNREALIZED    = 28

MIN_HOLD_BARS = 2   # Minimum bars before a position can be closed. Prevents sub-4h noise trades.

# FLIP_PENALTY analysis (math root cause of collapse):
# Prior value 0.60 made entry+exit cost -1.2 (plus fees). Typical per-bar |pnl_ret * 15| ~0.02-0.05
# (from 0.6 notional * ~0.3% hr move). Required 25-60 bars *consistent* favorable move to amortize one flip.
# In noisy non-stationary crypto, E[net from acting] < 0 for most states => optimal policy = always WAIT (0).
# PPO policy gradient then drives entropy H -> 0 (see rl_reader ENTROPY_COLLAPSE_THRESHOLD).
# Lowered to 0.05 (order of 1-2 bars of edge) so acting remains viable when features indicate edge.
# Combined with ent_coef bump in train.py.
FLIP_PENALTY = 0.05


class SamwiseEnv(gym.Env):
    """Gymnasium env for Samwise RL directional advisor.

    The policy is trained as if it directly trades (PnL reward) so it learns
    true edge. ORC's go_conf threshold handles the execution filter in production.
    """
    metadata = {"render_modes": []}

    def __init__(
        self,
        coin: str = "BTC",
        mode: str = "train",           # "train" | "eval"
        window_size: int = 60,
        leverage: float = 3.0,
        initial_balance: float = 1000.0,
        fee_rate: float = 0.0002,      # 2bps per side
        position_size_pct: float = 0.20,
        data_dir: Path = None,
    ):
        assert coin in ("BTC", "ETH", "SOL"), f"unknown coin: {coin}"
        assert mode in ("train", "eval")

        self.coin             = coin
        self.mode             = mode
        self.window_size      = window_size
        self.leverage         = leverage
        self.initial_balance  = initial_balance
        self.fee_rate         = fee_rate
        self.position_size_pct = position_size_pct
        self._data_dir        = Path(data_dir) if data_dir else _DATA_DIR

        self._load_and_prepare()

        self.observation_space = gym.spaces.Box(
            low=-3.0, high=3.0,
            shape=(window_size, N_FEATURES),
            dtype=np.float32,
        )
        self.action_space = gym.spaces.Discrete(3)
        self.reset()


    def _load_and_prepare(self):
        """Load JSONL cache, compute features, 85/15 split."""
        path = self._data_dir / f"{self.coin}_1h.jsonl"
        if not path.exists():
            raise FileNotFoundError(
                f"Training data not found: {path}\n"
                f"Run:  python -m training.fetch_data --coin {self.coin}"
            )

        candles, funding, liq = [], [], []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                candles.append({
                    "timestamp": row["timestamp"],
                    "open": row["open"], "high": row["high"],
                    "low": row["low"],   "close": row["close"],
                    "volume": row["volume"],
                    "fear_greed": row.get("fear_greed", 50),
                })
                if "funding_rate" in row:
                    funding.append({"timestamp": row["timestamp"],
                                    "funding_rate": row["funding_rate"]})
                if "liq_long" in row:
                    liq_ts = row["timestamp"]
                    if row["liq_long"]:
                        liq.append({"timestamp": liq_ts, "side": "long",
                                    "qty": row["liq_long"]})
                    if row["liq_short"]:
                        liq.append({"timestamp": liq_ts, "side": "short",
                                    "qty": row["liq_short"]})

        if len(candles) < 500:
            raise ValueError(f"Too few candles for {self.coin}: {len(candles)}")

        full_features = compute_features(candles, funding, liq)
        split = int(len(candles) * 0.85)

        if self.mode == "train":
            self.candles  = candles[:split]
            self.features = full_features[:split]
        else:
            self.candles  = candles[split:]
            self.features = full_features[split:]

        self.end_bar = len(self.candles)
        print(f"[env] {self.coin} {self.mode}: {self.end_bar} bars, "
              f"features {self.features.shape}")

    def _notional(self):
        return self.balance * self.position_size_pct * self.leverage

    def _unrealized_pnl(self):
        if self.position == 0:
            return 0.0
        price = self.candles[min(self.current_bar, self.end_bar - 1)]["close"]
        move  = (price - self.entry_price) / (self.entry_price + 1e-8)
        if self.position == 2:   # short
            move = -move
        return (self._notional() * move) / (self.balance + 1e-8)


    def _get_obs(self):
        end   = self.current_bar + 1
        start = max(0, end - self.window_size)
        window = self.features[start:end].copy()
        if window.shape[0] < self.window_size:
            pad    = np.zeros((self.window_size - window.shape[0], N_FEATURES),
                               dtype=np.float32)
            window = np.vstack([pad, window])
        # Inject live agent state into the last row
        window[-1, _IDX_POSITION]     = float(self.position)
        window[-1, _IDX_HOLDING_BARS] = float(self.holding_bars) / 100.0
        window[-1, _IDX_UNREALIZED]   = float(self._unrealized_pnl())
        return window.astype(np.float32)

    def _open(self, direction):
        if self.position != 0:
            self._close()
        price = self.candles[self.current_bar]["close"]
        fee   = self._notional() * self.fee_rate
        self.equity  -= fee
        self.balance  = self.equity
        self.position    = direction
        self.entry_price = price
        self.entry_equity = self.equity
        self.holding_bars = 0
        self.trade_count += 1

    def _close(self):
        if self.position == 0:
            return
        price  = self.candles[min(self.current_bar, self.end_bar - 1)]["close"]
        move   = (price - self.entry_price) / (self.entry_price + 1e-8)
        if self.position == 2:
            move = -move
        pnl  = self._notional() * move
        fee  = self._notional() * self.fee_rate
        self.equity = self.entry_equity + pnl - fee
        self.balance = self.equity
        if self.holding_bars > 0:
            self.holding_periods.append(self.holding_bars)
        self.position     = 0
        self.entry_price  = 0.0
        self.holding_bars = 0

    def step(self, action):
        prev_equity   = self.equity
        prev_position = self.position
        desired       = int(action)

        # Minimum hold: block closing a position if held fewer than MIN_HOLD_BARS.
        # Prevents sub-4h noise trades that dominate without this guard.
        if desired == 0 and self.position != 0 and self.holding_bars < MIN_HOLD_BARS:
            desired = self.position  # force hold

        if desired != self.position:
            self._close()
            if desired != 0:
                self._open(desired)

        self.current_bar += 1
        self.holding_bars = (self.holding_bars + 1) if self.position != 0 else 0

        if self.position != 0 and self.current_bar < self.end_bar:
            # mark to market
            price = self.candles[self.current_bar]["close"]
            move  = (price - self.entry_price) / (self.entry_price + 1e-8)
            if self.position == 2:
                move = -move
            self.equity = self.entry_equity + self._notional() * move

        self.peak_equity = max(self.peak_equity, self.equity)

        pnl_ret    = (self.equity - prev_equity) / (prev_equity + 1e-8)
        dd         = max(0.0, (self.peak_equity - self.equity) / (self.peak_equity + 1e-8))
        flip_pen      = FLIP_PENALTY if desired != prev_position else 0.0

        # Rolling Sharpe component — aligns training objective with eval/promotion criteria.
        # Rewards consistency, not just raw PnL. Window=50 bars (~2 trading days on 1h data).
        self.recent_returns.append(pnl_ret)
        if len(self.recent_returns) > 50:
            self.recent_returns.pop(0)
        if len(self.recent_returns) >= 10:
            arr = np.array(self.recent_returns)
            sharpe_step = float(arr.mean() / (arr.std() + 1e-8)) * 0.05
        else:
            sharpe_step = 0.0

        hold_bonus = 0.001 if (self.position != 0 and self._unrealized_pnl() > 0.001) else 0.0
        reward = pnl_ret * 15.0 + sharpe_step - dd * 0.5 - flip_pen + hold_bonus

        done = (self.current_bar >= self.end_bar or self.equity <= 10.0)
        self.equity_history.append(self.equity)

        return self._get_obs(), reward, done, False, {
            "equity": self.equity, "position": self.position,
            "bar": self.current_bar, "trade_count": self.trade_count,
            "holding_periods": self.holding_periods,
            "equity_history": self.equity_history,
        }

    def reset(self, seed=None):
        super().reset(seed=seed)
        if self.mode == "eval":
            self.current_bar = self.window_size - 1
        else:
            self.current_bar = max(self.window_size - 1, 252)
        self.position       = 0
        self.entry_price    = 0.0
        self.entry_equity   = self.initial_balance
        self.holding_bars   = 0
        self.balance        = self.initial_balance
        self.equity         = self.initial_balance
        self.peak_equity    = self.initial_balance
        self.trade_count    = 0
        self.holding_periods = []
        self.equity_history  = [self.initial_balance]
        self.recent_returns  = []
        return self._get_obs(), {}

    def render(self):
        pass
