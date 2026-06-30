"""
panel/training/features.py — Samwise RL feature engine v2.

26 features. Single source of truth for training AND inference.
Both env.py and rl_reader.py import from here — never diverge.

Timestamp handling: auto-detects ms vs seconds.
compute_features() signature matches v1 for drop-in rl_reader.py compat.
"""

import numpy as np
import pandas as pd

N_FEATURES = 29
FEATURE_NAMES = [
    # Price returns (0-2)
    "log_ret_1h", "log_ret_4h", "log_ret_24h",
    # Volatility (3-6)
    "realized_vol", "atr_norm", "atr_percentile", "vol_zscore",
    # Trend (7-8)
    "ema_dist_200", "ema_slope_20",
    # Candle structure / order-book proxy (9-10)
    "close_position", "body_ratio",
    # Time of day (11-14)
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    # Funding (15-17)
    "funding_rate", "funding_momentum", "funding_percentile",
    # Liquidation (18-20)
    "liq_imbalance", "liq_intensity", "liq_accel",
    # BTC lead — 0.0 for BTC, filled for ETH/SOL (21-22)
    "btc_log_ret_1h", "btc_log_ret_4h",
    # Sentiment (23)
    "fear_greed_norm",
    # Momentum / oscillator (24-25)
    "rsi_14", "bb_pct_b",
    # Agent state — injected by env at runtime, placeholders here (24-26)
    "position", "holding_bars", "unrealized_pnl",
]

assert len(FEATURE_NAMES) == N_FEATURES, f"FEATURE_NAMES len {len(FEATURE_NAMES)} != {N_FEATURES}"


def _to_datetime_series(ts_series: pd.Series) -> pd.Series:
    """Auto-detect ms vs seconds timestamps and convert to datetime."""
    if ts_series.iloc[0] > 1e12:
        return pd.to_datetime(ts_series, unit='ms', utc=True)
    return pd.to_datetime(ts_series, unit='s', utc=True)


def _price_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['log_ret_1h']  = np.log(df['close'] / df['close'].shift(1))
    df['log_ret_4h']  = np.log(df['close'] / df['close'].shift(4))
    df['log_ret_24h'] = np.log(df['close'] / df['close'].shift(24))
    return df


def _volatility_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    log_rets = np.log(df['close'] / df['close'].shift(1))
    df['realized_vol'] = log_rets.rolling(20).std()

    hl    = df['high'] - df['low']
    hc    = (df['high'] - df['close'].shift(1)).abs()
    lc    = (df['low']  - df['close'].shift(1)).abs()
    tr    = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()
    df['atr_norm']       = atr14 / (df['close'] + 1e-8)
    df['atr_percentile'] = atr14.rolling(200).rank(pct=True).fillna(0.5)

    vol_mean = df['volume'].rolling(50).mean()
    vol_std  = df['volume'].rolling(50).std()
    df['vol_zscore'] = (df['volume'] - vol_mean) / (vol_std + 1e-8)
    df['vol_zscore'] = df['vol_zscore'].fillna(0.0)
    return df


def _trend_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    ema200 = df['close'].ewm(span=200).mean()
    ema20  = df['close'].ewm(span=20).mean()
    df['ema_dist_200'] = (df['close'] - ema200) / (df['close'] + 1e-8)
    df['ema_slope_20'] = (ema20 - ema20.shift(4)) / (df['close'] + 1e-8)
    return df


def _candle_structure_features(df: pd.DataFrame) -> pd.DataFrame:
    """Order-book pressure proxies derived from candle shape.
    close_position: where in the bar did price close? 1=top (bull), 0=bottom (bear).
    body_ratio: body size vs full range. High = conviction move, low = indecision.
    """
    df = df.copy()
    rng = (df['high'] - df['low']).clip(lower=1e-8)
    df['close_position'] = (df['close'] - df['low'])  / rng
    df['body_ratio']     = (df['close'] - df['open']).abs() / rng
    return df


def _momentum_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # RSI-14 (Wilder smoothing via ewm alpha=1/14)
    delta = df["close"].diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-10)
    df["rsi_14"] = (100.0 - 100.0 / (1.0 + rs)).fillna(50.0)
    # Bollinger Bands %B (20-period, 2 std)
    sma20 = df["close"].rolling(20).mean()
    std20 = df["close"].rolling(20).std()
    upper = sma20 + 2.0 * std20
    lower = sma20 - 2.0 * std20
    df["bb_pct_b"] = ((df["close"] - lower) / (upper - lower + 1e-10)).fillna(0.5)
    return df

def _time_features(df: pd.DataFrame) -> pd.DataFrame:
    df   = df.copy()
    dt   = _to_datetime_series(df['timestamp'])
    hour = dt.dt.hour
    dow  = dt.dt.dayofweek
    df['hour_sin'] = np.sin(2 * np.pi * hour / 24)
    df['hour_cos'] = np.cos(2 * np.pi * hour / 24)
    df['dow_sin']  = np.sin(2 * np.pi * dow  / 7)
    df['dow_cos']  = np.cos(2 * np.pi * dow  / 7)
    return df


def _funding_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if 'funding_rate' not in df.columns:
        df['funding_rate'] = 0.0
    df['funding_momentum']   = df['funding_rate'].diff(4).fillna(0)
    # Rolling percentile of |funding| — how extreme is the current rate?
    abs_fr = df['funding_rate'].abs()
    df['funding_percentile'] = abs_fr.rolling(200).rank(pct=True).fillna(0.5)
    return df


def _liquidation_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if 'liq_imbalance' not in df.columns:
        df['liq_imbalance'] = 0.0
    if 'liq_intensity' not in df.columns:
        df['liq_intensity'] = 0.0
    liq_log = np.log1p(df['liq_intensity'].clip(lower=0))
    df['liq_intensity'] = liq_log
    smooth   = liq_log.rolling(3).mean().fillna(0)
    vel      = smooth.diff().fillna(0)
    df['liq_accel'] = vel.diff().fillna(0).rolling(3).mean().fillna(0)
    return df


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Rolling z-score normalization, window=252, clip [-3, 3].
    Agent-state columns and raw price/volume cols are excluded.
    """
    _EXCLUDE = {
        'timestamp', 'open', 'high', 'low', 'close', 'volume',
        'position', 'holding_bars', 'unrealized_pnl',
        'liq_long', 'liq_short', 'liq_total',
    }
    df = df.copy()
    for col in FEATURE_NAMES:
        if col in _EXCLUDE or col not in df.columns:
            continue
        mean = df[col].rolling(500, min_periods=10).mean()
        std  = df[col].rolling(500, min_periods=10).std()
        df[col] = np.clip((df[col] - mean) / (std + 1e-8), -3.0, 3.0)
    return df


def _merge_funding(df: pd.DataFrame, funding: list) -> pd.DataFrame:
    if not funding:
        df['funding_rate'] = 0.0
        return df
    fdf = pd.DataFrame(funding).sort_values('timestamp')
    # align on closest prior funding timestamp
    return pd.merge_asof(
        df.sort_values('timestamp'),
        fdf[['timestamp', 'funding_rate']],
        on='timestamp', direction='backward'
    ).fillna({'funding_rate': 0.0})


def _merge_liquidations(df: pd.DataFrame, liq: list) -> pd.DataFrame:
    if not liq:
        df['liq_imbalance'] = 0.0
        df['liq_intensity'] = 0.0
        return df
    ldf = pd.DataFrame(liq)
    # bucket liq events into 1h bars
    if ldf['timestamp'].iloc[0] > 1e12:
        ldf['bar_ts'] = (ldf['timestamp'] // 3_600_000) * 3_600_000
    else:
        ldf['bar_ts'] = (ldf['timestamp'] // 3600) * 3600

    qty_col = 'qty' if 'qty' in ldf.columns else 'vol'
    long_liq  = ldf[ldf['side'] == 'long' ].groupby('bar_ts')[qty_col].sum()
    short_liq = ldf[ldf['side'] == 'short'].groupby('bar_ts')[qty_col].sum()

    if df['timestamp'].iloc[0] > 1e12:
        bar_key = (df['timestamp'] // 3_600_000) * 3_600_000
    else:
        bar_key = (df['timestamp'] // 3600) * 3600

    df = df.copy()
    df['liq_long']  = bar_key.map(long_liq ).fillna(0)
    df['liq_short'] = bar_key.map(short_liq).fillna(0)
    df['liq_total'] = df['liq_long'] + df['liq_short']
    df['liq_imbalance'] = (
        (df['liq_long'] - df['liq_short']) / (df['liq_total'] + 1e-8)
    )
    df['liq_intensity'] = df['liq_total']
    return df


def compute_features(
    candles: list,
    funding: list = None,
    liq: list = None,
    btc_candles: list = None,
) -> np.ndarray:
    """Compute normalized feature matrix from 1h candle data.

    Args:
        candles:     list of dicts with keys: timestamp, open, high, low, close, volume
        funding:     list of dicts with keys: timestamp, funding_rate  (optional)
        liq:         list of dicts with keys: timestamp, side, qty/vol (optional)
        btc_candles: list of candles for BTC — used to fill btc_log_ret_* for ETH/SOL.
                     Pass None (or omit) when computing BTC itself.

    Returns:
        np.ndarray of shape (len(candles), N_FEATURES), dtype float32.
        Agent-state features (position, holding_bars, unrealized_pnl) are 0.0 here;
        the env overwrites the last row at each step.
    """
    if not candles:
        return np.zeros((0, N_FEATURES), dtype=np.float32)

    df = pd.DataFrame(candles).sort_values('timestamp').reset_index(drop=True)

    df = _merge_funding(df, funding or [])
    df = _merge_liquidations(df, liq or [])

    df = _price_features(df)
    df = _volatility_features(df)
    df = _trend_features(df)
    df = _candle_structure_features(df)
    df = _momentum_features(df)
    df = _time_features(df)
    df = _funding_features(df)
    df = _liquidation_features(df)

    # BTC lead features for ETH/SOL
    if btc_candles:
        btc_df = pd.DataFrame(btc_candles).sort_values('timestamp').reset_index(drop=True)
        btc_r1 = np.log(btc_df['close'] / btc_df['close'].shift(1)).fillna(0)
        btc_r4 = np.log(btc_df['close'] / btc_df['close'].shift(4)).fillna(0)
        btc_df['btc_log_ret_1h'] = btc_r1.shift(1).fillna(0)
        btc_df['btc_log_ret_4h'] = btc_r4.shift(1).fillna(0)
        btc_df = btc_df.set_index('timestamp')
        df['btc_log_ret_1h'] = df['timestamp'].map(btc_df['btc_log_ret_1h']).fillna(0)
        df['btc_log_ret_4h'] = df['timestamp'].map(btc_df['btc_log_ret_4h']).fillna(0)
    else:
        df['btc_log_ret_1h'] = 0.0
        df['btc_log_ret_4h'] = 0.0

    # Fear & Greed — normalize 0-100 -> 0.0-1.0, default 0.5 (neutral) if missing
    df['fear_greed_norm'] = df['fear_greed'].fillna(50) / 100.0 if 'fear_greed' in df.columns else 0.5

    # Agent state placeholders — env fills these at runtime
    df['position']       = 0.0
    df['holding_bars']   = 0.0
    df['unrealized_pnl'] = 0.0

    df = _normalize(df)

    missing = [c for c in FEATURE_NAMES if c not in df.columns]
    if missing:
        raise ValueError(f"[features] missing columns after computation: {missing}")

    arr = df[FEATURE_NAMES].values.astype(np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=3.0, neginf=-3.0)
    return arr
