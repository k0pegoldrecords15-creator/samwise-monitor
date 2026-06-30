# SAMWISE Monitor

Live multi-engine crypto trading dashboard. Rule-based + RL + DiffQuant signals on a single pane of glass.

![SAMWISE Dashboard](docs/dashboard.png)

## What It Does

Three independent trading engines running shadow (paper) books on BTC, ETH, SOL:

| Engine | Strategy | Signal Source |
|--------|----------|---------------|
| **ORC** | Rule-based | CVD, order book, funding, liquidations, MTF |
| **RL** | PPO neural network | 3M-step trained policy on 15-min candles |
| **DQ** | DiffQuant LSTM | Sharpe-optimized 32-dim LSTM |

All engines trade in isolated shadow accounts. No real money moves until win rates proven.

## Dashboard Tabs

- **Signals** — Hero metrics, verdict badges, neon-glow conviction cards
- **Samwise** — Chat copilot (Ollama qwen2.5:7b), in-trade locked, pressure reads
- **Hermes** — RL/DQ model status, entropy, policy health  
- **Shadow** — ORC/RL/DQ equity curves, PnL, circuit breakers
- **DQ** — DiffQuant isolated engine: equity, trades, CB status
- **Backtest** — Historical replay + strategy comparison
- **Tune** — Live parameter editing, guard pipeline config
- **System** — Telemetry, process health, memory

## Architecture

```
panel/
├── main.py              Waitress server entry
├── routes/
│   ├── signals.py       /signals, /shadow/state, /dq/state, /verify
│   └── chat.py          Samwise chat (Ollama integration)
├── signals/             Modular signal generators
│   ├── cvd_signal.py    Cumulative Volume Delta
│   ├── ob_signal.py     Order Book imbalance
│   ├── funding_signal.py Perp funding rates
│   ├── liq_signal.py    Liquidation clusters
│   ├── mtf_signal.py    Multi-timeframe alignment
│   ├── oi_signal.py     Open Interest
│   ├── aggregator.py    Signal aggregation engine
│   └── narrative.py     Human-readable verdict generation
├── orc/
│   ├── shadow_feeder.py Paper trading engines (ORC/RL/DQ)
│   ├── alpaca_trading.py Position management
│   ├── guards.py        Pre-entry safety pipeline
│   └── performance_metrics.py
├── training/
│   ├── train.py         PPO training pipeline
│   ├── env.py           Gym environment
│   └── features.py      Feature engineering
├── rl_reader.py         RL inference (PPO + DiffQuant LSTM)
├── overseer/            System health + auto-tuning
└── templates/
    └── index.html       Single-page dashboard
```

## Getting Started

```bash
pip install -r requirements.txt
python main.py          # Serves on localhost:5000
```

## Guard Pipeline

Pre-entry safety checks run before any engine opens a position:

- `MaxPositionSizeGuard` — Risk-based concentration limit
- `SymbolWhitelistGuard` — BTC/ETH/SOL only
- `DailyLossCapGuard` — Proactive daily drawdown cap
- `MinConfidenceGuard` — Confidence floor
- `StaleFeedGuard` — Reject entries on frozen data feed

Configurable per engine via `params.json["guards"]`.

## License

MIT
