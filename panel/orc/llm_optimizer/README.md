# 🦙 Orc LLM Optimizer

Automated parameter tuning for the Hyperliquid trading orc using a local LLM (Ollama) with deterministic rollback gates.

## Quick Start

### 1. Enable the optimizer

Edit `orc/optimizer_config.json`:

```json
{
  "authority_level": 0,
  "llm_model": "mistral",
  "enabled": true,
  "cooldown_days": 7,
  "min_trades": 50,
  "min_days": 14,
  "bootstrap_threshold": 0.60
}
```

- **`enabled`** — set `true` to allow the background scheduler to run (default: `false`)
- **`authority_level`** — `0` observe (log only), `1` recommend, `2` auto-apply

### 2. Ensure Ollama is running

```bash
ollama pull mistral
ollama serve
```

### 3. Restart the server

The scheduler runs daily at 02:00 UTC. To trigger a cycle immediately:

```bash
curl -X POST http://127.0.0.1:5000/meta/optimize
```

### 4. Check status

```bash
curl http://127.0.0.1:5000/meta/status
curl http://127.0.0.1:5000/meta/history?n=5
```

---

## Offline Test (no Ollama needed)

Run the simulation script to exercise the summarizer + validator without calling the LLM:

```bash
python scripts/simulate_optimizer.py
```

This generates 65 mock trades across BTC/ETH/SOL, builds a summary, and validates a sample candidate. Output shows per-window metrics, bootstrap results, and the PASS/FAIL decision.

---

## Configurable Parameters

| Key | Range | Description |
|---|---|---|
| `go_conf` | 0.30 – 0.80 | Minimum confidence to open a trade |
| `cooldown_min` | 1 – 60 | Re-entry cooldown (minutes) |
| `vol_threshold` | 0.0001 – 0.002 | Volatility gate |
| `funding_threshold` | 0.000005 – 0.00005 | Funding rate gate |
| `htf_tailwind` | 1.0 – 1.5 | Conviction multiplier when HTF agrees |
| `htf_headwind` | 0.3 – 0.8 | Conviction multiplier when HTF disagrees |
| `RL_LONG_BIAS` | 0.50 – 1.50 | Long confidence multiplier |
| `RL_SHORT_BIAS` | 0.50 – 1.50 | Short confidence multiplier |
| `RL_ABSOLUTE_MIN_PROBABILITY` | 0.20 – 0.60 | Low-probability floor override |

All out-of-range suggestions are clamped at ingestion by `_sanitize_candidate()`.

---

## How It Works

```
Scheduler (02:00 UTC) or POST /meta/optimize
         │
         ▼
   ┌────────────┐
   │  BUILDING   │  ──  read shadow_trades + signal_audit
   └─────┬──────┘        build ≤800-token summary
         │
         ▼
   ┌──────────────┐
   │ QUERYING_LLM  │  ──  send summary + current params to Ollama
   └──────┬───────┘       parse {action, params, rationale}
         │
    ┌────┴────┐
    │ NO_CHANGE│──→ COMPLETE (log recommendation, no apply)
    └─────────┘
         │ action == "APPLY"
         ▼
   ┌────────────┐
   │ VALIDATING  │  ──  7d / 30d / OOS windows
   └──────┬─────┘       PF ≥ 5%, bootstrap ≥ 60%
         │
    ┌────┴────┐
    │  FAIL    │──→ FAILED (lineage logged, no apply)
    └─────────┘
         │ PASS
         ▼
   ┌────────────┐
   │  APPLYING   │  ──  backup params.json → tunables.update()
   └──────┬─────┘       lineage + meta_log written
         │
         ▼
      COMPLETE
```

### Validation Gates (ALL must pass)

| Gate | Threshold |
|---|---|
| Profit Factor improvement | ≥ 5% in every window |
| Expectancy worsen | ≤ 2% in every window |
| Max Drawdown worsen | ≤ 10% in every window |
| Trade frequency drop | ≤ 20% in every window |
| Bootstrap (1000 resamples) | Candidate superior in ≥ 60% |

---

## File Layout

```
orc/
├── optimizer_config.json       # Static config (authority, model, thresholds)
├── optimizer_state.json        # Persisted state machine (auto, do not edit)
├── meta_log.jsonl              # Per-cycle audit trail
├── param_lineage.jsonl         # Every parameter change tracked
├── params_backup.json          # Auto backup before any apply (authority ≥ 2)
├── llm_optimizer.log           # Runtime log
└── llm_optimizer/
    ├── __init__.py              # run_optimizer_cycle() orchestrator
    ├── state_machine.py         # FSM: IDLE→BUILDING→QUERYING_LLM→VALIDATING→APPLYING→COMPLETE
    ├── summarizer.py            # Reads shadow trades → ≤800 token summary
    ├── llm_provider.py          # Ollama wrapper (temperature=0, seed=42)
    ├── validator.py             # Multi-window backtest + bootstrap
    ├── applier.py               # Apply or observe (based on authority level)
    └── README.md                # This file
```

---

## Environment Overrides

| Variable | Overrides |
|---|---|
| `ORC_OPT_LEVEL` | `authority_level` (0–3) |
| `ORC_OPT_MODEL` | `llm_model` (default: `mistral`) |
| `ORC_OPT_HOST` | Ollama URL (default: `http://localhost:11434`) |
| `ORC_OPT_COOLDOWN` | `cooldown_days` |
| `ORC_OPT_BOOTSTRAP` | `bootstrap_threshold` (0.0–1.0) |
| `ORC_OPT_MIN_TRADES` | `min_trades` |
| `ORC_OPT_MIN_DAYS` | `min_days` |

---

## Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/meta/optimize` | Trigger an optimizer cycle (bypasses cooldown) |
| `GET` | `/meta/status` | Current state, last run time, last recommendation |
| `GET` | `/meta/history?n=5` | Last N entries from meta_log.jsonl |
