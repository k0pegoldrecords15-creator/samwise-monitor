"""
panel/training/ — Samwise RL training pipeline v2.

Replaces archived HXRMES training scripts.
Single source of truth: features.py is imported by both env.py (training)
and rl_reader.py (inference) to guarantee zero train/inference drift.

Files:
  features.py    — feature engine v2, 26 features
  env.py         — gymnasium environment (Hyperliquid 1h data)
  fetch_data.py  — data pipeline (bootstrap from archive DB + Hyperliquid)
  train.py       — PPO training script, outputs to panel/orc/rl_policy_{COIN}.zip
  data/          — JSONL cache written by fetch_data.py
"""
