"""Signal, state, ORC, and RL routes.

Extracted from server.py for safer surgical editing.
Uses lazy imports from state.py and server.py to avoid circular dependency —
dependencies are imported INSIDE each route function body,
so all modules are guaranteed to be fully loaded.
"""

import os
import json
import csv
import glob
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

from flask import Blueprint, jsonify, request
from telemetry import telemetry

signals_bp = Blueprint('signals', __name__)

# ── Cache for internal route state -------------------------------------------
_last_signals: dict = {}
_signals_cache = {"ts": 0, "data": None}  # module level for /signals response cache (5s TTL)

# Last known good response for resilient feed (return stale-ok if current compute hangs/slow)
_last_good = {"ts": 0, "data": None}

def _refresh_signals_bg():
    """Background refresh of the signals cache. Never blocks HTTP responses."""
    try:
        # Force the full compute path
        _signals_cache["ts"] = 0
        _last_good["ts"] = 0
        import requests
        requests.get("http://127.0.0.1:5000/signals?force_compute=1", timeout=45)
    except Exception as e:
        print("[signals] bg refresh error (ok if slow external APIs):", e)


# ── Pressure phrase engine ─────────────────────────────────────────────────
def _compute_pressure_phrase(signal_data):
    signals = signal_data.get('signals', {})
    timing = signal_data.get('timing', {})
    direction = signal_data.get('direction', 'WAIT')
    confidence = signal_data.get('confidence', 0)
    momentum = timing.get('momentum', 'FLAT') if isinstance(timing, dict) else 'FLAT'
    htf = signal_data.get('htf_bias', 'FLAT')
    cvd = signals.get('cvd', {});     cvd_dir = cvd.get('verdict', 'NEUTRAL')
    ob  = signals.get('orderbook', {}); ob_dir  = ob.get('verdict', 'NEUTRAL')
    mtf = signals.get('mtf', {});     mtf_dir = mtf.get('verdict', 'NEUTRAL')
    liqs = signals.get('liquidations', {})
    aligned_long  = sum(1 for s in [cvd_dir, ob_dir, mtf_dir] if s == 'LONG')
    aligned_short = sum(1 for s in [cvd_dir, ob_dir, mtf_dir] if s == 'SHORT')
    shadow = signal_data.get('shadow', {})
    dq = signal_data.get('dq_shadow', {})
    rl = signal_data.get('rl_shadow', {})
    sides = []
    if shadow.get('state') == 'holding': sides.append(shadow.get('direction',''))
    if dq.get('state') == 'holding': sides.append(dq.get('direction',''))
    if rl.get('state') == 'holding': sides.append(rl.get('direction',''))
    engines = [s for s in sides if s]
    engines_aligned = len(engines) if len(engines) >= 2 and len(set(engines)) == 1 else 0
    engine_side = engines[0] if engines_aligned and engines else ''
    if engines_aligned >= 2 and confidence > 0.40:
        return f'go now — {engines_aligned} engines {engine_side} 🔥'
    if engines_aligned >= 2:
        return f'{engines_aligned} engines {engine_side} — building'
    if direction == 'LONG' and momentum == 'UP' and cvd_dir == 'LONG':
        return 'momentum tracking up'
    if direction == 'SHORT' and momentum == 'DOWN' and cvd_dir == 'SHORT':
        return 'momentum tracking down'
    if direction == 'LONG' and momentum in ('FLAT', 'WAIT') and shadow.get('state') == 'holding':
        return 'long holding firm'
    if direction == 'SHORT' and momentum in ('FLAT', 'WAIT') and shadow.get('state') == 'holding':
        return 'short holding firm'
    if direction == 'LONG' and aligned_long >= 2 and htf == 'UP':
        return 'def a long brewing'
    if direction == 'SHORT' and aligned_short >= 2 and htf == 'DOWN':
        return 'def a short brewing'
    if direction == 'LONG' and cvd_dir == 'LONG' and momentum in ('FLAT', 'WAIT'):
        return 'looking like a flip ↑'
    if direction == 'SHORT' and cvd_dir == 'SHORT' and momentum in ('FLAT', 'WAIT'):
        return 'looking like a flip ↓'
    if direction == 'LONG' and liqs.get('verdict') == 'SHORT':
        return 'squeeze loading — shorts trapped'
    if direction == 'LONG' and momentum == 'DOWN':
        return 'momentum slowing… watch close'
    if direction == 'SHORT' and momentum == 'UP':
        return 'momentum reversing… watch close'
    if confidence < 0.20 and momentum == 'FLAT':
        return 'looking like it’s dying ☠'
    if cvd_dir == 'LONG' and cvd.get('confidence', 0) > 0.6:
        return f'CVD pumping — {ob_dir} OB'
    if cvd_dir == 'SHORT' and cvd.get('confidence', 0) > 0.6:
        return f'CVD dumping — {ob_dir} OB'
    if direction == 'LONG' and htf == 'UP':
        return 'HTF tailwind — waiting'
    if direction == 'SHORT' and htf == 'DOWN':
        return 'HTF headwind — waiting'
    if direction == 'WAIT':
        return 'waiting for signal' if confidence < 0.10 else 'amber — watching'
    return f'{direction.lower()} — {confidence*100:.0f}%'

# =============================================================================
# /signals  — main signal aggregation endpoint
# =============================================================================
@signals_bp.route('/signals')
def get_signals():
    # Late imports — server.py must be fully loaded first
    from state import (
        _advise, _append_audit, _htf_bias,
        signal_state, session_liq_average, price_history,
        detect_edge_fade,
        update_signal_state, calculate_momentum,
        get_size_tier,
        calculate_break_even, compute_conviction,
    )
    from signals.cvd_signal import generate as get_cvd_signal
    from signals.mtf_signal import generate as compute_mtf_signal
    from signals.timing_signal import generate as generate_timing_verdict
    from signals.narrative import generate as generate_narrative
    from state import state_io, shadow_feeder
    import tunables
    from api import coinglass
    from cache import get_funding, set_funding
    from signals import funding_signal, ob_signal, liq_signal, aggregator, oi_signal
    from logger import log_signal_update

    global _last_signals, _signals_cache, _last_good
    coins = ['BTC', 'ETH', 'SOL']
    now = time.time()

    force = bool(request.args.get('force_compute'))

    if not force:
        # Always serve fast (stale-while-revalidate). Never block the request thread on slow I/O.
        fresh_cache = _signals_cache.get("data") and (now - _signals_cache["ts"] < 15)
        if fresh_cache:
            return jsonify(_signals_cache["data"])

        last = _last_good.get("data")
        last_age = now - _last_good.get("ts", 0)
        if last and last_age < 180:
            if last_age > 5:
                threading.Thread(target=_refresh_signals_bg, daemon=True).start()
            return jsonify(last)

        # No usable data yet (cold start): return default instantly + kick bg compute
        # (RL reads merged in success path or separate UI tab to keep this instant)
        default = {
            "BTC": {"direction": "WAIT", "confidence": 0.0, "narrative": "[INITIALIZING]"},
            "ETH": {"direction": "WAIT", "confidence": 0.0, "narrative": "[INITIALIZING]"},
            "SOL": {"direction": "WAIT", "confidence": 0.0, "narrative": "[INITIALIZING]"},
        }
        threading.Thread(target=_refresh_signals_bg, daemon=True).start()
        return jsonify(default)

    # force_compute=1 path (bg refresh): do the real (potentially slow) work
    try:
        advice = _advise(state_io.load_state().get("market", {})) or {}
        advisor_coins = advice.get("coins", {}) if advice.get("ok") else {}
    except Exception as e:
        print(f"[signals] advisor unavailable: {e}")
        advisor_coins = {}
    _timings = {"orderbook_ms": [], "funding_ms": [], "liquidations_ms": [], "cvd_ms": [], "mtf_ms": []}

    all_signals = {}

    def _process_coin(coin):
        local_timings = {k: [] for k in _timings}
        try:
            _t0 = time.perf_counter()
            funding = get_funding(coin)
            if funding is None:
                funding = funding_signal.generate_funding_signal(coin)
                set_funding(coin, funding)
            _elapsed = (time.perf_counter() - _t0) * 1000.0
            local_timings["funding_ms"].append(_elapsed)
            telemetry.signal_time("funding", _elapsed)
            _t0 = time.perf_counter()
            ob = ob_signal.generate_ob_signal(coin)
            _elapsed = (time.perf_counter() - _t0) * 1000.0
            local_timings["orderbook_ms"].append(_elapsed)
            telemetry.signal_time("orderbook", _elapsed)
            _t0 = time.perf_counter()
            liq = liq_signal.generate_liq_signal(coin)
            _elapsed = (time.perf_counter() - _t0) * 1000.0
            local_timings["liquidations_ms"].append(_elapsed)
            telemetry.signal_time("liquidations", _elapsed)
            liq_clusters = coinglass.fetch_liq_clusters(coin)
            _t0 = time.perf_counter()
            cvd = get_cvd_signal(coin)
            _elapsed = (time.perf_counter() - _t0) * 1000.0
            local_timings["cvd_ms"].append(_elapsed)
            telemetry.signal_time("cvd", _elapsed)
            _t0 = time.perf_counter()
            mtf = compute_mtf_signal(coin)
            _elapsed = (time.perf_counter() - _t0) * 1000.0
            local_timings["mtf_ms"].append(_elapsed)
            telemetry.signal_time("mtf", _elapsed)
            oi = oi_signal.generate_oi_signal(coin, current_price=ob.get("support_level"))
            signals_dict = {"funding": funding, "orderbook": ob, "liquidations": liq,
                            "cvd": cvd, "mtf": mtf, "oi": oi}
            # ── Aggregate signals ──
            verdict, bias_dir, agg_conf = aggregator.aggregate_signals(
                [funding, ob, liq, cvd, mtf, oi])
            log_signal_update(coin, verdict, bias_dir, signals_dict)
            # ── Price and narrative ──
            mid_price = ob.get("support_level")
            if mid_price is None:
                if price_history[coin]:
                    mid_price = price_history[coin][-1]
            return coin, signals_dict, verdict, bias_dir, agg_conf, mid_price, local_timings, liq_clusters
        except Exception as e:
            print(f"[{coin}] error in parallel: {e}")
            import traceback; traceback.print_exc()
            return coin, {"funding": {}, "orderbook": {}, "liquidations": {}, "cvd": {}, "mtf": {}, "oi": {}}, "UNKNOWN", "WAIT", 0.0, None, local_timings, {}

    # Parallel per-coin to speed up the feed (I/O bound: HL + coinglass calls)
    try:
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = [executor.submit(_process_coin, coin) for coin in coins]
            for future in as_completed(futures):
                coin, signals_dict, verdict, bias_dir, agg_conf, mid_price, local_timings, liq_clusters = future.result()
                for k in _timings:
                    _timings[k].extend(local_timings.get(k, []))

                # Clean single post-processing block using signals_dict (no unbound vars, no dupes)
                liq_sig = signals_dict.get("liquidations", {}) or {}

                edge_fade = False
                edge_fade_flag = False
                narrative = f"{verdict} signal"
                try:
                    edge_fade = detect_edge_fade(coin, signals_dict)
                    narrative, edge_fade_flag = generate_narrative(verdict, bias_dir, signals_dict, liq_clusters, coin, edge_fade)
                except Exception as e:
                    print(f"[narrative] {coin}: {e}")
                    narrative = f"{verdict} signal (narrative unavailable)"
                    edge_fade_flag = edge_fade

                momentum = ("INSUFFICIENT", 0.0)
                try:
                    if mid_price and mid_price > 0:
                        momentum = calculate_momentum(coin, mid_price)
                except Exception:
                    pass

                liq_count = liq_sig.get("long_liq_count", 0) + liq_sig.get("short_liq_count", 0)
                timing_verdict, timing_emoji, timing_pulse = "neutral", "", 0
                try:
                    timing_verdict, timing_emoji, timing_pulse = generate_timing_verdict(
                        coin, verdict, liq_count, session_liq_average.get(coin), momentum)
                except Exception:
                    pass

                size_label, size_color = "micro", "#888"
                try:
                    size_label, size_color = get_size_tier(agg_conf)
                except Exception:
                    pass

                breakeven = None
                try:
                    breakeven = calculate_break_even(mid_price) if mid_price else None
                except Exception:
                    pass

                direction, confidence, signed_bias = verdict, round(agg_conf, 3), bias_dir
                try:
                    direction, confidence, signed_bias = compute_conviction(
                        verdict, bias_dir, signals_dict, advisor_coins.get(coin))
                except Exception:
                    pass

                htf_bias = "FLAT"
                try:
                    htf_bias = _htf_bias(coin)
                    if direction in ("LONG", "SHORT") and htf_bias != "FLAT":
                        aligned = (direction == "LONG" and htf_bias == "UP") or (direction == "SHORT" and htf_bias == "DOWN")
                        _tw = tunables.get("htf_tailwind", 1.15)
                        _hw = tunables.get("htf_headwind", 0.55)
                        confidence = round(min(1.0, confidence * _tw) if aligned else confidence * _hw, 3)
                except Exception:
                    pass

                shadow = {"state": "ok"}
                try:
                    if coin == "BTC":
                        shadow_feeder.update_btc_signal(direction, confidence)
                    shadow = shadow_feeder.step(coin, direction, confidence, mid_price, price_hist=list(price_history[coin]))
                except Exception as _se:
                    shadow = {"state": "error", "err": str(_se)}

                # RL shadow (orc RL on live candles, paper only). Independent book.
                rl_shadow = {"state": "off", "source": "rl"}
                dq_shadow = {"state": "off", "source": "dq"}
                try:
                    import tunables as _t
                    if _t.get("rl_shadow_enabled", True):
                        import rl_reader
                        r = rl_reader.read(coin)
                        if r.get("available"):
                            rl_dir = r.get("read", "WAIT")
                            rl_conf = float(r.get("confidence", 0.0) or 0.0)
                            rl_shadow = shadow_feeder.rl_step(coin, rl_dir, rl_conf, mid_price,
                                                              price_hist=list(price_history[coin]) if coin in price_history else None)

                        # DiffQuant shadow — runs on own isolated engine via dq_step
                        dq_r = rl_reader.dq_read(coin)
                        if dq_r.get("available"):
                            dq_dir = dq_r.get("read", "WAIT")
                            dq_conf = float(dq_r.get("confidence", 0.0) or 0.0)
                            dq_shadow = shadow_feeder.dq_step(coin, dq_dir, dq_conf, mid_price,
                                                               price_hist=list(price_history[coin]) if coin in price_history else None)
                            dq_shadow["dq_position"] = dq_r.get("position")
                        else:
                            dq_shadow = {"state": "dq_no_model", "source": "dq"}
                except Exception as _rle:
                    rl_shadow = {"state": "rl_error", "err": str(_rle), "source": "rl"}
                    dq_shadow = {"state": "dq_error", "err": str(_rle), "source": "dq"}

                try:
                    update_signal_state(coin, {
                        "direction": direction, "confidence": confidence,
                        "bias": signed_bias, "price": mid_price,
                        "signals": signals_dict, "narrative": narrative,
                        "momentum": momentum[1] if isinstance(momentum, (list, tuple)) else momentum,
                        "timing": timing_verdict,
                        "size_tier": size_label, "breakeven": breakeven, "conviction": confidence,
                        "liq_clusters": liq_clusters
                    })
                except Exception as e:
                    print(f"[{coin}] update error: {e}")

                _append_audit(coin, direction, confidence, signals_dict, shadow, mid_price or 0)

                all_signals[coin] = {
                    "shadow": shadow,
                    "rl_shadow": rl_shadow,
                    "dq_shadow": dq_shadow,
                    "pressure_phrase": _compute_pressure_phrase({
                    "direction": direction, "confidence": confidence, "signals": signals_dict,
                    "timing": timing_verdict, "htf_bias": htf_bias,
                    "shadow": shadow, "rl_shadow": rl_shadow, "dq_shadow": dq_shadow
                }),
                "verdict": verdict,
                    "direction": direction,
                    "confidence": confidence,
                    "htf_bias": htf_bias,
                    "bias": signed_bias,
                    "bias_dir": bias_dir,
                    "signals": signals_dict,
                    "narrative": narrative,
                    "edge_fade": edge_fade_flag,
                    "size_tier": {"label": size_label, "color": size_color},
                    "timing": {
                        "verdict": timing_verdict,
                        "emoji": timing_emoji,
                        "pulse": timing_pulse,
                        "momentum": momentum[0] if isinstance(momentum, (list, tuple)) else momentum,
                        "momentum_mag": momentum[1] if isinstance(momentum, (list, tuple)) else 0,
                    },
                    "liq_clusters": liq_clusters,
                    "mid_price": mid_price,
                    "break_even_move": breakeven,
                    "price": "N/A",
                }
    except Exception as e:
        print(f"[signals force] top level compute error: {e}")
        import traceback; traceback.print_exc()
        # fall through to still attempt to serve something

    _last_signals = all_signals
    _telemetry = {
        b: {
            "total_ms": round(sum(v), 2),
            "avg_ms":   round(sum(v) / max(1, len(v)), 2),
            "max_ms":   round(max(v), 2) if v else 0.0,
            "calls":    len(v),
        }
        for b, v in _timings.items()
    }
    result = {**all_signals, "telemetry_debug": _telemetry}
    _signals_cache["data"] = result
    _signals_cache["ts"] = time.time()
    _last_good["data"] = result
    _last_good["ts"] = time.time()
    return jsonify(result)


# =============================================================================
# /state  — market state
# =============================================================================
@signals_bp.route('/state')
def get_state():
    import state_io
    try:
        state_io.sync_market_from_feed()
    except Exception as e:
        print(f"[state] feed sync failed: {e}")
    state = state_io.load_state()
    market = state.get("market", {}) or {}
    if not market.get("trending"):
        agg = {}
        for w in market.get("whales", []):
            c = w.get("coin")
            if not c:
                continue
            a = agg.setdefault(c, {"buy": 0.0, "sell": 0.0, "n": 0})
            notional = float(w.get("notional", 0) or 0)
            is_buy = (str(w.get("side_label", "")).lower() == "buy") or (w.get("side") == "B")
            if is_buy:
                a["buy"] += notional
            else:
                a["sell"] += notional
            a["n"] += 1
        trending = []
        for c, a in agg.items():
            tot = a["buy"] + a["sell"]
            buy_pct = round(a["buy"] / tot * 100) if tot else 0
            trending.append({"coin": c, "whale_buy_pct": buy_pct, "trade_count": a["n"]})
        market["trending"] = trending
        state["market"] = market
    return jsonify(state)


# =============================================================================
# /shadow/state  — shadow trading state + RL reads
# =============================================================================
@signals_bp.route('/shadow/state')
def shadow_state():
    from state import shadow_feeder
    try:
        data = shadow_feeder.get_state()

        # Get RL reads for Tab 3
        rl_reads = {}
        try:
            import rl_reader
            for coin in ['BTC', 'ETH', 'SOL']:
                try:
                    read = rl_reader.read(coin)
                    if read.get('available'):
                        rl_reads[coin] = {
                            'direction': read.get('read', 'WAIT'),
                            'confidence': read.get('confidence', 0)
                        }
                    else:
                        rl_reads[coin] = {'direction': 'OFFLINE', 'confidence': 0}
                except Exception:
                    rl_reads[coin] = {'direction': 'ERROR', 'confidence': 0}
        except Exception:
            rl_reads = {'BTC': {'direction': 'OFFLINE', 'confidence': 0},
                        'ETH': {'direction': 'OFFLINE', 'confidence': 0},
                        'SOL': {'direction': 'OFFLINE', 'confidence': 0}}

        # Load all trades from shadow_trades*.csv files
        trade_history = []
        exit_reasons_str = "No trades recorded"
        conf_wr_str = "--"
        try:
            _panel_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
            orc_dir = os.path.join(_panel_root, 'orc')
            csv_files = glob.glob(os.path.join(orc_dir, 'shadow_trades*.csv'))
            all_rows = []
            for fpath in csv_files:
                try:
                    with open(fpath, 'r', encoding='utf-8') as f:
                        reader = csv.DictReader(f)
                        for row in reader:
                            if None in row:
                                continue  # skip malformed rows (extra cols)
                            all_rows.append(row)
                except Exception as _fe:
                    print(f"[shadow_state] error reading {fpath}: {_fe}")

            all_rows.sort(key=lambda x: x.get('ts', ''))

            # Build entry_ts map from jsonl (pair open→close by coin)
            entry_ts_map = {}
            try:
                jsonl_path = os.path.join(orc_dir, 'shadow_trades.jsonl')
                open_stack = {}
                with open(jsonl_path, encoding='utf-8') as _jf:
                    for _line in _jf:
                        try:
                            rec = json.loads(_line)
                            coin = rec.get('symbol', rec.get('coin', ''))
                            ts_j = rec.get('timestamp', '')
                            if not rec.get('is_close'):
                                open_stack.setdefault(coin, []).append(ts_j)
                            elif open_stack.get(coin):
                                entry_ts_map[(coin, ts_j)] = open_stack[coin].pop(0)
                        except Exception:
                            pass
            except Exception:
                pass

            for row in all_rows:
                key = (row.get('coin', ''), row.get('ts', ''))
                row['entry_ts'] = entry_ts_map.get(key, '')

            trade_history = all_rows[-5:][::-1] if all_rows else []

            total_closed = len(all_rows)
            if total_closed > 0:
                counts = Counter(r.get("reason", "unknown") for r in all_rows)
                exit_reasons_str = " · ".join(f"{k}: {counts[k]/total_closed*100:.0f}%" for k in sorted(counts.keys()))

            buckets = {"<0.5": [], "0.5-0.6": [], "0.6-0.7": [], ">=0.7": []}
            for r in all_rows:
                try:
                    conf = float(r.get("confidence", 0.0))
                    win = int(r.get("win", 0))
                    if conf < 0.5:
                        buckets["<0.5"].append(win)
                    elif conf < 0.6:
                        buckets["0.5-0.6"].append(win)
                    elif conf < 0.7:
                        buckets["0.6-0.7"].append(win)
                    else:
                        buckets[">=0.7"].append(win)
                except (ValueError, TypeError):
                    pass

            conf_wr_parts = []
            for k in ["<0.5", "0.5-0.6", "0.6-0.7", ">=0.7"]:
                v = buckets[k]
                if v:
                    wr = sum(v) / len(v) * 100
                    conf_wr_parts.append(f"{k}: {wr:.0f}% ({sum(v)}/{len(v)})")
                else:
                    conf_wr_parts.append(f"{k}: —")
            conf_wr_str = " · ".join(conf_wr_parts)

        except Exception as csv_err:
            print(f"[shadow_state] error compiling trade history: {csv_err}")

        data.update({
            'trade_history': trade_history,
            'rl_reads': rl_reads,
            'exit_reasons': exit_reasons_str,
            'conf_winrate': conf_wr_str
        })

        # --- RL shadow paper track record (separate ledger now that RL on shadow programme)
        rl_trade_history = []
        rl_exit_reasons_str = "No RL shadow trades recorded"
        rl_conf_wr_str = "--"
        try:
            _panel_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
            orc_dir = os.path.join(_panel_root, 'orc')
            rl_csv_files = glob.glob(os.path.join(orc_dir, 'rl_shadow_trades*.csv'))
            rl_all_rows = []
            for fpath in rl_csv_files:
                try:
                    with open(fpath, 'r', encoding='utf-8') as f:
                        reader = csv.DictReader(f)
                        for row in reader:
                            if None in row:
                                continue  # skip malformed rows (extra cols)
                            rl_all_rows.append(row)
                except Exception as _fe:
                    print(f"[shadow_state] error reading rl {fpath}: {_fe}")

            rl_all_rows.sort(key=lambda x: x.get('ts', ''))

            # entry_ts pairing for RL jsonl too (same structure)
            rl_entry_ts_map = {}
            try:
                rl_jsonl_path = os.path.join(orc_dir, 'rl_shadow_trades.jsonl')
                rl_open_stack = {}
                with open(rl_jsonl_path, encoding='utf-8') as _jf:
                    for _line in _jf:
                        try:
                            rec = json.loads(_line)
                            coin = rec.get('symbol', rec.get('coin', ''))
                            ts_j = rec.get('timestamp', '')
                            if not rec.get('is_close'):
                                rl_open_stack.setdefault(coin, []).append(ts_j)
                            elif rl_open_stack.get(coin):
                                rl_entry_ts_map[(coin, ts_j)] = rl_open_stack[coin].pop(0)
                        except Exception:
                            pass
            except Exception:
                pass

            for row in rl_all_rows:
                key = (row.get('coin', ''), row.get('ts', ''))
                row['entry_ts'] = rl_entry_ts_map.get(key, '')

            rl_trade_history = rl_all_rows[-5:][::-1] if rl_all_rows else []

            total_rl = len(rl_all_rows)
            if total_rl > 0:
                rl_counts = Counter(r.get("reason", "unknown") for r in rl_all_rows)
                rl_exit_reasons_str = " · ".join(f"{k}: {rl_counts[k]/total_rl*100:.0f}%" for k in sorted(rl_counts.keys()))

            rl_buckets = {"<0.5": [], "0.5-0.6": [], "0.6-0.7": [], ">=0.7": []}
            for r in rl_all_rows:
                try:
                    conf = float(r.get("confidence", 0.0))
                    win = int(r.get("win", 0))
                    if conf < 0.5:
                        rl_buckets["<0.5"].append(win)
                    elif conf < 0.6:
                        rl_buckets["0.5-0.6"].append(win)
                    elif conf < 0.7:
                        rl_buckets["0.6-0.7"].append(win)
                    else:
                        rl_buckets[">=0.7"].append(win)
                except (ValueError, TypeError):
                    pass

            rl_conf_wr_parts = []
            for k in ["<0.5", "0.5-0.6", "0.6-0.7", ">=0.7"]:
                v = rl_buckets[k]
                if v:
                    wr = sum(v) / len(v) * 100
                    rl_conf_wr_parts.append(f"{k}: {wr:.0f}% ({sum(v)}/{len(v)})")
                else:
                    rl_conf_wr_parts.append(f"{k}: —")
            rl_conf_wr_str = " · ".join(rl_conf_wr_parts)
        except Exception as rl_csv_err:
            print(f"[shadow_state] error compiling RL trade history: {rl_csv_err}")

        data['rl_trade_history'] = rl_trade_history
        data['rl_exit_reasons'] = rl_exit_reasons_str
        data['rl_conf_winrate'] = rl_conf_wr_str
        # Include RL shadow state (live candles, paper trading by orc RL)
        try:
            data['rl_shadow'] = shadow_feeder.get_rl_shadow_state()
        except Exception:
            data['rl_shadow'] = {"state": "unavailable"}

        # DQ shadow state (DiffQuant on own isolated engine)
        try:
            data['dq_shadow'] = shadow_feeder.get_dq_shadow_state()
        except Exception:
            data['dq_shadow'] = {"state": "unavailable"}

        # Directive 2: surface verification status at top level for dashboard
        # visibility (was already nested in data['rules']['verification_status']).
        try:
            from verify import store as _vs
            data['verification'] = {
                "rules": _vs.all_status(),
                "last_run": None,
                "backend": _vs.current_backend_name(),
            }
            if data['verification']['rules']:
                try:
                    first = next(iter(data['verification']['rules']))
                    data['verification']['last_run'] = (
                        data['verification']['rules'][first].get('last_verified'))
                except Exception:
                    pass
        except Exception as _ve:
            data['verification'] = {"error": str(_ve), "rules": {}}
        return jsonify(data)
    except Exception as e:
        print(f'[shadow/state] {e}')
        import traceback; traceback.print_exc()
        return jsonify({'error': str(e), 'traceback': traceback.format_exc(), 'equity': 0, 'session_pnl': 0,
                        'win_rate': 0, 'session_closed': 0, 'open_positions': {},
                        'open_context': {}, 'rules': {}, 'circuit_breaker': {},
                        'trade_history': [], 'rl_reads': {}, 'rl_shadow': {"state": "error"},
                        'exit_reasons': 'error', 'conf_winrate': 'error',
                        'rl_trade_history': [], 'rl_exit_reasons': 'error', 'rl_conf_winrate': 'error'}), 200


# =============================================================================
# /shadow/reset  — reset ALL shadow accounts to $10k, clear trade data
# =============================================================================
@signals_bp.route('/shadow/reset', methods=['POST'])
def shadow_reset():
    from state import shadow_feeder
    try:
        capital = (request.json or {}).get('capital', 10000.0) if request.is_json else 10000.0
        result = shadow_feeder.reset_all(initial_capital=float(capital))
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# =============================================================================
# /orc/resume  — resume trading after circuit breaker
# =============================================================================
@signals_bp.route('/orc/resume', methods=['POST'])
def orc_resume():
    from state import shadow_feeder
    try:
        shadow_feeder.resume_trading()
        return jsonify({'status': 'resumed'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# =============================================================================
# /rl/shadow/pause + /rl/shadow/resume  — direct control for the SECOND process
# Overseer (and future automation) can pause/resume RL shadow book independently.
# =============================================================================
@signals_bp.route('/rl/shadow/resume', methods=['POST'])
def rl_shadow_resume():
    from state import shadow_feeder
    try:
        return jsonify(shadow_feeder.resume_rl_shadow())
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@signals_bp.route('/rl/shadow/pause', methods=['POST'])
def rl_shadow_pause():
    from state import shadow_feeder
    try:
        reason = (request.json or {}).get('reason', 'manual') if request.is_json else 'manual'
        return jsonify(shadow_feeder.pause_rl_shadow(reason))
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# DQ shadow pause/resume
@signals_bp.route('/dq/shadow/resume', methods=['POST'])
def dq_shadow_resume():
    from state import shadow_feeder
    try:
        return jsonify(shadow_feeder.resume_dq_shadow())
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@signals_bp.route('/dq/shadow/pause', methods=['POST'])
def dq_shadow_pause():
    from state import shadow_feeder
    try:
        reason = (request.json or {}).get('reason', 'manual') if request.is_json else 'manual'
        return jsonify(shadow_feeder.pause_dq_shadow(reason))
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# =============================================================================
# /orc/read/<coin>  — ORC directional read
# =============================================================================
@signals_bp.route('/orc/read/<coin>')
def orc_read(coin):
    global _last_signals
    coin = coin.upper()
    from state import shadow_feeder
    try:
        sig = _last_signals.get(coin, {})
        state = shadow_feeder.get_state()
        ctx = (state.get('open_context') or {}).get(coin)
        sig_dir = sig.get('direction', 'WAIT')
        confidence = float(sig.get('confidence', 0.0) or 0.0)
        go_conf = getattr(shadow_feeder, 'GO_CONF', 0.55)
        if ctx:
            read = ctx.get('direction', 'WAIT')
        elif sig_dir in ('LONG', 'SHORT') and confidence >= go_conf:
            read = sig_dir
        else:
            read = 'WAIT'
        result = {
            'coin': coin,
            'read': read,
            'confidence': round(confidence, 4),
            'has_position': bool(ctx),
            'position_dir': ctx.get('direction') if ctx else None,
            'agrees': bool(read != 'WAIT' and read == sig_dir),
        }
        return jsonify(result)
    except Exception as e:
        return jsonify({'coin': coin, 'read': 'WAIT', 'confidence': 0,
                        'has_position': False, 'error': str(e)})


# =============================================================================
# /rl/read/<coin>  — RL reader
# =============================================================================
@signals_bp.route('/rl/read/<coin>')
def rl_read_route(coin):
    try:
        import rl_reader
        return jsonify(rl_reader.read(coin))
    except ImportError:
        return jsonify({"coin": coin.upper(), "read": "WAIT", "confidence": 0.0, "available": False})
    except Exception as e:
        return jsonify({"coin": coin.upper(), "read": "WAIT", "confidence": 0.0, "available": False, "error": str(e)})


# =============================================================================
# /rl/status  — RL model status
# =============================================================================
@signals_bp.route('/rl/status')
def rl_status_route():
    try:
        import rl_reader
        return jsonify(rl_reader.status())
    except Exception as e:
        return jsonify({"torch_installed": False, "loaded": False, "error": str(e)})


# =============================================================================
# /rl/training  — RL training state
# =============================================================================
@signals_bp.route('/rl/training')
def rl_training_route():
    try:
        import rl_reader
        return jsonify(rl_reader.training_state())
    except Exception as e:
        return jsonify({"error": str(e)})


# =============================================================================
# /rl/log  — RL recent log
# =============================================================================
@signals_bp.route('/rl/log')
def rl_log_route():
    try:
        import rl_reader
        return jsonify(rl_reader.recent_log())
    except Exception as e:
        return jsonify({"reads": [], "counts": {"LONG": 0, "SHORT": 0, "WAIT": 0}, "total": 0, "error": str(e)})


# =============================================================================
# /verify  — math-olympiad adversarial verifier (Directive 2)
#   GET  /verify            -> list rules + current status for each
#   GET  /verify/<rule_id>  -> single rule status + last run details
#   POST /verify/<rule_id>  -> run verifier on one rule (uses stub backend
#                              unless panel.verify.runner.set_backend(...) was
#                              called with a real LLM dispatcher)
#   POST /verify/all        -> run verifier on every rule in the ledger
# =============================================================================
@signals_bp.route('/verify', methods=['GET'])
def verify_list():
    try:
        from verify import runner as _vr, store as _vs
        rules = _vr.list_rules()
        summary = _vs.all_status()
        last_run = None
        if summary:
            try:
                first_key = next(iter(summary))
                last_run = summary[first_key].get("last_verified")
            except Exception:
                last_run = None
        return jsonify({
            "rules": rules,
            "summary": summary,
            "last_run": last_run,
            "backend": _vs.current_backend_name(),
        })
    except Exception as e:
        return jsonify({"error": str(e), "rules": [], "summary": {}}), 200


@signals_bp.route('/verify/<rule_id>', methods=['GET'])
def verify_get(rule_id):
    try:
        from verify import store as _vs
        status = _vs.rule_status(rule_id)
        return jsonify(status)
    except Exception as e:
        return jsonify({"error": str(e), "rule_id": rule_id}), 200


@signals_bp.route('/verify/<rule_id>', methods=['POST'])
def verify_run(rule_id):
    try:
        from verify import runner as _vr
        result = _vr.verify(rule_id)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e), "rule_id": rule_id,
                        "verdict": "UNVERIFIED"}), 200


@signals_bp.route('/verify/all', methods=['POST'])
def verify_run_all():
    try:
        from verify import runner as _vr
        results = _vr.verify_all()
        # Strip heavy fields (lemma, raw_files) for the API response.
        slim = {rid: {k: v for k, v in r.items()
                      if k not in ("lemma", "raw_files")}
                for rid, r in results.items()}
        return jsonify({"results": slim, "count": len(slim)})
    except Exception as e:
        return jsonify({"error": str(e), "results": {}}), 200


# =============================================================================
# /dq/state — DiffQuant shadow state
# =============================================================================
@signals_bp.route('/dq/state')
def dq_state():
    try:
        from state import shadow_feeder
        dq_data = shadow_feeder.get_dq_shadow_state()

        # Circuit breaker state from DQ shadow data
        cb = dq_data.get('circuit_breaker', {})
        dq_cb_paused = cb.get('paused', False)
        dq_cb_reason = cb.get('reason', '')

        dq_open_ctx = dq_data.get('open_context', {})

        # Build positions list
        positions = []
        for coin, ctx in dq_open_ctx.items():
            positions.append({
                'coin': coin,
                'side': ctx.get('side', '—'),
                'size': ctx.get('shares', ctx.get('size', 0)),
                'pnl': ctx.get('unrealized_pnl', ctx.get('pnl', 0)),
                'entry_price': ctx.get('entry_price', 0),
            })

        # Count closed trades
        closed_trades = []
        try:
            import json as _json, os as _os
            _log = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', 'orc', 'dq_shadow_trades.jsonl')
            if _os.path.exists(_log):
                with open(_log) as _f:
                    for _line in _f:
                        try:
                            rec = _json.loads(_line)
                            if rec.get('is_close'):
                                closed_trades.append(rec)
                        except: pass
        except: pass

        # Build trade history (last 20 closed trades)
        trade_history = []
        for t in closed_trades[-20:]:
            trade_history.append({
                'coin': t.get('symbol', t.get('coin', '?')),
                'side': t.get('side', '?'),
                'size': round(t.get('size', 0), 6),
                'price': t.get('price', 0),
                'pnl': round(t.get('pnl', 0), 2) if t.get('pnl') is not None else None,
                'ts': t.get('timestamp', ''),
            })

        return jsonify({
            'equity': dq_data.get('equity', 0),
            'total_trades': dq_data.get('trade_count', len(closed_trades)),
            'consec_losses': dq_data.get('consec_losses', 0),
            'cb_paused': dq_cb_paused,
            'cb_reason': dq_cb_reason,
            'positions': positions,
            'trade_history': trade_history,
        })
    except Exception as e:
        return jsonify({'error': str(e), 'equity': 0, 'total_trades': 0, 'consec_losses': 0, 'cb_paused': False, 'positions': []}), 200
