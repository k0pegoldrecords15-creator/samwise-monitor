"""Market data routes — prices, ticker, whale flow, HTF, sparklines, fear-greed.

Extracted from server.py for safer surgical editing.
Uses lazy imports from server.py and api/ modules to avoid circular dependencies.
"""

import os
import json
import time

import requests
from flask import Blueprint, jsonify
from telemetry import telemetry
from api.hyperliquid import BASE_URL as _HL_URL

market_bp = Blueprint('market', __name__)

# ── Cache for internal route state -------------------------------------------
_htf_cache: dict = {}
_htf_cache_time: float = 0.0
_sparkline_cache: dict = {}
_sparkline_cache_time: float = 0.0
_market_meta_cache: dict = {}
_market_meta_cache_time: float = 0.0
_ticker_cache = []
_ticker_cache_time = 0
_prices_cache: dict = {}
_prices_cache_time = 0
_whale_cache: dict = {}
_whale_cache_time: float = 0.0
_hl_acct_cache: dict = {}
_hl_acct_time: float = 0.0
_fear_greed_cache: dict = {}
_fear_greed_cache_time: float = 0.0


# =============================================================================
# /fear-greed  — Fear & Greed Index
# =============================================================================
@market_bp.route('/fear-greed')
def get_fear_greed():
    global _fear_greed_cache, _fear_greed_cache_time
    now = time.time()
    if _fear_greed_cache and (now - _fear_greed_cache_time) < 60:
        return jsonify(_fear_greed_cache)
    from api import fear_greed
    result = fear_greed.fetch_fear_greed_index()
    _fear_greed_cache = result
    _fear_greed_cache_time = now
    return jsonify(result)


# =============================================================================
# /htf  — Higher-timeframe trend per coin
# =============================================================================
@market_bp.route('/htf')
def htf():
    global _htf_cache, _htf_cache_time
    now = time.time()
    if _htf_cache and (now - _htf_cache_time) < 60:
        return jsonify(_htf_cache)
    import market_data
    out = {}
    for coin in ['BTC', 'ETH', 'SOL']:
        row = {}
        for tf, cnt in (('1h', 8), ('4h', 7)):
            try:
                candles = market_data.get_cached_candles(coin, interval=tf, count=cnt)
                closes = [c['c'] for c in candles if c.get('c')]
                if len(closes) >= 2 and closes[0] > 0:
                    pct = (closes[-1] - closes[0]) / closes[0] * 100.0
                    d = 'LONG' if pct > 0.3 else 'SHORT' if pct < -0.3 else 'FLAT'
                    row[tf] = {'dir': d, 'pct': round(pct, 2)}
                else:
                    row[tf] = {'dir': 'FLAT', 'pct': 0.0}
            except Exception as e:
                row[tf] = {'dir': 'FLAT', 'pct': 0.0, 'err': str(e)}
        out[coin] = row
    _htf_cache = out
    _htf_cache_time = now
    return jsonify(out)


# =============================================================================
# /sparklines  — last 20 1m candle closes per coin
# =============================================================================
@market_bp.route('/sparklines')
def sparklines():
    global _sparkline_cache, _sparkline_cache_time
    now = time.time()
    if _sparkline_cache and (now - _sparkline_cache_time) < 60:
        return jsonify(_sparkline_cache)
    import market_data
    result = {}
    for coin in ['BTC', 'ETH', 'SOL']:
        try:
            candles = market_data.get_cached_candles(coin, interval='1m', count=20)
            result[coin] = [c['c'] for c in candles] if candles else []
        except Exception as e:
            print(f'[sparklines] {coin}: {e}')
            result[coin] = []
    _sparkline_cache = result
    _sparkline_cache_time = now
    return jsonify(result)


# =============================================================================
# /market-meta  — BTC dominance + OI
# =============================================================================
@market_bp.route('/market-meta')
def market_meta():
    global _market_meta_cache, _market_meta_cache_time
    now = time.time()
    if _market_meta_cache and (now - _market_meta_cache_time) < 120:
        return jsonify(_market_meta_cache)
    from api import hyperliquid
    result = {'btc_dom': None, 'oi': {}}
    try:
        with telemetry.track("api", "coingecko"):
            r = requests.get('https://api.coingecko.com/api/v3/global', timeout=6)
            r.raise_for_status()
            gd = r.json().get('data', {})
        dom = gd.get('market_cap_percentage', {}).get('btc')
        if dom is not None:
            result['btc_dom'] = round(float(dom), 1)
    except Exception as e:
        print(f'[market-meta] btc_dom: {e}')
    try:
        meta = hyperliquid.fetch_meta_and_contexts()
        telemetry.count("api", "hyperliquid")
        universe = meta[0].get('universe', [])
        ctxs = meta[1]
        oi_map = {}
        for i, asset in enumerate(universe):
            name = asset.get('name')
            if name in ('BTC', 'ETH', 'SOL') and i < len(ctxs):
                oi_raw = float(ctxs[i].get('openInterest', 0) or 0)
                price = float(ctxs[i].get('markPx', 0) or 0)
                oi_map[name] = round(oi_raw * price / 1_000_000, 1)
        result['oi'] = oi_map
    except Exception as e:
        print(f'[market-meta] oi: {e}')
    _market_meta_cache = result
    _market_meta_cache_time = now
    return jsonify(result)


# =============================================================================
# /ticker  — top 30 movers (excl. BTC/ETH/SOL)
# =============================================================================
@market_bp.route('/ticker')
def get_ticker():
    global _ticker_cache, _ticker_cache_time
    now = time.time()
    if _ticker_cache and (now - _ticker_cache_time) < 60:
        return jsonify(_ticker_cache)
    try:
        resp = requests.post(_HL_URL,
                             json={'type': 'metaAndAssetCtxs'}, timeout=6)
        resp.raise_for_status()
        payload = resp.json()
        telemetry.count("api", "hyperliquid")
        meta, ctxs = payload[0], payload[1]
        universe = meta.get('universe', [])
        exclude = {'BTC', 'ETH', 'SOL'}
        rows = []
        for u, ctx in zip(universe, ctxs):
            symbol = (u.get('name') or '').upper()
            if not symbol or symbol in exclude:
                continue
            mark = float(ctx.get('markPx', 0) or 0)
            prev = float(ctx.get('prevDayPx', 0) or 0)
            vol = float(ctx.get('dayNtlVlm', 0) or 0)
            if mark <= 0 or prev <= 0 or vol < 1_000_000:
                continue
            change_24h = (mark - prev) / prev * 100.0
            rows.append({
                'symbol': symbol,
                'change_24h': change_24h,
                'last_price': mark,
                'volume': vol,
            })
        rows.sort(key=lambda x: abs(x['change_24h']), reverse=True)
        _ticker_cache = rows[:30]
        _ticker_cache_time = now
        return jsonify(_ticker_cache)
    except Exception as e:
        print(f'[TICKER] Error: {e}')
        if _ticker_cache:
            return jsonify(_ticker_cache)
        return jsonify([]), 500


# =============================================================================
# /prices  — live mid price + 24h % for BTC/ETH/SOL
# =============================================================================
@market_bp.route('/prices')
def get_prices():
    global _prices_cache, _prices_cache_time
    now = time.time()
    if _prices_cache and (now - _prices_cache_time) < 15:
        return jsonify(_prices_cache)
    want = {'BTC', 'ETH', 'SOL'}
    try:
        resp = requests.post(_HL_URL,
                             json={'type': 'metaAndAssetCtxs'}, timeout=6)
        resp.raise_for_status()
        payload = resp.json()
        telemetry.count("api", "hyperliquid")
        meta, ctxs = payload[0], payload[1]
        out = {}
        for u, ctx in zip(meta.get('universe', []), ctxs):
            symbol = (u.get('name') or '').upper()
            if symbol not in want:
                continue
            mark = float(ctx.get('markPx', 0) or 0)
            prev = float(ctx.get('prevDayPx', 0) or 0)
            change_24h = (mark - prev) / prev * 100.0 if prev > 0 else 0.0
            out[symbol] = {'last_price': mark, 'change_24h': change_24h}
        _prices_cache = out
        _prices_cache_time = now
        return jsonify(out)
    except Exception as e:
        print(f'[PRICES] Error: {e}')
        if _prices_cache:
            return jsonify(_prices_cache)
        return jsonify({}), 500


# =============================================================================
# /whale-flow  — whale trade flow per coin
# =============================================================================
@market_bp.route('/whale-flow')
def get_whale_flow():
    global _whale_cache, _whale_cache_time
    now = time.time()
    if _whale_cache and (now - _whale_cache_time) < 30:
        return jsonify(_whale_cache)
    WHALE_USD = 50_000
    result = {}
    for coin in ('BTC', 'ETH', 'SOL'):
        try:
            with telemetry.track("api", "hyperliquid"):
                r = requests.post(_HL_URL,
                                  json={'type': 'trades', 'coin': coin}, timeout=5)
                trades = r.json() if r.status_code == 200 else []
            whale_buy = whale_sell = total = 0
            cvd_buy = cvd_sell = 0.0
            for t in trades[:200]:
                px = float(t.get('px', 0) or 0)
                sz = float(t.get('sz', 0) or 0)
                notional = px * sz
                total += 1
                side = t.get('side')
                if side == 'B':
                    cvd_buy += notional
                else:
                    cvd_sell += notional
                if notional >= WHALE_USD:
                    if side == 'B':
                        whale_buy += notional
                    else:
                        whale_sell += notional
            wt = whale_buy + whale_sell
            cvd_total = cvd_buy + cvd_sell
            cvd_pct = round(cvd_buy / cvd_total * 100, 1) if cvd_total > 0 else 50.0
            cvd_vote = 'LONG' if cvd_pct > 55 else 'SHORT' if cvd_pct < 45 else 'NEUTRAL'
            whale_buy_pct = round(whale_buy / wt * 100, 1) if wt > 0 else None
            result[coin] = {
                'whale_buy_pct': whale_buy_pct,
                'whale_vol_usd': round(wt, 0),
                'cvd_pct': cvd_pct,
                'cvd_vote': cvd_vote,
                'cvd_conf': round(abs(cvd_pct - 50) / 50, 2),
            }
        except Exception as e:
            print(f'[whale-flow] {coin}: {e}')
            result[coin] = {'whale_buy_pct': None, 'whale_vol_usd': None,
                            'cvd_pct': None, 'cvd_vote': 'NEUTRAL', 'cvd_conf': 0.0}
    _whale_cache = result
    _whale_cache_time = now
    return jsonify(result)


# =============================================================================
# /hl/account  — Hyperliquid account state + today's fills
# =============================================================================
@market_bp.route('/hl/account')
def hl_account():
    global _hl_acct_cache, _hl_acct_time
    now = time.time()
    if _hl_acct_cache and (now - _hl_acct_time) < 30:
        return jsonify(_hl_acct_cache)
    from api.hyperliquid import fetch_account_state, fetch_user_fills
    with telemetry.track("api", "hyperliquid"):
        state = fetch_account_state()
    with telemetry.track("api", "hyperliquid"):
        fills = fetch_user_fills(limit=50)
    today = time.strftime('%Y-%m-%d')

    def _fill_date(f):
        t = f.get('time')
        try:
            if isinstance(t, (int, float)):
                return time.strftime('%Y-%m-%d', time.localtime(t / 1000.0))
            return str(t)[:10]
        except Exception:
            return ''

    today_fills = [f for f in (fills or []) if _fill_date(f) == today]
    equity = float(state.get('marginSummary', {}).get('accountValue', 0) or 0)
    positions = []
    for ap in state.get('assetPositions', []):
        p = ap.get('position', ap) if isinstance(ap, dict) else {}
        try:
            szi = float(p.get('szi', 0) or 0)
        except Exception:
            szi = 0.0
        if szi == 0:
            continue
        positions.append({
            'coin': p.get('coin', ''),
            'dir': 'LONG' if szi > 0 else 'SHORT',
            'sz': round(abs(szi), 6),
            'entry': float(p.get('entryPx', 0) or 0),
            'upnl': float(p.get('unrealizedPnl', 0) or 0),
        })
    total_pnl = sum(float(f.get('closedPnl', 0) or 0) for f in today_fills)
    total_fees = sum(float(f.get('fee', 0) or 0) for f in today_fills)
    trades = []
    for f in reversed(today_fills):
        trades.append({
            'coin': f.get('coin', ''),
            'side': f.get('dir') or f.get('side', ''),
            'px': float(f.get('px', 0) or 0),
            'sz': float(f.get('sz', 0) or 0),
            'pnl': float(f.get('closedPnl', 0) or 0),
            'fee': float(f.get('fee', 0) or 0),
            'time': _fill_date(f) + ' ' + time.strftime('%H:%M:%S', time.localtime((f.get('time', 0) or 0) / 1000.0)),
        })
    result = {
        'equity': round(equity, 4),
        'today_pnl': round(total_pnl, 4),
        'today_fees': round(total_fees, 4),
        'trades_today': len(today_fills),
        'today_trades': len(today_fills),
        'positions': positions,
        'trades': trades,
    }
    _hl_acct_cache = result
    _hl_acct_time = now
    return jsonify(result)
