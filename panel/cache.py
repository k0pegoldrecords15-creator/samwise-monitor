"""Thread-safe funding signal cache for signals.py."""
import threading, time

_cache: dict = {}
_lock = threading.Lock()
_TTL = 30

def get_funding(coin: str):
    with _lock:
        entry = _cache.get(coin)
        if entry and (time.time() - entry["ts"]) < _TTL:
            return entry["data"]
    return None

def set_funding(coin: str, data: dict):
    with _lock:
        _cache[coin] = {"data": data, "ts": time.time()}
