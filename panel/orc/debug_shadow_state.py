"""Debug script to reproduce the /shadow/state route error."""
import sys, os, json, csv, glob, unittest
from collections import Counter

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Step 1: get_state
print("=== Step 1: shadow_feeder.get_state() ===")
from orc import shadow_feeder
try:
    data = shadow_feeder.get_state()
    print(f"OK - equity={data.get('equity')}, initial_capital={data.get('initial_capital')}")
except Exception as e:
    print(f"FAIL: {e}")
    import traceback; traceback.print_exc()
    sys.exit(1)

# Step 2: RL reads
print("\n=== Step 2: RL reads ===")
try:
    import rl_reader
    for coin in ['BTC', 'ETH', 'SOL']:
        try:
            read = rl_reader.read(coin)
            print(f"  {coin}: available={read.get('available')}")
        except Exception as e:
            print(f"  {coin}: FAIL - {e}")
except Exception as e:
    print(f"  rl_reader import FAIL: {e}")

# Step 3: CSV loading
print("\n=== Step 3: CSV loading ===")
orc_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)))
csv_files = glob.glob(os.path.join(orc_dir, 'shadow_trades*.csv'))
print(f"Found CSV files: {csv_files}")
all_rows = []
for fpath in csv_files:
    with open(fpath, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            all_rows.append(row)
print(f"Loaded {len(all_rows)} rows")

all_rows.sort(key=lambda x: x.get('ts', ''))
print("Sort OK")

# entry_ts_map
entry_ts_map = {}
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
print(f"entry_ts_map: {len(entry_ts_map)} entries")

for row in all_rows:
    key = (row.get('coin', ''), row.get('ts', ''))
    row['entry_ts'] = entry_ts_map.get(key, '')
print("entry_ts applied OK")

trade_history = all_rows[-5:][::-1] if all_rows else []
print(f"trade_history: {len(trade_history)} entries")

# Exit reasons
total_closed = len(all_rows)
if total_closed > 0:
    counts = Counter(r.get("reason", "unknown") for r in all_rows)
    print(f"exit_reasons OK: {dict(counts.most_common(5))}")

# Buckets with error checking
buckets = {"<0.5": [], "0.5-0.6": [], "0.6-0.7": [], ">=0.7": []}
for r in all_rows:
    conf_raw = r.get("confidence", "0.0")
    win_raw = r.get("win", "0")
    print(f"  Row conf={repr(conf_raw)}, win={repr(win_raw)}", end="")
    try:
        conf = float(conf_raw)
        win = int(win_raw)
        print(f" -> conf={conf}, win={win}")
        if conf < 0.5:
            buckets["<0.5"].append(win)
        elif conf < 0.6:
            buckets["0.5-0.6"].append(win)
        elif conf < 0.7:
            buckets["0.6-0.7"].append(win)
        else:
            buckets[">=0.7"].append(win)
    except (ValueError, TypeError) as ve:
        print(f" -> ERROR: {ve}")
print("Buckets OK")

# Step 4: RL shadow state
print("\n=== Step 4: get_rl_shadow_state() ===")
try:
    rl_st = shadow_feeder.get_rl_shadow_state()
    print(f"OK - rl_equity={rl_st.get('equity')}")
except Exception as e:
    print(f"FAIL: {e}")
    import traceback; traceback.print_exc()

# Step 5: Verification
print("\n=== Step 5: Verification ===")
try:
    from verify import store as _vs
    print(f"verify OK")
except Exception as e:
    print(f"FAIL: {e}")

print("\n=== ALL DONE ===")
