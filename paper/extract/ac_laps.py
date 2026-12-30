"""Build paper/data/ac_laps.csv from the raw Assetto Corsa drive records (not public: they hold game telemetry).

    python paper/extract/ac_laps.py <runs/ac/pc/drive>

One row per drive folder and start, from the start's last attempt:
  outcome          error (the harness lost the game or its telemetry), no_result, clean or not_clean (off track, spin, stall)
  lap2_s           timed second lap of a clean start
  neutral_moving_s longest stretch in neutral (AC gear 1) above 5 m/s, a harness fault when it exceeds 0.6 s
  always_neutral   the car never left neutral
A folder ending in _rep1 or _rep2 re-drives the starts its original lost to a fault.
"""
import csv, gzip, json, re, sys
from pathlib import Path

DRIVE = Path(sys.argv[1])
OUT = Path(__file__).resolve().parents[1] / 'data' / 'ac_laps.csv'
STARTS = ['standard'] + [f'alt{i}' for i in range(8)]
KEEP = re.compile(r'dcsrl_(00_default\w*|1[78]\d_\w+|19[0-46-9]_\w+|20\d_\w+|210_\w+|2[3-7]\d_\w+)$')    # the drives the paper uses


def gears(packets):
    longest, since, seen = 0.0, None, set()
    if not packets.exists():
        return None, None
    with gzip.open(packets, 'rt') as f:
        for line in f:
            x = json.loads(line)
            if 'event' in x:
                continue
            seen.add(x['actualGear'])
            if x['actualGear'] == 1 and x['speed'] > 5:
                since = x['timestamp_ac'] if since is None else since
                longest = max(longest, x['timestamp_ac'] - since)
            else:
                since = None
    return longest, seen == {1}


rows = []
for driver in ('attacker_v3', 'real_a_v3', 'r6b_v3'):
    for folder in sorted((DRIVE / driver).iterdir()):
        if not folder.is_dir() or not KEEP.match(folder.name):
            continue
        for start in STARTS:
            tries = sorted(folder.glob(f'{start}_try[0-9].json'))
            if not tries:
                continue
            j = json.loads(tries[-1].read_text())
            r = j.get('result') or {}
            outcome = 'error' if j.get('error') else 'no_result' if not r else 'clean' if r.get('clean') else 'not_clean'
            neutral, always = gears(tries[-1].with_name(tries[-1].stem + '_packets.jsonl.gz')) if outcome == 'not_clean' else (None, None)
            rows.append(dict(driver=driver, drive=folder.name, start=start, attempts=len(tries), outcome=outcome,
                             lap2_s=repr(float(r['lap2_s'])) if outcome == 'clean' else '',
                             neutral_moving_s='' if neutral is None else round(neutral, 3), always_neutral='' if always is None else int(always)))
with OUT.open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
print(len(rows), 'rows', len({r['drive'] for r in rows}), 'drives ->', OUT)
