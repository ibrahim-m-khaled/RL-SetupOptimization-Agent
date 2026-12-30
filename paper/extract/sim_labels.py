"""Build paper/data/v2_labels.csv and paper/data/cross_v3.csv from the raw simulator job results (not public: 0.3 GB of
per-lap records). Both apply the paper's clean-lap rule: clean standard lap, every alternate start recorded, at least
seven of eight alternates clean; the label is the mean second-lap time of the clean alternates (dcsrl.jobs.label_style_free).

    python paper/extract/sim_labels.py <driver-conditioned-setup-rl> <dcsrl-v3-search>
"""
import csv, glob, json, sys
from pathlib import Path

V2_ROOT, V3_ROOT = map(Path, sys.argv[1:3])
DATA = Path(__file__).resolve().parents[1] / 'data'


def label(r):
    if r.get('returncode', 0) or not r.get('evaluated') or r.get('det_clean') is not True:
        return None, 0
    s = r.get('starts', [])
    if [x.get('index') for x in s] != list(range(r['n_starts'])):
        return None, 0
    laps = [x['lap2_s'] for x in s if x.get('clean') is True and isinstance(x.get('lap2_s'), (int, float)) and x['lap2_s'] > 0]
    return (sum(laps) / len(laps) if len(laps) >= 7 else None), len(laps)


def write(name, rows):
    with (DATA / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print(name, len(rows), 'rows')


# Original car: every setup the paper's 36 searches drove (agent, local policy, TuRBO, TuRBO-T; three runs, three drivers)
rows = []
for d in ('attacker_v2', 'real_a_v2', 'wide_v2'):
    root = V2_ROOT / 'runs/search' / d / 'ac_sf70h_v2/jad-v2-accept'
    xfer = V3_ROOT / 'runs/search' / d / 'ac_sf70h_v2/v2-xfer'
    lab = {}
    for f in glob.glob(str(root / '*/jobs/*/result.json')) + glob.glob(str(xfer / 'xfer_turbo_r[0-9]/jobs/*/result.json')):
        r = json.loads(Path(f).read_text())
        lab.setdefault(r.get('setup_digest'), label(r))
    turbo = 'turbo_long' if d == 'real_a_v2' else 'turbo_restart'
    runs = [root / f'{m}_r{i}' for m in ('critic_ppo', 'policy_reg', turbo) for i in range(3)] + [xfer / f'xfer_turbo_r{i}' for i in range(3)]
    keys = dict.fromkeys(e['key'] for p in runs for e in json.loads((p / 'state.json').read_text())['evals'][:200])
    for k in keys:
        v, n = lab[k]
        rows.append(dict(driver=d, key=k, clean_alternates=n, label_s='' if v is None else repr(v)))
write('v2_labels.csv', rows)

# Revised car: the default and 21 best setups of earlier searches, each driven by Drivers A-C (cross test, one machine)
cross = V3_ROOT / 'runs/search/cross_ac_sf70h_v3/jad-v2-accept'
rows = []
for x in json.loads((cross / 'cross.json').read_text()):
    row = dict(i=x['i'], found_by=x['found_by'], run=x['run'], key=x['key'])
    for d in ('attacker_v3', 'real_a_v3', 'wide_v3'):
        v, _ = label(json.loads((cross / 'jobs' / f"{d}_s{x['i']:02d}_{x['key']}" / 'result.json').read_text()))
        row[d] = '' if v is None else repr(v)
    rows.append(row)
write('cross_v3.csv', rows)
