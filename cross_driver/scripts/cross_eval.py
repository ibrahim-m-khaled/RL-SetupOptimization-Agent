"""Cross table: the best setup of every search run, driven by every driver (does the best setup depend on driving style?).

    set OCD_FIRST_LAP_DIR=<build copy>; set DCSRL_CAR=configs/car_v2.json
    python scripts/cross_eval.py --drivers attacker_v2=CKPT real_a_v2=CKPT [--procs 8] [--device cpu]

Setups: the fastest drivable setup of each policy_reg_r* and turbo_long_r* run of each driver, plus the default setup. Every driver
drives every setup once (labels are deterministic; seed 30000 + i only names the job). Output runs/search/cross_<car>/<protocol>/
(jobs/, cross.json).
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dcsrl.paths import RUNS, configure  # noqa: E402

configure()
from dcsrl import jobs, problem                    # noqa: E402
from dcsrl import backend as sdb                    # noqa: E402
from dcsrl.setup_policy import PolicySearch         # noqa: E402
from rlsetup.ac.knobs import ACSetup                # noqa: E402


def run_root(driver):
    return RUNS / 'search' / driver / sdb.car_preset_name() / jobs.STYLE_PROTOCOL


def best_setups(driver):
    out = []
    for d in sorted(run_root(driver).glob('*_r?')):
        st = json.loads((d / 'state.json').read_text())
        rel = [e for e in st['evals'] if e.get('label_s') is not None]
        if not rel:
            continue
        b = min(rel, key=lambda e: e['label_s'])
        if 'p' not in b:                    # policy_* and critic_* runs keep their setups in search.pkl (TuRBO evals carry p)
            setup = ACSetup.from_dict(PolicySearch.load(d).setups[b['key']])
        else:
            setup = problem.setup_of(b['p'])
        out.append({'found_by': driver, 'run': d.name, 'own_label_s': b['label_s'], 'setup': setup})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--drivers', nargs='+', required=True, help='name=checkpoint')
    ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--prefixes', nargs='+', default=None, help='only the runs whose name starts with one of these (default: every run)')
    ap.add_argument('--name', default=None, help='output folder under runs/search (default: cross_<car>)')
    a = ap.parse_args()
    drivers = dict(x.split('=', 1) for x in a.drivers)
    setups = [{'found_by': 'default', 'run': 'default', 'own_label_s': None, 'setup': problem.default_setup()}]
    for d in drivers:
        setups += [s for s in best_setups(d) if a.prefixes is None or s['run'].startswith(tuple(a.prefixes))]
    out_dir = RUNS / 'search' / (a.name or f'cross_{sdb.car_preset_name()}') / jobs.STYLE_PROTOCOL
    specs = [(drv, i, s) for drv in drivers for i, s in enumerate(setups)]

    def one(x):
        drv, i, s = x
        job = out_dir / 'jobs' / f'{drv}_s{i:02d}_{s["setup"].digest()}'
        r = jobs.run(drv, Path(drivers[drv]).resolve(), s['setup'], 30000 + i, job, device=a.device)
        return {'driver': drv, 'i': i, 'label_s': r['label_s'], 'reason': r.get('reason')}
    with ThreadPoolExecutor(a.procs) as ex:
        res = list(ex.map(one, specs))
    table = [{'i': i, 'found_by': s['found_by'], 'run': s['run'], 'key': s['setup'].digest(), 'own_label_s': s['own_label_s'],
              'setup': s['setup'].to_dict(), 'laps': {r['driver']: r['label_s'] for r in res if r['i'] == i},
              'reasons': {r['driver']: r['reason'] for r in res if r['i'] == i}} for i, s in enumerate(setups)]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'cross.json').write_text(json.dumps(table, indent=1, default=float))
    names = list(drivers)
    print(f"{'setup':32s} " + ' '.join(f'{n:>12s}' for n in names))
    for t in table:
        print(f"{t['found_by'] + ' ' + t['run']:32s} " + ' '.join(f"{t['laps'][n]:12.3f}" if t['laps'][n] else f"{'crash/out':>12s}" for n in names))


if __name__ == '__main__':
    main()
