"""TuRBO-1 (A3's baseline, rlsetup.a3.baselines) past A3's 48-setup budget: the comparison with the RL setup policy at 100 / 200.

    set OCD_FIRST_LAP_DIR=<build copy>
    python scripts/turbo_long.py run    --driver D --base CKPT [--repeat 0] [--budget 200] [--procs 8] [--device cpu]
    python scripts/turbo_long.py status --driver D [--repeat 0]

Batches 1-5 are those of `search.py run --method turbo` (same start batch, optimiser seed, proposals and repair); after that more
TuRBO batches of 8 instead of A3's confirmation batch, until --budget driven setups (every setup driven once, as the policy).
No restart below L_min (A3 only flags it; logged). Labels are deterministic (same setup = same lap): a setup already driven in
turbo_r<repeat> reuses that label (source 'cache', no job). Seeds 20000 + 1000 repeat + j (they only name the job).
Output: runs/search/<driver>/<car preset>/jad-paper-v3/turbo_long_r<repeat>/ (state.json, search.pkl after each batch, jobs/).
"""
import argparse
import importlib.util
import json
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location('dcsrl_search_cli', ROOT / 'scripts' / 'search.py')
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)                     # configures paths; search.py's helpers (prep, sigma, driver dirs)

from dcsrl import jobs, problem                  # noqa: E402
from rlsetup.a3 import search, baselines         # noqa: E402

REPORT_AT = (48, 100, 200)


def run_dir(driver, repeat):
    return S.driver_run_dir(driver) / f'turbo_long_r{repeat}'


def seed_of(repeat, j):
    return 20000 + 1000 * int(repeat) + int(j)


def best_at(evals, n):
    rel = [e['label_s'] for e in evals[:n] if e['label_s'] is not None]
    return min(rel) if rel else None


def save(rdir, st):
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / 'search.pkl').write_bytes(pickle.dumps(st))
    out = {k: v for k, v in st.items() if k != 'agent'}
    out['turbo_log'] = st['agent'].log if st['agent'] is not None else []
    S.write(rdir / 'state.json', out)


def cmd_run(a):
    prep = S.read(S.PREP)
    cal = S.read(S.sigma_path(a.driver))
    identity = jobs.driver_identity(a.driver, a.base)
    if cal.get('driver_identity') != identity or cal.get('device') != a.device:
        raise SystemExit('sigma.json belongs to a different checkpoint, driver profile, or device')
    sig = cal['sigma_seed_s']
    rdir = run_dir(a.driver, a.repeat)
    if (rdir / 'search.pkl').exists():
        st = pickle.loads((rdir / 'search.pkl').read_bytes())
        if st['driver_identity'] != identity or st['device'] != a.device:
            raise SystemExit(f'{rdir} belongs to a different checkpoint, driver profile, or device')
    else:
        st = {'driver': a.driver, 'base': str(a.base), 'driver_identity': identity, 'device': a.device, 'repeat': a.repeat,
              'sigma_seed_s': sig, 'evals': [], 'batches': [], 'agent': None}
    old = S.driver_run_dir(a.driver) / f'turbo_r{a.repeat}' / 'state.json'
    cache = {e['key']: e for e in S.read(old)['evals']} if old.exists() else {}

    while len(st['evals']) < a.budget:
        evals = st['evals']
        b = len(st['batches']) + 1
        if b == 1:
            props, log = [{'p': s['p'], 'source': s['source']} for s in prep['start']], {}
        else:
            h = search.hand_over(evals, len(evals))
            if h is None:
                raise SystemExit('no reliable setup to centre on')
            if st['agent'] is None:
                st['agent'] = baselines.make_method('turbo', a.repeat, h['p'], sig)
            st['agent'].begin_batch(b, evals, h['p'])
            acc, log = search.assemble_batch(st['agent'].propose, [e['p'] for e in evals], h['p'], problem.feasible)
            props = [{'p': x['p'], 'source': 'turbo', 'repaired': x['repaired']} for x in acc]
        props = props[:a.budget - len(evals)]
        j0 = len(evals)
        for i, x in enumerate(props):
            x.update(j=j0 + i, key=problem.key_of(x['p']), seed=seed_of(a.repeat, j0 + i))

        def one(x):
            c = cache.get(x['key'])
            if c is not None:
                return {'label_s': c['label_s'], 'reason': c.get('clean'), 'cached_from': f"turbo_r{a.repeat} j{c['j']}"}
            out = S.job_dir(rdir, x['j'], x['p'], x['seed'])
            return jobs.run(a.driver, a.base, problem.setup_of(x['p']), x['seed'], out, device=a.device)
        with ThreadPoolExecutor(max(1, a.procs)) as ex:
            results = list(ex.map(one, props))
        labels = []
        for x, r in zip(props, results):
            labels.append(r['label_s'])
            evals.append({'j': x['j'], 'batch': b, 'seed': x['seed'], 'p': [float(v) for v in x['p']], 'physical': [float(v) for v in x['p']],
                          'key': x['key'], 'label_s': r['label_s'], 'clean': r.get('reason'), 'source': x['source'],
                          'repaired': x.get('repaired', False), 'cached_from': r.get('cached_from')})
        if b >= 2:
            st['agent'].observe(b, props, labels)
        tl = st['agent'].log[-1] if b >= 2 else {}
        st['batches'].append({'batch': b, 'log': log, 'n_cached': sum(r.get('cached_from') is not None for r in results),
                              'L_before': tl.get('L_before'), 'L_after': tl.get('L_after'), 'restart_needed': tl.get('restart_needed')})
        save(rdir, st)
        print(f"batch {b}: labels {[x and round(x, 3) for x in labels]} ({st['batches'][-1]['n_cached']} cached); "
              f"L {tl.get('L_after')}; best {best_at(evals, len(evals))}; driven {len(evals)}", flush=True)
    status(st)


def status(st):
    ev = st['evals']
    for n in REPORT_AT:
        if len(ev) >= n:
            t = [e for e in ev[8:n]]
            print(f"after {n} driven: best {best_at(ev, n):.3f} s; turbo setups drivable {sum(e['label_s'] is not None for e in t)} / {len(t)}")
    if st['batches'] and st['batches'][-1].get('restart_needed'):
        print('trust region below L_min (A3 TuRBO does not restart)')


def cmd_status(a):
    status(pickle.loads((run_dir(a.driver, a.repeat) / 'search.pkl').read_bytes()))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--driver', required=True)
    r.add_argument('--base', required=True, type=Path)
    r.add_argument('--repeat', type=int, default=0)
    r.add_argument('--budget', type=int, default=200)
    r.add_argument('--procs', type=int, default=8)
    r.add_argument('--device', default='cpu')
    s = sub.add_parser('status')
    s.add_argument('--driver', required=True)
    s.add_argument('--repeat', type=int, default=0)
    a = ap.parse_args()
    {'run': cmd_run, 'status': cmd_status}[a.cmd](a)


if __name__ == '__main__':
    main()
