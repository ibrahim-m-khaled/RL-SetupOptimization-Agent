"""TuRBO-1 as published (Eriksson et al., 2019) on the setup search: with restarts, and never driving the same setup twice.

    set OCD_FIRST_LAP_DIR=<build copy>; set DCSRL_CAR=configs/car_v2.json
    python scripts/turbo_restart.py run    --driver D --base CKPT [--repeat 0] [--budget 200] [--procs 8] [--device cpu]
    python scripts/turbo_restart.py status --driver D [--repeat 0]

scripts/turbo_long.py ran A3's TuRBO-1, which only flags a restart, and judged repeats in p space (two p's can snap to the
same click setup, which was then driven again). Two changes here, nothing else:
  * a proposal whose click setup was already driven is dropped (the RL setup policy does the same);
  * when the trust-region length falls below L_min, or the region holds no new setup, TuRBO-1 restarts: a Latin-hypercube
    design of 8 feasible setups over the whole box (repeated until 2 are drivable), then a new trust region of length L0
    whose GP sees only the setups of this restart.
Batch 1 = the same start batch as every method; the optimiser seed of the first trust region is A3's, so a repeat that never
repeats a setup or collapses is identical to turbo_long. Labels are deterministic (same setup = same lap): a setup that any
earlier run of this driver already drove reuses its label ('cached_from'); it still counts toward the budget.
Output: runs/search/<driver>/<car preset>/<protocol>/turbo_restart_r<repeat>/ (state.json, search.pkl, jobs/).
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '4')   # 20 Dec: cap BLAS threads before numpy loads; on the busy PC the GP fit of the history test
                                     # hung for 47+ min with every thread contending (Mac: 1 min). Speed only, same algorithm.
import argparse
import importlib.util
import json
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location('dcsrl_search_cli', ROOT / 'scripts' / 'search.py')
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)                     # configures paths; search.py's helpers (prep, sigma, driver dirs)

from dcsrl import jobs, problem                  # noqa: E402
from rlsetup.a3 import search, baselines         # noqa: E402

BATCH = search.BATCH
MIN_DRIVABLE_DESIGN = 2                          # a GP needs at least this many drivable setups of the new restart
REPORT_AT = (48, 100, 200)


def run_dir(driver, repeat, hb=False):
    from dcsrl.history_start import PREFIX       # hb: fair history test (dcsrl.history_start), start from the history best
    return S.driver_run_dir(driver) / f"{PREFIX if hb else ''}turbo_restart_r{repeat}"


def seed_of(repeat, j):
    return 40000 + 1000 * int(repeat) + int(j)


def known_labels(driver):
    """setup key -> (label_s, reason, run) from every finished run of this driver under this label rule."""
    out = {}
    for path in sorted(S.driver_run_dir(driver).glob('*/state.json')):
        st = json.loads(path.read_text())
        for e in st.get('evals', []):
            out.setdefault(e['key'], (e['label_s'], e.get('clean'), path.parent.name))
    return out


def assemble(propose, evals, incumbent, n=BATCH):
    """search.assemble_batch, plus: a proposal whose click setup was driven before (or is in this batch) is dropped.
    Returns fewer than n (possibly none) when MAX_PROPOSALS proposals hold no more new setups."""
    done = [np.asarray(e['p'], float) for e in evals]
    keys = {e['key'] for e in evals}
    acc, n_proposed, n_dup = [], 0, 0
    while len(acc) < n and n_proposed < search.MAX_PROPOSALS:
        for _, p in propose(n - len(acc)):
            n_proposed += 1
            q, info = search.repair(p, incumbent, problem.feasible)
            key = problem.key_of(q)
            if key in keys or search.is_duplicate(q, done) or search.is_duplicate(q, [a['p'] for a in acc]):
                n_dup += 1
                continue
            keys.add(key)
            acc.append({'p': [float(v) for v in q], 'key': key, 'source': 'turbo', 'repaired': info['repaired']})
            if len(acc) == n:
                break
    return acc, {'proposed': n_proposed, 'duplicates': n_dup}


def design(evals, restart, repeat, n=BATCH):
    """n new feasible click setups, Latin hypercube over the whole box (the initial design of a restart)."""
    from scipy.stats import qmc
    k = sum(1 for e in evals if e['source'] == 'design')
    gen = qmc.LatinHypercube(15, seed=100_000 * (int(repeat) + 1) + 1000 * int(restart) + k)
    keys = {e['key'] for e in evals}
    out = []
    while len(out) < n:
        for x in 2. * gen.random(64) - 1.:
            p = problem.p_of(problem.setup_of(x))
            key = problem.key_of(p)
            if key not in keys and problem.feasible(p):
                keys.add(key)
                out.append({'p': [float(v) for v in p], 'key': key, 'source': 'design', 'repaired': False})
                if len(out) == n:
                    break
    return out


def save(rdir, st):
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / 'search.pkl').write_bytes(pickle.dumps(st))
    S.write(rdir / 'state.json', {k: v for k, v in st.items() if k != 'agent'})


def cmd_run(a):
    prep = S.read(S.PREP)
    cal = S.read(S.sigma_path(a.driver))
    identity = jobs.driver_identity(a.driver, a.base)
    if cal.get('driver_identity') != identity or cal.get('device') != a.device:
        raise SystemExit('sigma.json belongs to a different checkpoint, driver profile, or device')
    sig = cal['sigma_seed_s']
    rdir = run_dir(a.driver, a.repeat, a.hb)
    hist = []
    if a.hb:                    # the GP of the first trust region also holds every history lap; history setups are never re-driven
        from dcsrl.history_start import history_best, turbo_history
        hist = turbo_history(a.driver)
        hb_setup, hb_label, _ = history_best(a.driver)
        hb_p = problem.p_of(hb_setup)
        assert problem.key_of(hb_p) == hb_setup.digest()
    if (rdir / 'search.pkl').exists():
        st = pickle.loads((rdir / 'search.pkl').read_bytes())
        if st['driver_identity'] != identity or st['device'] != a.device:
            raise SystemExit(f'{rdir} belongs to a different checkpoint, driver profile, or device')
    else:
        st = {'driver': a.driver, 'base': str(a.base), 'driver_identity': identity, 'device': a.device, 'repeat': a.repeat,
              'sigma_seed_s': sig, 'evals': [], 'batches': [], 'agent': None, 'restart': 0, 'designing': False}
    cache = known_labels(a.driver)
    if a.hb:
        from dcsrl.history_start import LOCAL, history_rows
        if LOCAL:                   # local history: reuse only this machine's labels (the session, driven again here)
            cache = {r['key']: (r['label_s'], None, 'local_relabel') for r in history_rows(a.driver)}

    while len(st['evals']) < a.budget:
        evals = st['evals']
        b = len(st['batches']) + 1
        segment = [e for e in evals if e['restart'] == st['restart']]
        log = {'restart': st['restart']}
        if b == 1 and a.hb:
            kind, props = 'start', [{'p': hb_p, 'key': problem.key_of(hb_p), 'source': 'history_best', 'repaired': False}]
        elif b == 1:
            kind, props = 'start', [{'p': s['p'], 'key': problem.key_of(s['p']), 'source': s['source'], 'repaired': False}
                                    for s in prep['start']]
        elif st['designing']:
            kind, props = 'design', design(evals, st['restart'], a.repeat)
        else:
            data = segment + (hist if st['restart'] == 0 else [])
            h = search.hand_over(data, None)        # None: all of this restart's setups (n would filter on the run-wide index j)
            if h is None:
                raise SystemExit('no reliable setup to centre on')
            if st['agent'] is None:
                seed_repeat = a.repeat if st['restart'] == 0 else 1000 * st['restart'] + a.repeat
                st['agent'] = baselines.make_method('turbo', seed_repeat, h['p'], sig)
            st['agent'].begin_batch(b, data, h['p'])
            kind = 'turbo'
            props, extra = assemble(st['agent'].propose, evals + hist, h['p'])
            log.update(extra)
            if not props:                                           # the trust region holds no new setup: restart now
                st.update(restart=st['restart'] + 1, designing=True, agent=None)
                print(f"restart {st['restart']}: the trust region holds no new setup", flush=True)
                continue
        props = props[:a.budget - len(evals)]
        j0 = len(evals)
        for i, x in enumerate(props):
            x.update(j=j0 + i, seed=seed_of(a.repeat, j0 + i))

        def one(x):
            c = cache.get(x['key'])
            if c is not None:
                return {'label_s': c[0], 'reason': c[1], 'cached_from': c[2]}
            out = S.job_dir(rdir, x['j'], x['p'], x['seed'])
            return jobs.run(a.driver, a.base, problem.setup_of(x['p']), x['seed'], out, device=a.device)
        with ThreadPoolExecutor(max(1, a.procs)) as ex:
            results = list(ex.map(one, props))
        labels = [r['label_s'] for r in results]
        for x, r in zip(props, results):
            evals.append({'j': x['j'], 'batch': b, 'seed': x['seed'], 'p': x['p'], 'physical': x['p'], 'key': x['key'],
                          'label_s': r['label_s'], 'clean': r.get('reason'), 'source': x['source'], 'repaired': x['repaired'],
                          'cached_from': r.get('cached_from'), 'restart': st['restart']})
        if kind == 'turbo':
            st['agent'].observe(b, props, labels)
            tl = st['agent'].log[-1]
            log.update(L_before=tl['L_before'], L_after=tl['L_after'])
            if tl['restart_needed']:
                st.update(restart=st['restart'] + 1, designing=True, agent=None)
        elif kind == 'design':
            drivable = sum(e['label_s'] is not None for e in evals if e['restart'] == st['restart'])
            st['designing'] = drivable < MIN_DRIVABLE_DESIGN
        best = min((e['label_s'] for e in evals if e['label_s'] is not None), default=None)
        st['batches'].append({'batch': b, 'kind': kind, 'n_cached': sum(r.get('cached_from') is not None for r in results), **log})
        save(rdir, st)
        print(f"batch {b} [{kind}, restart {log['restart']}]: labels {[x and round(x, 3) for x in labels]} "
              f"({st['batches'][-1]['n_cached']} cached); L {log.get('L_after')}; best {best:.3f}; driven {len(evals)}", flush=True)
    status(st)


def status(st):
    ev = st['evals']
    for n in REPORT_AT:
        if len(ev) >= n:
            rel = [e['label_s'] for e in ev[:n] if e['label_s'] is not None]
            print(f"after {n} driven: best {min(rel):.3f} s; drivable {sum(e['label_s'] is not None for e in ev[8:n])} / {n - 8}")
    print(f"{len(ev)} driven, {len({e['key'] for e in ev})} distinct, {st['restart']} restarts, "
          f"{sum(e.get('cached_from') is not None for e in ev)} labels reused")


def cmd_status(a):
    status(pickle.loads((run_dir(a.driver, a.repeat, a.hb) / 'search.pkl').read_bytes()))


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
    r.add_argument('--hb', action='store_true', help='fair history test: start from the history best (dcsrl.history_start)')
    r.add_argument('--session', type=int, help='small-history test #1: history = one 48-lap session (implies --hb)')
    r.add_argument('--local', action='store_true', help='with --session: the session as driven again on this machine')
    s = sub.add_parser('status')
    s.add_argument('--driver', required=True)
    s.add_argument('--repeat', type=int, default=0)
    s.add_argument('--hb', action='store_true')
    s.add_argument('--session', type=int)
    s.add_argument('--local', action='store_true')
    a = ap.parse_args()
    if getattr(a, 'session', None) is not None:        # before dcsrl.history_start is imported (it reads the session once)
        import os
        os.environ['DCSRL_HISTORY_SESSION'] = str(a.session)
        if getattr(a, 'local', False):
            os.environ['DCSRL_HISTORY_LOCAL'] = '1'
        a.hb = True
    {'run': cmd_run, 'status': cmd_status}[a.cmd](a)


if __name__ == '__main__':
    main()
