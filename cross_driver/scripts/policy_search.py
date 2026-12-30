"""Option 1: the style-conditioned setup policy fine-tuned with RL on the frozen driver's laps (dcsrl.setup_policy).

    set OCD_FIRST_LAP_DIR=<build copy>
    python scripts/policy_search.py run    --driver D --base CKPT [--variant base] [--repeat 0] [--budget 200] [--procs 8] [--device cpu]
    python scripts/policy_search.py status --driver D [--variant base] [--repeat 0]

Batch 1 = the start batch of search.py prepare (the same 8 setups as every method); then policy batches of 8 new setups until
--budget driven setups. Resumable (search.pkl after each batch). Variants: setup_policy.VARIANTS (base = Findings 18).
Output: runs/search/<driver>/<car preset>/jad-paper-v3/policy_r<repeat>/ (variant base), policy_<variant>_r<repeat>/ (others).
Seeds: 5000 + 1000 repeat + j (labels are deterministic; the seed only names the job).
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
from dcsrl import jobs, problem, style_critic as sc       # noqa: E402
from dcsrl import backend as sdb                          # noqa: E402
from dcsrl.setup_policy import PolicySearch, VARIANTS  # noqa: E402

PREP = RUNS / 'search' / f'prep_monza_{sdb.car_preset_name()}.json'
REPORT_AT = (48, 100, 200)


def run_dir(driver, repeat, variant='base', hb=False):
    name = 'policy' if variant == 'base' else f'policy_{variant}'
    if hb:                                          # fair history test (dcsrl.history_start): start from the history best H*
        from dcsrl.history_start import PREFIX
        name = PREFIX + name
    return RUNS / 'search' / driver / sdb.car_preset_name() / jobs.STYLE_PROTOCOL / f'{name}_r{repeat}'


def seed_of(repeat, j):
    return 5000 + 1000 * int(repeat) + int(j)


def feasible(setup):
    problem._init()
    from rlsetup.ac import car
    return bool(car.ground_contact(setup)['ok'])


def best_at(evals, n):
    rel = [e['label_s'] for e in evals[:n] if e['label_s'] is not None]
    return min(rel) if rel else None


def cmd_run(a):
    rdir = run_dir(a.driver, a.repeat, a.variant, a.hb)
    identity = jobs.driver_identity(a.driver, a.base)
    meta_path = rdir / 'meta.json'
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta['driver_identity'] != identity or meta['device'] != a.device:
            raise SystemExit(f'{rdir} belongs to a different checkpoint, driver profile, or device; use another repeat')
    state = sc.bundle().state(sc.TRACK, sc.driver_style(a.driver), None).numpy().reshape(1, -1)
    search = PolicySearch.load(rdir) if (rdir / 'search.pkl').exists() else PolicySearch(state.shape[1], 15, seed_of(a.repeat, 0),
                                                                                        VARIANTS[a.variant])

    def drive(setups):
        j0 = search.n_driven

        def one(i_s):
            i, s = i_s
            j = j0 + i
            out = rdir / 'jobs' / f'j{j:03d}_{s.digest()}_s{seed_of(a.repeat, j)}'
            return jobs.run(a.driver, a.base, s, seed_of(a.repeat, j), out, device=a.device)['label_s']
        with ThreadPoolExecutor(max(1, a.procs)) as ex:
            return list(ex.map(one, enumerate(setups)))

    search.bind(drive, feasible, state)
    rdir.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps({'variant': a.variant, 'driver': a.driver, 'base': str(a.base), 'driver_identity': identity, 'device': a.device,
                                     'state': state.tolist()}, indent=1))
    if not search.log:
        if a.hb:
            from dcsrl.history_start import preload
            preload(search, a.driver)
        else:
            prep = json.loads(PREP.read_text())
            search.start([(problem.setup_of(s['p']), s['source']) for s in prep['start']])
        search.save(rdir)
        print(f"batch 1: best {search.best()['label_s']:.3f}", flush=True)
    while search.n_driven < a.budget:
        b = len(search.log) + 1
        log = search.step(b)
        search.save(rdir)
        print(f"batch {b}: {log['n_new']} new ({log['n_infeasible']} infeasible skipped), labels "
              f"{[x and round(x, 3) for x in log['new_labels']]}; anchor {log['anchor_s']:.3f}; best {log['best_s']:.3f}; "
              f"driven {search.n_driven}", flush=True)
        if log['n_new'] == 0:
            print('no new setup found around the anchor: stop', flush=True)
            break
    status(search)


def status(search):
    ev = search.evals
    for n in REPORT_AT:
        if len(ev) >= n:
            pol = [e for e in ev[:n] if e['source'] == 'policy']
            print(f"after {n} driven: best {best_at(ev, n):.3f} s; policy setups drivable {sum(e['label_s'] is not None for e in pol)} / {len(pol)}")
    b = search.best()
    pol = [e for e in ev if e['source'] == 'policy']
    print(f"now ({len(ev)} driven): best {b['label_s']:.3f} s ({b['source']}, key {b['key']}); policy drivable "
          f"{sum(e['label_s'] is not None for e in pol)} / {len(pol)}")


def cmd_status(a):
    status(PolicySearch.load(run_dir(a.driver, a.repeat, a.variant, a.hb)))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--driver', required=True)
    r.add_argument('--base', required=True, type=Path)
    r.add_argument('--variant', choices=sorted(VARIANTS), default='base')
    r.add_argument('--repeat', type=int, default=0)
    r.add_argument('--budget', type=int, default=200)
    r.add_argument('--procs', type=int, default=8)
    r.add_argument('--device', default='cpu')
    r.add_argument('--hb', action='store_true', help='fair history test: start from the history best (dcsrl.history_start)')
    r.add_argument('--session', type=int, help='small-history test #1: history = one 48-lap session (implies --hb)')
    r.add_argument('--local', action='store_true', help='with --session: the session as driven again on this machine')
    s = sub.add_parser('status')
    s.add_argument('--driver', required=True)
    s.add_argument('--variant', choices=sorted(VARIANTS), default='base')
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
