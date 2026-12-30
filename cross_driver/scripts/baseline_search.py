"""Standard optimiser baselines (dcsrl.baselines): CMA-ES, Optuna TPE, uniform random. No other driver's laps.

    set OCD_FIRST_LAP_DIR=<build copy>; set DCSRL_CAR=configs/car_v2.json
    python scripts/baseline_search.py run    --driver D --base CKPT --variant cma|tpe|uniform [--repeat 0] [--budget 200] [--procs 8]
    python scripts/baseline_search.py status --driver D --variant V [--repeat 0]

Same start batch, seeds (5000 + 1000 repeat + j), budget and label rule as policy_search.py. Settings: dcsrl/baselines.py. A CMA-ES
generation can bring fewer than 8 new setups, so its last batch may pass the budget; every comparison reads the first 200 only.
Output runs/search/<driver>/<car>/<protocol>/<variant>_r<repeat>/.
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from dcsrl.paths import RUNS, configure  # noqa: E402

configure()
from dcsrl import jobs, problem                                       # noqa: E402
from dcsrl import backend as sdb                                      # noqa: E402
from dcsrl.baselines import ARMS, BaselineSearch  # noqa: E402
from dcsrl import ocd_critic as oc  # noqa: E402
from policy_search import PREP, feasible, seed_of, status            # noqa: E402


def run_dir(driver, repeat, variant, hb=False):
    from dcsrl.history_start import PREFIX
    name = (PREFIX if hb else '') + variant          # hb: fair history test (dcsrl.history_start), start from the history best
    return RUNS / 'search' / driver / sdb.car_preset_name() / jobs.STYLE_PROTOCOL / f'{name}_r{repeat}'


def cmd_run(a):
    if a.hb and a.variant != 'cma':
        raise SystemExit('--hb is the fair history test: only for cma')
    rdir = run_dir(a.driver, a.repeat, a.variant, a.hb)
    identity = jobs.driver_identity(a.driver, a.base)
    meta_path = rdir / 'meta.json'
    if meta_path.exists() and json.loads(meta_path.read_text())['driver_identity'] != identity:
        raise SystemExit(f'{rdir} belongs to a different checkpoint or driver profile; use another repeat')
    if (rdir / 'search.pkl').exists():
        search = BaselineSearch.load(rdir)
    else:
        search = BaselineSearch(a.variant, seed_of(a.repeat, 0), oc.default_label(a.driver))
        if a.hb:
            from dcsrl.history_start import cma_stds
            search.cma_stds = cma_stds(a.driver).tolist()

    def drive(setups):
        j0 = search.n_driven

        def one(i_s):
            i, s = i_s
            j = j0 + i
            out = rdir / 'jobs' / f'j{j:03d}_{s.digest()}_s{seed_of(a.repeat, j)}'
            return jobs.run(a.driver, a.base, s, seed_of(a.repeat, j), out, device=a.device)['label_s']
        with ThreadPoolExecutor(max(1, a.procs)) as ex:
            return list(ex.map(one, enumerate(setups)))

    search.bind(drive, feasible, [0.])
    rdir.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps({'variant': a.variant, 'driver': a.driver, 'base': str(a.base), 'driver_identity': identity,
                                     'device': a.device}, indent=1))
    if not search.log:
        if a.hb:
            from dcsrl.history_start import preload
            preload(search, a.driver)
        else:
            prep = json.loads(PREP.read_text())
            search.start([(problem.setup_of(s['p']), s['source']) for s in prep['start']])
        search.save(rdir)
        print(f"batch 1: best {search.best()['label_s']:.3f}", flush=True)
    empty = 0
    while search.n_driven < a.budget:
        b = len(search.log) + 1
        log = search.step(b)
        search.save(rdir)
        extra = f", sigma {log['sigma']:.3f}, restarts {log['restarts']}" if 'sigma' in log else ''
        print(f"batch {b}: {log['n_new']} new ({log['n_infeasible']} infeasible skipped, {log['n_draws']} draws), labels "
              f"{[x and round(x, 3) for x in log['new_labels']]}{extra}; best {log.get('best_s') or float('nan'):.3f}; driven {search.n_driven}", flush=True)
        empty = 0 if log['n_new'] else empty + 1
        if empty >= 200:
            print('no new setup in 200 batches: stop', flush=True)
            break
    status(search)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--driver', required=True)
    r.add_argument('--base', required=True, type=Path)
    r.add_argument('--variant', choices=ARMS, required=True)
    r.add_argument('--repeat', type=int, default=0)
    r.add_argument('--budget', type=int, default=200)
    r.add_argument('--procs', type=int, default=8)
    r.add_argument('--device', default='cpu')
    r.add_argument('--hb', action='store_true', help='fair history test: start from the history best (dcsrl.history_start)')
    r.add_argument('--session', type=int, help='small-history test #1: history = one 48-lap session (implies --hb)')
    r.add_argument('--local', action='store_true', help='with --session: the session as driven again on this machine')
    s = sub.add_parser('status')
    s.add_argument('--driver', required=True)
    s.add_argument('--variant', choices=ARMS, required=True)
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
    if a.cmd == 'run':
        cmd_run(a)
    else:
        status(BaselineSearch.load(run_dir(a.driver, a.repeat, a.variant, a.hb)))


if __name__ == '__main__':
    main()
