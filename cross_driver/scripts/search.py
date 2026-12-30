"""Setup search with a style driver: A3's 'rlfix_noactor' agent (dcsrl.setup_agent) on the AC car at Monza, labels from dcsrl.jobs.

    set OCD_FIRST_LAP_DIR=<build copy>
    python scripts/search.py prepare [--procs 8]                       QSS rows + start batch (driver-independent), runs/search/prep_monza_<car preset>.json
    python scripts/search.py sigma  --driver D --base CKPT [--n 5] [--device cuda]     label of the default setup on n fine-tune seeds -> sigma_seed
    python scripts/search.py run    --driver D --base CKPT [--repeat 0] [--procs 8] [--device cuda]
    python scripts/search.py status --driver D [--repeat 0]

Budget and rules are A3's (rlsetup.a3.search): 48 evaluations = 6 batches of 8; batch 1 = the start batch, batches 2-5 = the agent
(incumbent re-driven after batches 2 and 4), batch 6 = the top 4 reliable setups by mean label on 2 more seeds; final pick = the
best mean over all labels among them. Seeds: 1000 + 100 repeat + j. A batch's 8 jobs run in parallel (--procs). Resumable: the
state is saved after each batch is planned and after its labels are told; finished jobs (result.json) are never re-run.
Output: runs/search/<driver>/<car preset>/jad-paper-v3/r<repeat>/ (state.json, agent_b<b>.pkl, jobs/).
"""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor
import json
import pickle
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dcsrl.paths import RUNS, configure  # noqa: E402

configure()
from dcsrl import jobs, problem, setup_agent as sa      # noqa: E402
from dcsrl import backend as sdb                         # noqa: E402
from rlsetup.a3 import search, baselines                 # noqa: E402

METHODS = (sa.METHOD, sa.METHOD_ACTOR, 'turbo')          # rlfix_style = actor slots on; turbo = A3's TuRBO-1 baseline (rlsetup.a3.baselines), same budget and rules

PREP = RUNS / 'search' / f'prep_monza_{sdb.car_preset_name()}.json'     # QSS rows + start batch belong to one car


def read(p):
    return json.loads(Path(p).read_text())


def write(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str))
    tmp.replace(p)


def dry_label(p, seed):
    """DRY RUN only (SEARCH_DRY_RUN=1): a fake driven label = QSS lap + 3 s + noise 0.1 s (seeded), unreliable when the QSS fails. Tests the
    runner's logic end to end without driving; never used for results (the run root gets a _dry suffix)."""
    q = problem.qss_one(p)
    if q is None:
        return {'label_s': None, 'reason': 'dry: QSS failed'}
    rng = __import__('numpy').random.default_rng(int(seed) * 7919 + int(1e6 * abs(sum(p))) % 7919)
    return {'label_s': float(q + 3. + 0.1 * rng.standard_normal()), 'reason': 'dry run'}


DRY = os.environ.get('SEARCH_DRY_RUN') == '1'


def run_jobs(specs, driver, base, procs, device):
    """specs [{'p', 'seed', 'out'}] -> results (same order), procs jobs at a time."""
    if DRY:
        return [dry_label(s['p'], s['seed']) for s in specs]

    def one(s):
        return jobs.run(driver, base, problem.setup_of(s['p']), s['seed'], s['out'], device=device)
    with ThreadPoolExecutor(max(1, procs)) as ex:
        return list(ex.map(one, specs))


def job_dir(rdir, j, p, seed):
    return rdir / 'jobs' / f"j{j:02d}_{problem.key_of(p)}_s{seed}"


# --- commands ---------------------------------------------------------------------------------------------------------------
def cmd_prepare(a):
    if PREP.exists() and not a.force:
        print(f'{PREP} exists (--force to rebuild)')
        return
    prep = problem.prepare(procs=a.procs)
    write(PREP, prep)
    print(f"QSS ref (default) {prep['qss_ref_s']:.3f} s; {prep['n_feasible']}/{prep['n_points']} Sobol points feasible")
    for s in prep['start']:
        print(f"  start {s['source']:12s} QSS {s['qss_s']:.3f} s  {s['setup_key']}")


def driver_run_dir(driver):
    return RUNS / 'search' / driver / sdb.car_preset_name() / jobs.STYLE_PROTOCOL


def sigma_path(driver):
    return driver_run_dir(driver) / ('sigma_dry.json' if DRY else 'sigma.json')


def cmd_sigma(a):
    identity = None if DRY else jobs.driver_identity(a.driver, a.base)
    d = p_of_default()
    out = driver_run_dir(a.driver) / 'sigma'
    seeds = [800 + i for i in range(a.n)]                     # outside the search seeds (1000 + ...)
    res = run_jobs([{'p': d, 'seed': s, 'out': out / f's{s}'} for s in seeds], a.driver, a.base, a.procs, a.device)
    labs = [r['label_s'] for r in res]
    ok = [x for x in labs if x is not None]
    sd = statistics.stdev(ok) if len(ok) >= 2 else None
    write(sigma_path(a.driver), {'labels': labs, 'reasons': [r['reason'] for r in res], 'seeds': seeds, 'sigma_seed_s': sd,
                                 'mean_s': statistics.mean(ok) if ok else None, 'base': str(a.base), 'k': jobs.K_STEPS,
                                 'driver_identity': identity, 'device': a.device})
    print(f'default setup labels {labs}; sigma_seed {sd}')


def p_of_default():
    return problem.p_of(problem.default_setup())


class Run:
    def __init__(self, driver, repeat, method=sa.METHOD):
        prefix = '' if method == sa.METHOD else f'{method}_'          # the setup agent keeps r<repeat>/; baselines <method>_r<repeat>/
        self.dir = driver_run_dir(driver) / (f'{prefix}r{repeat}' + ('_dry' if DRY else ''))
        self.path = self.dir / 'state.json'
        self.st = search.RunState.load(self.path) if self.path.exists() else search.RunState(method, repeat)
        if self.st.method != method:
            raise SystemExit(f'{self.path} belongs to method {self.st.method}, not {method}')
        self.agent = None

    def save(self):
        self.st.save(self.path)

    def save_agent(self, b, tag):
        (self.dir / f'agent_b{b}_{tag}.pkl').write_bytes(pickle.dumps(self.agent))

    def load_agent(self, b, tag, rt):
        self.agent = pickle.loads((self.dir / f'agent_b{b}_{tag}.pkl').read_bytes())
        if hasattr(self.agent, 'bind'):
            self.agent = self.agent.bind(rt)


def plan(run, b, prep, sigma, rt):
    st, r = run.st, run.st.repeat
    rec = st.batches.get(str(b))
    if rec is not None and rec.get('proposals') is not None:
        if 2 <= b <= 5:
            run.load_agent(b, 'proposed', rt)
        return rec['proposals']
    log, extra = {}, {}
    if b == 1:
        props = [{'p': s['p'], 'source': s['source']} for s in prep['start']]
    elif b < search.CONFIRM_BATCH:
        h = search.hand_over(st.evals, (b - 1) * search.BATCH)
        if h is None:
            raise SystemExit(f'no reliable setup after {(b - 1) * search.BATCH} evaluations')
        if b == 2 and st.method == 'turbo':
            run.agent = baselines.make_method('turbo', r, h['p'], sigma)
        elif b == 2:
            qrows = [{'p': x['p'], 'qss_s': x['qss_s'], 'q1': 0., 'setup_key': x['setup_key']} for x in prep['rows']]
            from rlsetup.a3 import qss3
            run.agent = sa.AGENTS[st.method](r, sigma, qss3.rows(qrows, prep['qss_ref_s'])).bind(rt)
        else:
            run.load_agent(b - 1, 'told', rt)
        run.agent.begin_batch(b, st.evals, h['p'])
        forced = run.agent.forced() if hasattr(run.agent, 'forced') else []           # as A3's runner (scripts/a3_search.py)
        acc, log = search.assemble_batch(run.agent.propose, st.evaluated_p(), h['p'], problem.feasible, forced=forced,
                                         dup_tol=getattr(run.agent, 'dup_tol', search.DUP_TOL))
        props = [{'p': x['p'], 'source': 'redrive' if x.get('redrive') else st.method, 'token': x['token'],
                  'repaired': x.get('repaired', False), 'redrive': x.get('redrive', False)} for x in acc]
        run.save_agent(b, 'proposed')
    else:
        x = None
        if st.method == 'turbo':                                   # A3: a baseline may add one extra candidate (TuRBO-1: none)
            run.load_agent(search.CONFIRM_BATCH - 1, 'told', rt)
            x = run.agent.confirmation_extra()
            if x is not None:
                x, info = search.repair(x, search.hand_over(st.evals, search.B - search.BATCH)['p'], problem.feasible)
                extra['xfavorite'] = {'p': x.tolist(), **info}
        conf = search.confirmation_setups(st.evals, search.B - search.BATCH, None if x is None else x.tolist())
        props = [{'p': c['p'], 'source': c['source']} for c in conf for _ in range(search.CONFIRM_SEEDS)]
        extra['confirm'] = [c['source'] for c in conf]
    j0 = (b - 1) * search.BATCH
    out = [{**x, 'p': [float(v) for v in x['p']], 'physical': [float(v) for v in x['p']], 'j': j0 + i, 'batch': b,
            'seed': search.eval_seed(r, j0 + i)} for i, x in enumerate(props)]
    st.batches[str(b)] = {'proposals': out, 'log': log, 'extra': extra, 'done': False,
                          'unused': [j for j in range(j0, j0 + search.BATCH) if j >= j0 + len(out)]}
    run.save()
    return out


def tell(run, b, props, results):
    st = run.st
    labels = []
    for x, res in zip(props, results):
        labels.append(res['label_s'])
        st.evals.append({'j': x['j'], 'batch': b, 'seed': x['seed'], 'p': x['p'], 'physical': x['physical'], 'key': problem.key_of(x['p']),
                         'label_s': res['label_s'], 'clean': res['reason'], 'source': x.get('source'), 'qss_s': None,
                         'det_lap2_s': res.get('det_lap2_s'), 'zone_D': res.get('zone_D'), 'repaired': x.get('repaired', False)})
    if 2 <= b <= 5:
        run.agent.observe(b, props, labels)
        run.save_agent(b, 'told')
    if b == search.CONFIRM_BATCH:
        fp = search.final_pick(st.evals, {problem.key_of(x['p']) for x in props})
        st.info['final_pick'] = fp and {k: fp[k] for k in ('key', 'p', 'mean_s', 'labels')}
        if fp:
            st.info['final_pick']['setup'] = problem.setup_of(fp['p']).to_dict()
    if b * search.BATCH >= st.budget:
        search.check_budget(st.evals, st.repeat, st.budget, [j for v in st.batches.values() for j in v.get('unused', [])])
    st.batches[str(b)]['done'] = True
    run.save()


def cmd_run(a):
    prep = read(PREP)
    path = sigma_path(a.driver)
    calibration = read(path) if path.exists() else {}
    sig = calibration.get('sigma_seed_s')
    if sig is None:
        raise SystemExit(f'no sigma_seed for {a.driver}: run  search.py sigma  first')
    identity = None if DRY else jobs.driver_identity(a.driver, a.base)
    if calibration.get('driver_identity') != identity or calibration.get('device') != a.device:
        raise SystemExit(f'{path} belongs to a different checkpoint, driver profile, or device; use a fresh calibration directory')
    rt = sa.runtime(problem.feasible, lambda ps: problem.qss_many(ps, a.procs), prep['qss_ref_s'],
                    control_s=calibration['mean_s'], a1=sa.load_a1(a.driver) if a.method == sa.METHOD_ACTOR else None)
    run = Run(a.driver, a.repeat, a.method)
    if run.path.exists() and (run.st.info.get('driver_identity') != identity or run.st.info.get('device') != a.device):
        raise SystemExit(f'{run.path} belongs to a different checkpoint, driver profile, or device; use another repeat')
    run.st.info['driver_identity'] = identity
    run.st.info['device'] = a.device
    run.st.info.setdefault('driver', a.driver)
    run.st.info.setdefault('base', str(a.base))
    run.st.info.setdefault('sigma_seed_s', sig)
    while (b := run.st.next_batch()) is not None:
        props = plan(run, b, prep, sig, rt)
        print(f'batch {b}: {len(props)} jobs', flush=True)
        specs = [{'p': x['p'], 'seed': x['seed'], 'out': job_dir(run.dir, x['j'], x['p'], x['seed'])} for x in props]
        results = run_jobs(specs, a.driver, a.base, a.procs, a.device)
        tell(run, b, props, results)
        best = search.hand_over(run.st.evals, len(run.st.evals))
        print(f"batch {b} done: labels {[r['label_s'] and round(r['label_s'], 3) for r in results]}; "
              f"incumbent {best and round(best['mean_s'], 3)}", flush=True)
    print('final pick:', json.dumps(run.st.info.get('final_pick'), indent=1))


def cmd_status(a):
    run = Run(a.driver, a.repeat, a.method)
    st = run.st
    print(f"{a.driver} r{a.repeat}: next batch {st.next_batch()}, {len(st.evals)} evaluations")
    for e in sorted(st.evals, key=lambda e: e['j']):
        lab = f"{e['label_s']:.3f}" if e['label_s'] is not None else '  -   '
        print(f"  j{e['j']:02d} b{e['batch']} {e['key']} {lab}  {e['source']}: {e['clean']}")
    if st.info.get('final_pick'):
        print('final pick', json.dumps(st.info['final_pick'], indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--procs', type=int, default=8)
    p.add_argument('--force', action='store_true')
    for name in ('sigma', 'run', 'status'):
        p = sub.add_parser(name)
        p.add_argument('--driver', required=True)
        p.add_argument('--repeat', type=int, default=0)
        if name in ('run', 'status'):
            p.add_argument('--method', choices=METHODS, default=sa.METHOD, help='search method (default: the setup agent)')
        p.add_argument('--procs', type=int, default=8)
        if name != 'status':
            p.add_argument('--device', default=jobs.DEFAULT_DEVICE, help='Torch device (cuda or cpu)')
            p.add_argument('--base', required=True, type=Path, help="the driver's base checkpoint on the v2 car (absolute path)")
        if name == 'sigma':
            p.add_argument('--n', type=int, default=5)
    a = ap.parse_args()
    {'prepare': cmd_prepare, 'sigma': cmd_sigma, 'run': cmd_run, 'status': cmd_status}[a.cmd](a)


if __name__ == '__main__':
    main()
