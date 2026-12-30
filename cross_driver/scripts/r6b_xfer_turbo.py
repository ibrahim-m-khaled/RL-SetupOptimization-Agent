"""TuRBO-T on R6b (Ibrahim, 24 Dec 2026: "Prepare the isolated R6b TuRBO-T adapter with the same source dataset available to RL").

EXPLORATORY, NOT LAUNCHED: no simulator run without Ibrahim's approval. Isolated: this untracked file only (no tracked file changes),
its own run folders runs/search/r6b_v3/ac_sf70h_v3/r6b-clean/r6b_xfer_turbo_r<K>/ and work folder runs/r6b_xfer/.

What it runs: the R6b TuRBO baseline's loop (scripts/turbo_restart.py cmd_run without --hb: the 8 shared start setups as batch 1,
then TuRBO-1 batches of 8, restarts, Latin-hypercube designs, label reuse, budget 48, optimiser seed repeat + 1, job seeds
40000 + 1000 repeat + j) with the frozen TuRBO-T changes of dcsrl/turbo_transfer.py (imported unchanged), exactly as
scripts/turbo_transfer.py applies them to the history test:
  * the GP of the first trust region (restart 0) also holds every DRIVABLE row of the corrected RL's critic data (3,979 of the
    5,136 rows of attacker_v3, real_a_v3, wide_v3 under clean7; data hash checked = the RL runs' meta.json hash 7cfcafc08ad8a2f6),
    each placed on R6b's default by per-driver default centring: y = D_R6b - (D_source - lap_source);
  * that GP learns one noise variance (FastMaternGP); the trust-region centre is R6b's best measured lap; a source setup may be
    proposed (it has no R6b label); later restarts see only their own R6b laps.
The only R6b-specific inputs: D_R6b = 86.2791587829252 s (the r6b-clean default label, the start batch's j 0; dcsrl.ocd_critic.
default_label has no R6b value under clean7, so it is supplied here for R6b only), no session history (R6b has none: the RL runs
with history=False too), and the run / job folders.
Same as every R6b arm: frozen 3.4M checkpoint (dcsrl.r6b_job: r6b-clean label, 8 alternate starts, >= 7 clean), the 8 start setups,
48 evaluations, 8 jobs in parallel, an undrivable setup is a None label that counts, deterministic labels reused from any saved R6b
run ('cached_from'; reuse never informs a pick).
Execution detail (24 Dec, no change to the algorithm): this process runs Apple Accelerate on ONE thread so the GP fits are
bit-reproducible and a resumed search continues exactly as an uninterrupted one; the drive jobs keep their own environment (see the
comment at the imports). Recorded in each run's state ('blas') and checked by runs/r6b_rl/fairness/verify_xfer.py.
Information TuRBO-T gets vs the corrected RL (disclosed, not equalised): the same source dataset, but only its drivable rows (TuRBO-1
drops failures, its own and the sources'; the RL's critic also learns from the 1,157 undrivable source rows); no actor pre-training
(TuRBO has no actor).

    python scripts/r6b_xfer_turbo.py check                   source rows, hash, starts, label cache, identity (no driving)
    python scripts/r6b_xfer_turbo.py replay [--repeat K]     no driving: WITHOUT sources this loop must re-plan the saved R6b TuRBO
                                                             run turbo_restart_rK pick for pick (all 10 repeats by default)
    python scripts/r6b_xfer_turbo.py plan2 [--repeat K]      no driving: batch 2 of repeat K planned WITH the sources on the shared
                                                             start batch only (timing of the full-size GP fit; picks not driven)
    python scripts/r6b_xfer_turbo.py smoke [--n-source N]    no driving: whole search on mock labels with N source rows (mechanics)
    python scripts/r6b_xfer_turbo.py run --repeat K          one search (NOT approved yet)
"""
import os
# One BLAS thread in THIS process (24 Dec 2026; the root cause of the first mock's resume FAIL, runs/r6b_xfer/mock_fail_2threads_0307/):
# with several threads Apple Accelerate gives run-to-run different floating-point results in the 3,980-row GP fit (runs/r6b_xfer/
# fit_once.jsonl: the same batch-4 fit in fresh processes, twice bit-identical with 1 thread, twice different with 2; same 8 picks).
# Accelerate reads VECLIB_MAXIMUM_THREADS once, when it loads (runs/r6b_xfer/blas_pin_test.log: removed right after numpy loads, the
# process stays on one thread), so the variable is set here, before numpy loads, and put back as it was after the imports below: the
# R6b drive jobs (subprocesses started by dcsrl/r6b_job.py from os.environ) and the mock's A1 process get the environment they would
# have had (A1 pins itself the same way). numpy, scipy and torch all use Accelerate on this Mac.
_VECLIB_BEFORE = os.environ.get('VECLIB_MAXIMUM_THREADS')
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '4')   # as turbo_restart / turbo_transfer: cap BLAS threads before numpy loads
if os.environ.get('DCSRL_LABEL_RULE', 'clean7') != 'clean7':
    raise SystemExit('scripts/r6b_xfer_turbo.py uses the clean7 source labels (as the corrected RL); unset DCSRL_LABEL_RULE')
os.environ['DCSRL_LABEL_RULE'] = 'clean7'
import argparse
import importlib.util
import json
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TR = _load('dcsrl_turbo_restart', ROOT / 'scripts' / 'turbo_restart.py')   # unchanged helpers: assemble, design, seed_of, save
S = TR.S

from dcsrl import jobs, problem, r6b_job                 # noqa: E402
from dcsrl import ocd_critic as oc                       # noqa: E402
from dcsrl import turbo_transfer as tt                   # noqa: E402
from dcsrl.paths import RUNS                             # noqa: E402
from rlsetup.a3 import search                            # noqa: E402
from rlsetup.a3.gp import MaternGP                       # noqa: E402

if _VECLIB_BEFORE is None:                               # the pin stays in this process only (see the top of the file)
    os.environ.pop('VECLIB_MAXIMUM_THREADS', None)
else:
    os.environ['VECLIB_MAXIMUM_THREADS'] = _VECLIB_BEFORE
BLAS = {'veclib_threads': 1, 'jobs_env_veclib': _VECLIB_BEFORE}

VARIANT = 'r6b_xfer_turbo'
DRIVER, CKPT = r6b_job.DRIVER, r6b_job.CKPT
CAR = 'ac_sf70h_v3'
BASE_DIR = RUNS / 'search' / DRIVER / CAR / 'jad-v2-accept'            # saved R6b TuRBO / CMA-ES, read only
OUT_DIR = RUNS / 'search' / DRIVER / CAR / 'r6b-clean'                  # corrected RL (read only here) and this arm
WORK = RUNS / 'r6b_xfer'
QUEUE_NAME = 'r6b_v3_xfer_r{}'
BUDGET, N_START = 48, 8
START_KEYS = ['f0e223960edf6e3a', '403dbefcfebc203a', '67c2c4c4f2e1a43e', '3fa4e6e9a95ed3d7', 'f200db23e5142b21',
              '7b17b07e2da45b9f', '0ea7ff0166d1341c', 'd48365c4516ec015']
DEFAULT_LABEL = 86.2791587829252
SOURCE_DRIVERS = ('attacker_v3', 'real_a_v3', 'wide_v3')
RL_META = OUT_DIR / 'r6b_critic_ppo_obj_rank_r0' / 'meta.json'         # the corrected RL's critic data hash
GP_KEYS = ('gp', 'n_own', 'n_source', 'noise_std_units', 'noise_s2', 'y_sd_s', 'nll', 'signal_var', 'lengthscales', 'fit_s',
           'sample_s', 'starts')


def run_dir(repeat):
    return OUT_DIR / f'{VARIANT}_r{int(repeat)}'


def rl_hash():
    return json.loads(RL_META.read_text())['critic']['data_hash']


def source_rows():
    """dcsrl.turbo_transfer.source_data (unchanged) for R6b: its target default is R6b's r6b-clean default label."""
    orig = oc.default_label

    def default_label(driver):
        return DEFAULT_LABEL if driver == DRIVER else orig(driver)
    oc.default_label = default_label
    try:
        src = tt.source_data(DRIVER)
    finally:
        oc.default_label = orig
    if tuple(src['drivers']) != SOURCE_DRIVERS:
        raise SystemExit(f"source drivers {src['drivers']} != {SOURCE_DRIVERS}")
    if src['hash'] != rl_hash():
        raise SystemExit(f"source data hash {src['hash']} != the corrected RL's critic data hash {rl_hash()}")
    return src


def source_info(src):
    return {'hash': src['hash'], 'rl_hash': rl_hash(), 'drivers': src['drivers'], 'default_s': src['default_s'],
            'n_rows': src['n_rows'], 'n_drivable': src['n_drivable'], 'n_gp_rows': len(src['y'])}


def start_batch():
    prep = S.read(S.PREP)
    props = [{'p': s['p'], 'key': problem.key_of(s['p']), 'source': s['source'], 'repaired': False} for s in prep['start']]
    if [x['key'] for x in props] != START_KEYS:
        raise SystemExit("the start batch differs from the R6b arms' 8 start setups")
    return props


def baseline_state(repeat):
    return json.loads((BASE_DIR / f'turbo_restart_r{int(repeat)}' / 'state.json').read_text())


def label_cache(exclude=None):
    """{key: (label, reason, run)} of every saved R6b search (baselines, corrected RL, this arm); raises on two labels for a key."""
    cache = {}
    dirs = [d for d in sorted(BASE_DIR.glob('*_r*')) + sorted(OUT_DIR.glob('*_r*')) if (d / 'state.json').exists()]
    for d in dirs:
        if exclude is not None and d.resolve() == Path(exclude).resolve():
            continue
        for e in json.loads((d / 'state.json').read_text())['evals']:
            k, lab = e['key'], e['label_s']
            if k in cache and cache[k][0] != lab:
                raise RuntimeError(f'R6b evaluator not deterministic? {k}: {cache[k][0]} vs {lab} ({d.name})')
            cache.setdefault(k, (lab, e.get('clean'), f'{d.parent.name}/{d.name}'))
    return cache


def search_loop(st, rdir, repeat, budget, src, label_one, save=True, out=print, agent_kw=None):
    """scripts/turbo_restart.py cmd_run's loop (no --hb) with the TuRBO-T changes of scripts/turbo_transfer.py search_loop."""
    while len(st['evals']) < budget:
        evals = st['evals']
        b = len(st['batches']) + 1
        segment = [e for e in evals if e['restart'] == st['restart']]
        log = {'restart': st['restart']}
        t0 = time.time()
        if b == 1:
            kind, props = 'start', start_batch()
        elif st['designing']:
            kind, props = 'design', TR.design(evals, st['restart'], repeat)
        else:
            h = search.hand_over(segment, None)
            if h is None:
                raise SystemExit('no reliable setup to centre on')
            if st['agent'] is None:
                seed_repeat = repeat if st['restart'] == 0 else 1000 * st['restart'] + repeat
                st['agent'] = tt.TuRBO1T(search.optimiser_seed(seed_repeat), st['sigma_seed_s'], **(agent_kw or {}))
            st['agent'].begin_batch(b, segment, h['p'], source=src if st['restart'] == 0 else None)   # TuRBO-T: sources in restart 0
            kind = 'turbo'
            props, extra = TR.assemble(st['agent'].propose, evals, h['p'])   # source setups stay eligible (spec 4)
            log.update(extra)
            g = st['agent'].log[-1]
            log['gp'] = {k: g.get(k) for k in GP_KEYS}
            if not props:
                st.update(restart=st['restart'] + 1, designing=True, agent=None)
                out(f"restart {st['restart']}: the trust region holds no new setup")
                continue
        log['plan_s'] = round(time.time() - t0, 2)
        props = props[:budget - len(evals)]
        j0 = len(evals)
        for i, x in enumerate(props):
            x.update(j=j0 + i, seed=TR.seed_of(repeat, j0 + i))
        t1 = time.time()
        results = label_one(props)
        log['label_s_wall'] = round(time.time() - t1, 1)
        labels = [r['label_s'] for r in results]
        for x, r in zip(props, results):
            evals.append({'j': x['j'], 'batch': b, 'seed': x['seed'], 'p': x['p'], 'physical': x['p'], 'key': x['key'],
                          'label_s': r['label_s'], 'clean': r.get('reason'), 'source': x['source'], 'repaired': x['repaired'],
                          'cached_from': r.get('cached_from'), 'restart': st['restart'],
                          'source_drivers': (src['drove_key'].get(x['key'], []) if src else [])})
        if kind == 'turbo':
            st['agent'].observe(b, props, labels)
            tl = st['agent'].log[-1]
            log.update(L_before=tl['L_before'], L_after=tl['L_after'])
            if tl['restart_needed']:
                st.update(restart=st['restart'] + 1, designing=True, agent=None)
        elif kind == 'design':
            drivable = sum(e['label_s'] is not None for e in evals if e['restart'] == st['restart'])
            st['designing'] = drivable < TR.MIN_DRIVABLE_DESIGN
        best = min((e['label_s'] for e in evals if e['label_s'] is not None), default=None)
        st['batches'].append({'batch': b, 'kind': kind, 'n_cached': sum(r.get('cached_from') is not None for r in results), **log})
        if save:
            TR.save(rdir, st)
        gp = log.get('gp') or {}
        out(f"batch {b} [{kind}, restart {log['restart']}]: labels {[x and round(x, 3) for x in labels]} "
            f"({st['batches'][-1]['n_cached']} cached); L {log.get('L_after')}; best {best:.3f}; driven {len(evals)}; "
            f"plan {log['plan_s']} s" + (f"; GP {gp.get('gp')} own {gp.get('n_own')} + source {gp.get('n_source')}, "
                                         f"noise {gp.get('noise_s2')} s^2, fit {gp.get('fit_s')} s" if gp else ''))
    return st


def new_state(repeat, identity, sigma):
    return {'driver': DRIVER, 'base': str(CKPT), 'driver_identity': identity, 'device': 'cpu', 'repeat': int(repeat),
            'sigma_seed_s': sigma, 'evals': [], 'batches': [], 'agent': None, 'restart': 0, 'designing': False,
            'blas': dict(BLAS)}


def baseline_sigma_identity():
    st = baseline_state(0)
    return st['sigma_seed_s'], st['driver_identity']


# ------------------------------------------------------------------------------------------------------------------------- commands
def cmd_check(a):
    res, ok = {}, True
    src = source_rows()
    res['source'] = source_info(src)
    res['source_gp_rows_eq_drivable'] = len(src['y']) == sum(src['n_drivable'].values())
    res['starts'] = [x['key'] for x in start_batch()] == START_KEYS
    sig, ident = baseline_sigma_identity()
    res['sigma_seed_s'] = sig
    res['identity_matches_baselines'] = jobs.driver_identity(DRIVER, CKPT) == ident
    cache = label_cache()
    res['label_cache'] = {'setups': len(cache), 'start_labels': [cache[k][0] for k in START_KEYS]}
    res['start_default'] = cache[START_KEYS[0]][0] == DEFAULT_LABEL
    res['y_of_source_rows_s'] = {'min': float(np.min(src['y'])), 'median': float(np.median(src['y'])), 'max': float(np.max(src['y']))}
    for k in ('source_gp_rows_eq_drivable', 'starts', 'identity_matches_baselines', 'start_default'):
        ok &= bool(res[k])
    ok &= sig == 0.0 and res['source']['n_gp_rows'] == 3979
    res['verdict'] = 'PASS' if ok else 'FAIL'
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / 'check.json').write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))
    return 0 if ok else 1


def cmd_replay(a):
    """Parity: without sources, A3's GP and no dedupe (TuRBO1T's documented A3 mode), this loop must re-plan the saved R6b TuRBO run
    pick for pick from its own labels. Same machine and libraries as the saved runs (this Mac)."""
    out, bad = [], 0
    for r in ([a.repeat] if a.repeat is not None else range(10)):
        saved = baseline_state(r)
        by_j = {e['j']: e for e in saved['evals']}
        st = new_state(r, saved['driver_identity'], saved['sigma_seed_s'])
        mism = []

        def label_one(props):
            res = []
            for x in props:
                e = by_j.get(x['j'])
                if e is None or e['key'] != x['key']:
                    mism.append({'j': x['j'], 'replay': x['key'], 'saved': e and e['key']})
                    res.append({'label_s': None})
                else:
                    res.append({'label_s': e['label_s'], 'reason': e.get('clean')})
            return res
        t0 = time.time()
        search_loop(st, None, r, len(saved['evals']), None, label_one, save=False, out=lambda m: None,
                    agent_kw={'gp_cls': MaternGP, 'dedupe': False})
        same_batches = [b['batch'] for b in st['batches']] == [b['batch'] for b in saved['batches']]
        line = {'repeat': r, 'evals': len(st['evals']), 'pick_mismatches': len(mism), 'first_mismatch': mism[:1],
                'batches_same': same_batches, 'restarts_same': st['restart'] == saved['restart'], 's': round(time.time() - t0, 1)}
        bad += bool(mism) or not same_batches
        out.append(line)
        print(json.dumps(line), flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    verdict = 'PASS' if bad == 0 else 'FAIL'
    (WORK / 'replay.json').write_text(json.dumps({'verdict': verdict, 'repeats': out}, indent=1))
    print(f'replay {verdict}: {len(out) - bad}/{len(out)} saved R6b TuRBO runs re-planned pick for pick')
    return 0 if bad == 0 else 1


def cmd_plan2(a):
    """Batch 2 of repeat K planned WITH the sources from the shared start batch (no R6b outcome beyond it); nothing is driven."""
    src = source_rows()
    sig, ident = baseline_sigma_identity()
    st = new_state(a.repeat, ident, sig)
    cache = label_cache()

    def label_one(props):
        return [{'label_s': cache[x['key']][0], 'reason': cache[x['key']][1], 'cached_from': cache[x['key']][2]} for x in props]
    search_loop(st, None, a.repeat, N_START, src, label_one, save=False)          # batch 1 only
    evals = st['evals']
    h = search.hand_over(evals, None)
    st['agent'] = tt.TuRBO1T(search.optimiser_seed(a.repeat), sig)
    t0 = time.time()
    st['agent'].begin_batch(2, evals, h['p'], source=src)
    props, extra = TR.assemble(st['agent'].propose, evals, h['p'])
    g = st['agent'].log[-1]
    res = {'repeat': a.repeat, 'plan_s': round(time.time() - t0, 1), **{k: g.get(k) for k in GP_KEYS if k != 'starts'},
           'gp_starts': g.get('starts'), 'centre_rule': g.get('centre_rule'), 'centre_mu_s': g.get('centre_mu_s'),
           'L': g.get('L'), 'proposals': [{'key': x['key'], 'in_source': bool(src['drove_key'].get(x['key'])),
                                           'source_drivers': src['drove_key'].get(x['key'], [])} for x in props], **extra}
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / f'plan2_r{a.repeat}.json').write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k not in ('lengthscales',)}, indent=1, default=str))
    return 0


def mock_label(p):
    """Deterministic fake lap of a normalised setup (smooth bowl + a crash region), for the mechanics smoke only."""
    p = np.asarray(p, float)
    if p[7] < -0.6 and p[1] > 0.2:            # an arbitrary undrivable corner
        return None
    return float(DEFAULT_LABEL - 0.3 + 0.4 * np.sum((p - 0.1) ** 2) / len(p))


def cmd_smoke(a):
    """Whole search on mock labels with a random subset of N source rows (mechanics: restarts, logging, budget); no driving."""
    src = source_rows()
    rng = np.random.default_rng(0)
    if a.n_source < len(src['y']):
        idx = np.sort(rng.choice(len(src['y']), a.n_source, replace=False))
        src = {**src, 'X': src['X'][idx], 'y': src['y'][idx], 'keys': [src['keys'][i] for i in idx]}
    sig, ident = baseline_sigma_identity()
    st = new_state(0, ident, sig)
    cache = label_cache()

    def label_one(props):
        res = []
        for x in props:
            if x['j'] < N_START:
                res.append({'label_s': cache[x['key']][0], 'cached_from': cache[x['key']][2]})
            else:
                res.append({'label_s': mock_label(x['p'])})
        return res
    t0 = time.time()
    search_loop(st, None, 0, BUDGET, src, label_one, save=False)
    keys = [e['key'] for e in st['evals']]
    res = {'n_source': len(src['y']), 'evals': len(st['evals']), 'distinct': len(set(keys)), 'restarts': st['restart'],
           'batches': [{k: b.get(k) for k in ('batch', 'kind', 'restart', 'plan_s')} | {'fit_s': (b.get('gp') or {}).get('fit_s'),
                                                                                       'n_source': (b.get('gp') or {}).get('n_source')}
                       for b in st['batches']], 's': round(time.time() - t0, 1)}
    ok = res['evals'] == BUDGET and res['distinct'] == BUDGET and keys[:N_START] == START_KEYS
    res['verdict'] = 'PASS' if ok else 'FAIL'
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / f'smoke_n{len(src["y"])}.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0 if ok else 1


def cmd_mock(a):
    """Ibrahim 24 Dec, point 3: a SOURCE-ENABLED mock search, no driving. All 3,979 drivable source rows (as a real run), saved after
    every batch exactly as cmd_run (TR.save), start labels from the cache, a cached label for any proposal already evaluated in a
    saved R6b run (as cmd_run), mock_label for every other new setup. Part A0 runs repeat K uninterrupted to 48 evaluations and keeps
    the search.pkl written after --cut evaluations; part A1 (a NEW python process, as after a crash) loads that file and continues
    to 48. Checks: resume (A1 = A0: every evaluation, batch, restart and GP data size), budget accounting (j 0..47 once each, batches
    of <= 8, undrivable and cached labels counted), isolation (every R6b label given to the GP is one of this search's own earlier
    evaluations in the current restart; labels looked up only for this search's proposals, once each; the 3,979 source rows, hash =
    the corrected RL's, only in restart 0)."""
    import shutil
    import subprocess
    mdir = WORK / 'mock'
    src = source_rows()
    sig, ident = baseline_sigma_identity()
    cache = label_cache()
    rec = {'gp_inputs': [], 'lookups': []}
    orig_bb = tt.TuRBO1T.begin_batch

    def bb(self, b, evals, incumbent_p, source=None):
        rec['gp_inputs'].append({'batch': b, 'n_total': len(st['evals']), 'restart': st['restart'],
                                 'own': [[e['j'], e['key'], e['label_s'], e['restart']] for e in evals],
                                 'n_source': 0 if source is None else int(len(source['y'])),
                                 'source_hash': None if source is None else source['hash']})
        return orig_bb(self, b, evals, incumbent_p, source=source)
    tt.TuRBO1T.begin_batch = bb

    def label_one(props):
        res = []
        for x in props:
            rec['lookups'].append([x['j'], x['key']])
            c = cache.get(x['key'])
            res.append({'label_s': c[0], 'reason': c[1], 'cached_from': c[2]} if c is not None
                       else {'label_s': mock_label(x['p']), 'reason': 'mock'})
        return res
    lines = []
    if a.part == 'A1':
        st = pickle.loads((mdir / f'A0_snapshot_{a.cut}.pkl').read_bytes())
        lines.append(f"A1: new process, loaded A0's search.pkl written at {len(st['evals'])} evaluations")
        rdir = mdir / 'A1'
        if rdir.exists():
            shutil.rmtree(rdir)
        search_loop(st, rdir, a.repeat, BUDGET, src, label_one, out=lines.append)
        (mdir / 'A1_rec.json').write_text(json.dumps({**rec, 'lines': lines, 'blas': BLAS,
                                                      'env_veclib': os.environ.get('VECLIB_MAXIMUM_THREADS')}, default=str))
        return 0
    if mdir.exists():
        shutil.rmtree(mdir)
    rdir = mdir / 'A0'
    st = new_state(a.repeat, ident, sig)
    st['source'] = source_info(src)
    st['variant'] = VARIANT + '_MOCK'
    t0 = time.time()

    def out(m):
        lines.append(m)
        print(m, flush=True)
        if len(st['evals']) == a.cut and not (mdir / f'A0_snapshot_{a.cut}.pkl').exists():
            shutil.copyfile(rdir / 'search.pkl', mdir / f'A0_snapshot_{a.cut}.pkl')
    search_loop(st, rdir, a.repeat, BUDGET, src, label_one, out=out)
    a0_s = time.time() - t0
    env = {**os.environ}
    t1 = time.time()
    p = subprocess.run([sys.executable, str(Path(__file__).resolve()), 'mock', '--part', 'A1', '--repeat', str(a.repeat),
                        '--cut', str(a.cut)], env=env, cwd=ROOT)
    a1_s = time.time() - t1
    fails = []
    if p.returncode != 0:
        fails.append(f'A1 process exit {p.returncode}')
    a0 = pickle.loads((rdir / 'search.pkl').read_bytes())
    a1 = pickle.loads((mdir / 'A1' / 'search.pkl').read_bytes())
    r1 = json.loads((mdir / 'A1_rec.json').read_text())

    def ev_sig(s):                                       # bit-level: the unrounded proposal p too (one BLAS thread, see the top)
        return [(e['j'], e['key'], e['label_s'], e['batch'], e['restart'], e['source'], e.get('cached_from'),
                 tuple(float(v) for v in e['p'])) for e in s['evals']]

    def b_sig(s):                                        # bit-level: the fitted GP's NLL and hyper-parameters too
        return [(b['batch'], b['kind'], b['restart'], (b.get('gp') or {}).get('n_own'), (b.get('gp') or {}).get('n_source'),
                 b.get('L_after'), repr((b.get('gp') or {}).get('nll')), repr((b.get('gp') or {}).get('lengthscales')),
                 repr((b.get('gp') or {}).get('noise_s2')), repr((b.get('gp') or {}).get('signal_var'))) for b in s['batches']]
    resume_same = ev_sig(a0) == ev_sig(a1) and b_sig(a0) == b_sig(a1) and a0['restart'] == a1['restart']
    if not resume_same:
        fails.append('resume: A1 differs from A0')
    if BLAS['veclib_threads'] != 1 or r1.get('blas', {}).get('veclib_threads') != 1 or (a0.get('blas') or {}).get('veclib_threads') != 1:
        fails.append('BLAS: A0 or A1 not recorded as pinned to one thread')
    if os.environ.get('VECLIB_MAXIMUM_THREADS') != _VECLIB_BEFORE or r1.get('env_veclib') != _VECLIB_BEFORE:
        fails.append('BLAS: the pin leaked into the environment given to jobs')
    js = [e['j'] for e in a0['evals']]
    sizes = [sum(e['batch'] == b['batch'] for e in a0['evals']) for b in a0['batches']]
    if js != list(range(BUDGET)):
        fails.append(f'budget: j is not 0..{BUDGET - 1}')
    if any(s < 1 or s > 8 for s in sizes) or sum(sizes) != BUDGET:
        fails.append(f'budget: batch sizes {sizes}')
    if [e['key'] for e in a0['evals'][:N_START]] != START_KEYS or \
            [e['label_s'] for e in a0['evals'][:N_START]] != [cache[k][0] for k in START_KEYS]:
        fails.append('start batch or its cached labels differ')
    by_j = {e['j']: e for e in a0['evals']}
    a0_rec_gp = rec['gp_inputs']
    if not a0_rec_gp:
        fails.append('no GP fit recorded')
    for g in a0_rec_gp:
        bj, restart = g['n_total'], g['restart']
        for j, k, lab, rs in g['own']:
            e = by_j.get(j)
            if e is None or j >= bj or e['key'] != k or e['label_s'] != lab or rs != restart or e['restart'] != restart:
                fails.append(f"isolation: batch {g['batch']} GP got an R6b row (j {j}) that is not this search's earlier evaluation "
                             f"in restart {restart}")
                break
        want = len(src['y']) if restart == 0 else 0
        if g['n_source'] != want or (want and g['source_hash'] != rl_hash()):
            fails.append(f"isolation: batch {g['batch']} restart {restart} got {g['n_source']} source rows, expected {want}")
    if sorted(map(tuple, rec['lookups'])) != sorted((e['j'], e['key']) for e in a0['evals']):
        fails.append("isolation: labels were looked up for setups that are not this search's proposals (or twice)")
    a1_tail = [tuple(x) for x in r1['lookups']]
    if a1_tail != [(e['j'], e['key']) for e in a0['evals'] if e['j'] >= a.cut]:
        fails.append('resume: A1 looked up other setups than A0 after the cut')
    res = {'repeat': a.repeat, 'cut': a.cut, 'n_source_rows': len(src['y']), 'source_hash': src['hash'], 'rl_hash': rl_hash(),
           'evals': len(a0['evals']), 'batch_sizes': sizes, 'restarts': a0['restart'],
           'undrivable_counted': sum(e['label_s'] is None for e in a0['evals']),
           'cached_reused': sum(e.get('cached_from') is not None for e in a0['evals']),
           'new_in_source_data': sum(bool(e['source_drivers']) for e in a0['evals'] if e['j'] >= N_START),
           'gp_batches': [{'batch': b['batch'], 'kind': b['kind'], 'restart': b['restart'], 'plan_s': b.get('plan_s'),
                           **{k: (b.get('gp') or {}).get(k) for k in ('gp', 'n_own', 'n_source', 'fit_s', 'noise_s2')}}
                          for b in a0['batches']],
           'resume_identical': resume_same, 'A0_s': round(a0_s, 1), 'A1_s': round(a1_s, 1),
           'script_sha256': __import__('hashlib').sha256(Path(__file__).read_bytes()).hexdigest(), 'blas': BLAS,
           'fails': fails, 'verdict': 'PASS' if not fails else 'FAIL', 'A0_log': lines, 'A1_log': r1['lines']}
    (WORK / 'mock.json').write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k not in ('A0_log', 'A1_log')}, indent=1, default=str))
    print('MOCK', res['verdict'], '; '.join(fails))
    return 0 if not fails else 1


def cmd_run(a):
    if not (WORK / 'check.json').exists() or json.loads((WORK / 'check.json').read_text()).get('verdict') != 'PASS':
        raise SystemExit('run `scripts/r6b_xfer_turbo.py check` first')
    if not (WORK / 'mock.json').exists() or json.loads((WORK / 'mock.json').read_text()).get('verdict') != 'PASS':
        raise SystemExit('run `scripts/r6b_xfer_turbo.py mock` first (source-enabled mock: resume, budget, isolation)')
    if not (WORK / 'replay.json').exists() or json.loads((WORK / 'replay.json').read_text()).get('verdict') != 'PASS':
        raise SystemExit('run `scripts/r6b_xfer_turbo.py replay` first (it must re-plan all saved R6b TuRBO runs)')
    src = source_rows()
    sig, ident = baseline_sigma_identity()
    if jobs.driver_identity(DRIVER, CKPT) != ident:
        raise SystemExit('checkpoint identity differs from the saved R6b baselines')
    rdir = run_dir(a.repeat)
    if (rdir / 'search.pkl').exists():
        st = pickle.loads((rdir / 'search.pkl').read_bytes())
        if st['driver_identity'] != ident or st.get('source', {}).get('hash') != src['hash']:
            raise SystemExit(f'{rdir} belongs to a different checkpoint or source data')
        print(f"resuming {rdir.name} at {len(st['evals'])} evaluations", flush=True)
    else:
        st = new_state(a.repeat, ident, sig)
        st['source'] = source_info(src)
        st['variant'] = VARIANT
    cache = label_cache(exclude=rdir)

    def label_one(props):
        def one(x):
            c = cache.get(x['key'])
            if c is not None:
                return {'label_s': c[0], 'reason': c[1], 'cached_from': c[2]}
            return jobs.run(DRIVER, CKPT, problem.setup_of(x['p']), x['seed'], S.job_dir(rdir, x['j'], x['p'], x['seed']), device='cpu')
        with ThreadPoolExecutor(max(1, a.procs)) as ex:
            return list(ex.map(one, props))
    rdir.mkdir(parents=True, exist_ok=True)
    search_loop(st, rdir, a.repeat, BUDGET, src, label_one, out=lambda m: print(m, flush=True))
    new = [e for e in st['evals'] if e['j'] >= N_START]
    best = min((e for e in st['evals'] if e['label_s'] is not None), key=lambda e: (e['label_s'], e['j']))
    print(f"done: best {best['label_s']:.4f} (j {best['j']}); new drivable {sum(e['label_s'] is not None for e in new)}/{len(new)}; "
          f"labels reused {sum(e.get('cached_from') is not None for e in st['evals'])}", flush=True)
    return 0 if len(st['evals']) == BUDGET else 1


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    sub.add_parser('check')
    r = sub.add_parser('replay')
    r.add_argument('--repeat', type=int, default=None)
    q = sub.add_parser('plan2')
    q.add_argument('--repeat', type=int, default=0)
    m = sub.add_parser('smoke')
    m.add_argument('--n-source', type=int, default=300)
    k = sub.add_parser('mock')
    k.add_argument('--repeat', type=int, default=0)
    k.add_argument('--cut', type=int, default=24)
    k.add_argument('--part', choices=('A0', 'A1'), default='A0')
    u = sub.add_parser('run')
    u.add_argument('--repeat', type=int, required=True)
    u.add_argument('--procs', type=int, default=8)
    a = p.parse_args()
    return {'check': cmd_check, 'replay': cmd_replay, 'plan2': cmd_plan2, 'smoke': cmd_smoke, 'mock': cmd_mock, 'run': cmd_run}[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
