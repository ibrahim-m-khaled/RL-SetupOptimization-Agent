"""TuRBO-T (frozen specification: dcsrl/turbo_transfer.py): the history-test TuRBO-1 of scripts/turbo_restart.py whose first trust
region's GP also holds the other two drivers' laps (V4's critic data). History test only (--session); same budget, seeds and rules.

    python scripts/c7.py scripts/turbo_transfer.py run    --driver D --base CKPT --repeat s --session s --budget 49 --procs 8 --device cpu
    python scripts/c7.py scripts/turbo_transfer.py status --driver D --repeat s --session s
    python scripts/c7.py scripts/turbo_transfer.py check  --driver D --repeat s --session s        source rows, hashes (no driving)
    python scripts/c7.py scripts/turbo_transfer.py replay --driver D --repeat s --session s [--gp a3|fast] [--no-dedupe] [--sources]
        no driving: re-plans the saved h48_turbo_restart_r<s> batch by batch with its labels and compares the picks with the saved ones
        --gp pinned: the saved run's fitted theta instead of a new fit (all but the optimiser; A3's fit is platform-sensitive)
    python scripts/c7.py scripts/turbo_transfer.py parity --driver D --repeat s --session s     A3's vs the exact-gradient fit, own-only
    python scripts/c7.py scripts/turbo_transfer.py centre --driver D --repeat s --session s     batch 2 planned on the real data
    python scripts/c7.py scripts/turbo_transfer.py smoke  --driver D --repeat s --session s --out DIR
        no driving: the whole search on fake labels (smooth function of the setup) with the real history and source rows; timing

Output of run: runs/search/<driver>/<car preset>/<protocol>/h48_xfer_turbo_r<repeat>/ (state.json, search.pkl, jobs/).
search_loop is turbo_restart.cmd_run's loop with the changes marked 'TuRBO-T'; seeds, label reuse, assemble, design and save are
imported from scripts/turbo_restart.py (unchanged), not copied.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '4')   # as turbo_restart: cap BLAS threads before numpy loads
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
_spec = importlib.util.spec_from_file_location('dcsrl_turbo_restart', ROOT / 'scripts' / 'turbo_restart.py')
TR = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(TR)                    # turbo_restart's helpers (and through it scripts/search.py's: paths, sigma, run dirs)
S = TR.S

from dcsrl import jobs, problem                  # noqa: E402
from dcsrl import turbo_transfer as tt           # noqa: E402
from rlsetup.a3 import search                    # noqa: E402

V4 = 'critic_ppo_history_obj_rank'               # the arm whose critic data TuRBO-T receives (data hash checked against its meta.json)


def run_dir(driver, repeat):
    from dcsrl.history_start import PREFIX
    return S.driver_run_dir(driver) / f'{PREFIX}{tt.RUN_NAME}_r{repeat}'


def v4_hash(driver, repeat):
    """Data hash of V4's critic in the same driver and session on this machine, or None when V4 has not run it here."""
    from dcsrl.history_start import PREFIX
    p = S.driver_run_dir(driver) / f'{PREFIX}{V4}_r{repeat}' / 'meta.json'
    return json.loads(p.read_text())['critic']['data_hash'] if p.exists() else None


def sources(driver, repeat, stored=None):
    """Source rows (dcsrl.turbo_transfer.source_data) after the hash checks: V4's critic data of this driver and session (when V4
    has run it here) and, on resume, the hash this run started with."""
    src = tt.source_data(driver)
    ref = v4_hash(driver, repeat)
    if ref is not None and ref != src['hash']:
        raise SystemExit(f"source data hash {src['hash']} != V4's critic data hash {ref} ({driver} s{repeat})")
    if stored is not None and stored != src['hash']:
        raise SystemExit(f"source data hash {src['hash']} != this run's {stored}: the data changed since it started")
    return src, ref


def source_info(src, ref):
    return {'hash': src['hash'], 'v4_hash': ref, 'drivers': src['drivers'], 'default_s': src['default_s'],
            'n_rows': src['n_rows'], 'n_drivable': src['n_drivable'], 'n_gp_rows': len(src['y'])}


def search_loop(st, rdir, budget, repeat, hist, hb_p, src, label_one, procs, save=True, out=print):
    """turbo_restart.cmd_run's loop (hb path). label_one(x) -> {'label_s', 'reason', 'cached_from'?} for a proposal x."""
    while len(st['evals']) < budget:
        evals = st['evals']
        b = len(st['batches']) + 1
        segment = [e for e in evals if e['restart'] == st['restart']]
        log = {'restart': st['restart']}
        t0 = time.time()
        if b == 1:
            kind, props = 'start', [{'p': hb_p, 'key': problem.key_of(hb_p), 'source': 'history_best', 'repaired': False}]
        elif st['designing']:
            kind, props = 'design', TR.design(evals, st['restart'], repeat)
        else:
            data = segment + (hist if st['restart'] == 0 else [])
            h = search.hand_over(data, None)        # the target's own laps only (spec 3)
            if h is None:
                raise SystemExit('no reliable setup to centre on')
            if st['agent'] is None:
                seed_repeat = repeat if st['restart'] == 0 else 1000 * st['restart'] + repeat
                st['agent'] = tt.TuRBO1T(search.optimiser_seed(seed_repeat), st['sigma_seed_s'])   # = make_method('turbo', ...)'s seed
            st['agent'].begin_batch(b, data, h['p'], source=src if st['restart'] == 0 else None)  # TuRBO-T: sources in restart 0
            kind = 'turbo'
            props, extra = TR.assemble(st['agent'].propose, evals + hist, h['p'])   # TuRBO-T: source setups stay eligible (spec 4)
            log.update(extra)
            g = st['agent'].log[-1]
            log['gp'] = {k: g[k] for k in ('gp', 'n_own', 'n_source', 'noise_std_units', 'noise_s2', 'y_sd_s', 'nll', 'signal_var',
                                           'lengthscales', 'fit_s', 'sample_s', 'starts')}
            if not props:                                           # the trust region holds no new setup: restart now
                st.update(restart=st['restart'] + 1, designing=True, agent=None)
                out(f"restart {st['restart']}: the trust region holds no new setup")
                continue
        log['plan_s'] = round(time.time() - t0, 2)
        props = props[:budget - len(evals)]
        j0 = len(evals)
        for i, x in enumerate(props):
            x.update(j=j0 + i, seed=TR.seed_of(repeat, j0 + i))
        t1 = time.time()
        with ThreadPoolExecutor(max(1, procs)) as ex:
            results = list(ex.map(label_one, props))
        log['label_s_wall'] = round(time.time() - t1, 1)
        labels = [r['label_s'] for r in results]
        for x, r in zip(props, results):
            evals.append({'j': x['j'], 'batch': b, 'seed': x['seed'], 'p': x['p'], 'physical': x['p'], 'key': x['key'],
                          'label_s': r['label_s'], 'clean': r.get('reason'), 'source': x['source'], 'repaired': x['repaired'],
                          'cached_from': r.get('cached_from'), 'restart': st['restart'],
                          'source_drivers': src['drove_key'].get(x['key'], [])})                    # TuRBO-T: flag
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


def _history(driver):
    from dcsrl.history_start import LOCAL, history_best, turbo_history
    if LOCAL:
        raise SystemExit('TuRBO-T: no --local (clean7 runs a driver on its own machine)')
    hist = turbo_history(driver)
    hb_setup, _, _ = history_best(driver)
    hb_p = problem.p_of(hb_setup)
    assert problem.key_of(hb_p) == hb_setup.digest()
    return hist, hb_p


def cmd_run(a):
    if not a.hb:
        raise SystemExit('TuRBO-T is defined for the history test only: give --session s')
    cal = S.read(S.sigma_path(a.driver))
    identity = jobs.driver_identity(a.driver, a.base)
    if cal.get('driver_identity') != identity or cal.get('device') != a.device:
        raise SystemExit('sigma.json belongs to a different checkpoint, driver profile, or device')
    sig = cal['sigma_seed_s']
    rdir = run_dir(a.driver, a.repeat)
    hist, hb_p = _history(a.driver)
    if (rdir / 'search.pkl').exists():
        st = pickle.loads((rdir / 'search.pkl').read_bytes())
        if st['driver_identity'] != identity or st['device'] != a.device:
            raise SystemExit(f'{rdir} belongs to a different checkpoint, driver profile, or device')
        src, ref = sources(a.driver, a.repeat, stored=st['sources']['hash'])
    else:
        src, ref = sources(a.driver, a.repeat)
        st = {'driver': a.driver, 'base': str(a.base), 'driver_identity': identity, 'device': a.device, 'repeat': a.repeat,
              'sigma_seed_s': sig, 'evals': [], 'batches': [], 'agent': None, 'restart': 0, 'designing': False,
              'arm': 'TuRBO-T', 'spec': 'dcsrl/turbo_transfer.py', 'sources': source_info(src, ref)}
    print(f"TuRBO-T {a.driver} s{a.repeat}: {len(src['y'])} source rows {src['n_drivable']} of {src['n_rows']}, hash {src['hash']} "
          f"(V4's: {ref}); history {len(hist)} setups", flush=True)
    cache = TR.known_labels(a.driver)

    def one(x):
        c = cache.get(x['key'])
        if c is not None:
            return {'label_s': c[0], 'reason': c[1], 'cached_from': c[2]}
        out = S.job_dir(rdir, x['j'], x['p'], x['seed'])
        return jobs.run(a.driver, a.base, problem.setup_of(x['p']), x['seed'], out, device=a.device)

    search_loop(st, rdir, a.budget, a.repeat, hist, hb_p, src, one, a.procs, out=lambda s: print(s, flush=True))
    TR.status(st)
    print(f"source setups driven: {sum(bool(e.get('source_drivers')) for e in st['evals'])}")


def cmd_status(a):
    st = pickle.loads((run_dir(a.driver, a.repeat) / 'search.pkl').read_bytes())
    TR.status(st)
    print(f"source setups driven: {sum(bool(e.get('source_drivers')) for e in st['evals'])}; sources {st['sources']}")


def cmd_check(a):
    """Source rows and hashes, no driving."""
    from dcsrl.history_start import turbo_history
    src, ref = sources(a.driver, a.repeat)
    own = {e['key'] for e in turbo_history(a.driver)}
    print(json.dumps({**source_info(src, ref), 'y_range_s': [float(src['y'].min()), float(src['y'].max())],
                      'session_setups': len(own), 'session_setups_also_in_sources': len(own & set(src['drove_key']))}, indent=1))


def replay(driver, repeat, gp_cls, dedupe, src=None, saved_dir=None):
    """Re-plan the saved run batch by batch (same seeds, its labels) with TuRBO1T; stop at the first batch whose picks differ.
    Returns [{'batch', 'same_keys', 'same_p', 'log_diff' (max abs difference per agent-log field), 'fit_s'}]."""
    from dcsrl.history_start import turbo_history
    rdir = saved_dir or TR.run_dir(driver, repeat, hb=True)
    st = pickle.loads((rdir / 'search.pkl').read_bytes())
    if st['restart'] != 0 or any(e['restart'] for e in st['evals']):
        raise SystemExit(f'{rdir}: restarted; the replay covers restart 0 only')
    hist = turbo_history(driver)
    ev = sorted(st['evals'], key=lambda e: e['j'])
    saved_log = {g['batch']: g for g in st['agent'].log}
    agent = tt.TuRBO1T(search.optimiser_seed(repeat), st['sigma_seed_s'], gp_cls=gp_cls, dedupe=dedupe)
    out = []
    for bl in st['batches']:
        if bl['kind'] != 'turbo':
            continue
        b = bl['batch']
        evals = [e for e in ev if e['batch'] < b]
        data = evals + hist
        h = search.hand_over(data, None)
        agent.begin_batch(b, data, h['p'], source=src)
        props, extra = TR.assemble(agent.propose, evals + hist, h['p'])
        got = [e for e in ev if e['batch'] == b]
        row = {'batch': b, 'same_keys': [x['key'] for x in props] == [e['key'] for e in got],
               'same_p': len(props) == len(got) and all(np.array_equal(np.asarray(x['p']), np.asarray(e['p'])) for x, e in zip(props, got)),
               'n_same_keys': len({x['key'] for x in props} & {e['key'] for e in got}), 'fit_s': agent.log[-1]['fit_s'],
               'max_abs_dp': (float(max(np.max(np.abs(np.asarray(x['p']) - np.asarray(e['p']))) for x, e in zip(props, got)))
                              if len(props) == len(got) else None),
               'nll': agent.log[-1]['nll'], 'saved_nll': saved_log[b]['nll']}
        if not row['same_keys']:
            out.append(row)
            break
        agent.observe(b, props, [e['label_s'] for e in got])
        mine, theirs = agent.log[-1], saved_log[b]
        row['log_diff'] = {k: float(np.max(np.abs(np.asarray(mine[k], float) - np.asarray(theirs[k], float))))
                           for k in ('L_before', 'L_after', 'centre', 'centre_mu_s', 'lengthscales', 'signal_var', 'nll', 'lb', 'ub')}
        row['same_success'] = mine['success'] == theirs['success']
        out.append(row)
    return out


def pinned_gp(thetas):
    """Replay only: A3's MaternGP whose fit takes the saved run's fitted theta (batch by batch) instead of optimising, so the replay
    checks everything but the optimiser (data, hand-over, centre, trust region, candidates, Thompson draws, assemble, observe).
    A3's fit is platform-sensitive here: with H* twice in its data and no noise, K is singular up to the jitter (cond ~1e9)."""
    from rlsetup.a3.gp import MaternGP
    queue = list(thetas)

    class Pinned(MaternGP):
        def fit(self, X, y, noise_var_s2):          # MaternGP.fit's data handling, then the saved theta
            self.X = np.asarray(X, float)
            y = np.asarray(y, float)
            n, d = self.X.shape
            self.y_mean = float(np.mean(y))
            sd = float(np.std(y)) if n > 1 else 0.
            self.y_sd = sd if sd > 1e-12 else 1.
            self.ys = (y - self.y_mean) / self.y_sd
            self.noise = float(noise_var_s2) / self.y_sd ** 2
            self.theta = queue.pop(0)
            self.nll = float(self._nll(self.theta))
            self._factor()
            return self
    return Pinned


def cmd_replay(a):
    from rlsetup.a3.gp import MaternGP
    if a.gp == 'pinned':
        st = pickle.loads((TR.run_dir(a.driver, a.repeat, hb=True) / 'search.pkl').read_bytes())
        gp_cls = pinned_gp([np.log(np.r_[g['lengthscales'], g['signal_var']]) for g in st['agent'].log])
    else:
        gp_cls = MaternGP if a.gp == 'a3' else tt.FastMaternGP
    src = sources(a.driver, a.repeat)[0] if a.sources else None
    rows = replay(a.driver, a.repeat, gp_cls, not a.no_dedupe, src)
    print(json.dumps({'driver': a.driver, 'session': a.repeat, 'gp': a.gp, 'dedupe': not a.no_dedupe, 'sources': bool(a.sources),
                      'rows': rows}, indent=1))
    ok = all(r['same_keys'] for r in rows) and len(rows) == 6
    print('REPRODUCED' if ok else 'DIFFERENT')
    return ok


def cmd_parity(a):
    """Fit parity in the own-only limit (spec 2): on each saved batch's data, A3's MaternGP fit vs FastMaternGP (fixed noise,
    same seed), with H* twice (as turbo_restart) and once (TuRBO-T). Reports the NLL at each optimum and the fit times."""
    from dcsrl.history_start import turbo_history
    from rlsetup.a3.gp import MaternGP
    st = pickle.loads((TR.run_dir(a.driver, a.repeat, hb=True) / 'search.pkl').read_bytes())
    hist = turbo_history(a.driver)
    ev = sorted(st['evals'], key=lambda e: e['j'])
    rows = []
    for bl in st['batches']:
        if bl['kind'] != 'turbo':
            continue
        b = bl['batch']
        rel = [e for e in [e for e in ev if e['batch'] < b] + hist if e['label_s'] is not None]
        for dedupe in (False, True):
            r = list({e['key']: e for e in reversed(rel)}.values())[::-1] if dedupe else rel
            X = np.array([e['p'] for e in r], float)
            y = np.array([e['label_s'] for e in r], float)
            t0 = time.time()
            g3 = MaternGP(5, seed=1000 + b).fit(X, y, st['sigma_seed_s'] ** 2)
            t1 = time.time()
            gf = tt.FastMaternGP(5, seed=1000 + b).fit(X, y, st['sigma_seed_s'] ** 2)
            t2 = time.time()
            rows.append({'batch': b, 'dedupe': dedupe, 'n': len(X), 'nll_a3': round(g3.nll, 6), 'nll_fast': round(gf.nll, 6),
                         'fast_minus_a3': round(gf.nll - g3.nll, 6), 'fast_nll_at_a3_theta': round(gf.nll_at(g3.theta), 6),
                         'a3_s': round(t1 - t0, 2), 'fast_s': round(t2 - t1, 2)})
    print(json.dumps({'driver': a.driver, 'session': a.repeat, 'rows': rows}, indent=1))


def cmd_centre(a):
    """Batch 2 of the real search, planned without driving (batch 1 = H* with its known label + the session + the sources, the run's
    own seed): prints the centre, the success threshold and what A3's posterior-mean rule would have chosen."""
    hist, hb_p = _history(a.driver)
    src, ref = sources(a.driver, a.repeat)
    key = problem.key_of(hb_p)
    hb = [e for e in hist if e['key'] == key][0]
    ev = [{'j': 0, 'batch': 1, 'seed': TR.seed_of(a.repeat, 0), 'p': hb_p, 'physical': hb_p, 'key': key, 'label_s': hb['label_s'],
           'clean': None, 'source': 'history_best', 'repaired': False, 'cached_from': None, 'restart': 0}]
    data = ev + hist
    h = search.hand_over(data, None)
    agent = tt.TuRBO1T(search.optimiser_seed(a.repeat), 0.0)
    agent.begin_batch(2, data, h['p'], source=src)
    g = agent.log[-1]
    own = {e['key']: e['label_s'] for e in data if e['label_s'] is not None}
    by_p = {tuple(np.asarray(e['p'], float)): e['key'] for e in data}
    a3_key = by_p[tuple(np.asarray(g['a3_centre'], float))]
    out = {'driver': a.driver, 'session': a.repeat, 'centre_is_start_setup': problem.key_of(agent.centre) == key,
           'centre_key': problem.key_of(agent.centre), 'start_key': key, 'start_label_s': hb['label_s'],
           'threshold_s': agent.centre_mu - agent.sigma_seed, 'centre_posterior_mean_s': g['centre_post_mu_s'],
           'a3_rule_key': a3_key, 'a3_rule_own_label_s': own[a3_key], 'a3_rule_posterior_s': g['a3_centre_mu_s'],
           'a3_rule_rank_among_own': sorted(own.values()).index(own[a3_key]) + 1, 'n_own': len(own),
           'noise_s2': g['noise_s2'], 'fit_s': g['fit_s']}
    print(json.dumps(out, indent=1))


def fake_label(p, centre, base_s):
    """Smoke test only: a smooth fake lap [s] (base + quadratic bowl around `centre`), None in a fake undrivable corner."""
    p = np.asarray(p, float)
    if p[0] > .85 and p[1] > .85:
        return None
    return float(base_s + .4 * np.sum((p - centre) ** 2))


def cmd_smoke(a):
    """The whole search with fake labels (no driving): real history (its labels), real source rows, per-batch timing."""
    hist, hb_p = _history(a.driver)
    src, ref = sources(a.driver, a.repeat)
    hb = min((e for e in hist if e['label_s'] is not None), key=lambda e: e['label_s'])
    centre = np.clip(np.asarray(hb_p) + .15, -1, 1)
    st = {'driver': a.driver, 'repeat': a.repeat, 'sigma_seed_s': 0.0, 'evals': [], 'batches': [], 'agent': None, 'restart': 0,
          'designing': False, 'arm': 'TuRBO-T smoke (fake labels)', 'sources': source_info(src, ref)}

    def one(x):
        if x['source'] == 'history_best':
            return {'label_s': hb['label_s'], 'reason': 'smoke: history label', 'cached_from': 'history'}
        return {'label_s': fake_label(x['p'], centre, hb['label_s'] - .2), 'reason': 'smoke: fake label'}

    t0 = time.time()
    rdir = Path(a.out)
    search_loop(st, rdir, a.budget, a.repeat, hist, hb_p, src, one, 1, save=True, out=lambda s: print(s, flush=True))
    keys = [e['key'] for e in st['evals']]
    print(json.dumps({'total_s': round(time.time() - t0, 1), 'driven': len(keys), 'distinct': len(set(keys)),
                      'in_history': sum(k in {e['key'] for e in hist} for k in keys[1:]),
                      'source_setups_driven': sum(bool(e['source_drivers']) for e in st['evals']),
                      'plan_s': [b.get('plan_s') for b in st['batches']],
                      'fit_s': [b.get('gp', {}).get('fit_s') for b in st['batches']],
                      'noise_s2': [b.get('gp', {}).get('noise_s2') for b in st['batches']],
                      'starts': [[(s['nit'], s['success']) for s in (b.get('gp', {}).get('starts') or [])] for b in st['batches']]},
                     indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--driver', required=True)
    r.add_argument('--base', required=True, type=Path)
    r.add_argument('--repeat', type=int, default=0)
    r.add_argument('--budget', type=int, default=49)
    r.add_argument('--procs', type=int, default=8)
    r.add_argument('--device', default='cpu')
    for name in ('status', 'check', 'replay', 'parity', 'centre', 'smoke'):
        s = sub.add_parser(name)
        s.add_argument('--driver', required=True)
        s.add_argument('--repeat', type=int, default=0)
        if name == 'replay':
            s.add_argument('--gp', choices=('a3', 'pinned', 'fast'), default='a3')
            s.add_argument('--no-dedupe', action='store_true')
            s.add_argument('--sources', action='store_true')
        if name == 'smoke':
            s.add_argument('--out', required=True)
            s.add_argument('--budget', type=int, default=49)
    for s in sub.choices.values():
        s.add_argument('--session', type=int, required=True, help='history session s (the history test; sets DCSRL_HISTORY_SESSION)')
    a = ap.parse_args()
    os.environ['DCSRL_HISTORY_SESSION'] = str(a.session)     # before dcsrl.history_start is imported (it reads the session once)
    if a.session != a.repeat:
        raise SystemExit('--session and --repeat differ: every history-test arm runs repeat s on session s')
    a.hb = True
    rc = {'run': cmd_run, 'status': cmd_status, 'check': cmd_check, 'replay': cmd_replay, 'parity': cmd_parity, 'centre': cmd_centre,
          'smoke': cmd_smoke}[a.cmd](a)
    if a.cmd == 'replay' and not rc:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
