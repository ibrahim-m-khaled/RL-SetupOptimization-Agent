"""Corrected RL for R6b (Ibrahim, 23 Dec 2026 ~22:00 EET): V4's method without target-driver history, for the R6b table next to the
saved TuRBO r0-r9 and CMA-ES r0-r9 (runs/search/r6b_v3/ac_sf70h_v3/jad-v2-accept, read only). EXPLORATORY: all R6b baseline
outcomes were inspected before this variant was written. Isolated: this untracked file only; no tracked file changes; its own variant
ID, run folder (runs/search/r6b_v3/ac_sf70h_v3/r6b-clean/) and work folder (runs/r6b_rl/).

Variant r6b_critic_ppo_obj_rank = dcsrl.critic_search VARIANTS['critic_ppo_history_obj_rank'] (V4, imported unchanged) with
history=False and nothing else changed: anchor-relative objective (expected_reward), rank-weighted PPO-clip actor update on the
batch's real driven picks, fixed spread of one click, KL(old || new) <= 0.5 with back-tracking, online critic fine-tune after every
batch (own rows weighted n_others / n_own), actor pre-trained against the critic (400 steps; anchors = AC default + the source
drivers' drivable setups), 256 candidates, batches of 8, at most 2 clicks per knob.
Without target-driver history:
  - the critic's source data are Jad's three v3 drivers (attacker_v3, real_a_v3, wide_v3; dcsrl.critic_search.train_critic,
    unchanged) with STYLE-FREE clean7 labels (DCSRL_LABEL_RULE=clean7 is set here before dcsrl.jobs is imported);
  - no R6b outcome is used except the shared start batch (AC default + QSS ranks 1-7: the same 8 setups, in the same order, as
    every R6b baseline);
  - V4 fine-tuned its critic on all of the driver's own data before pre-training the actor and picking (its history, which
    contains its start setup). Here the driver's own data before the first pick are the 8 start setups, so the order is: start
    batch -> critic fine-tune on it (CriticSearch._update_critic, unchanged) -> actor pre-training -> search batches.
Same as the R6b baselines: frozen 3.4M checkpoint (dcsrl.r6b_job, unchanged: r6b-clean label, 8 alternate starts, >= 7 clean), the 8
start setups (policy_search.PREP) + 40 new = 48 evaluations, 8 jobs in parallel, the static feasibility check of the CMA-ES
baseline (policy_search.feasible; infeasible candidates are never driven or counted), an undrivable setup is a None label that
counts. The last batch is cut so that exactly 48 setups are evaluated.
R6b's evaluator is deterministic (CMA-ES r0-r9 drove the 8 start setups ten times each with identical labels; label_cache raises if
any setup ever got two labels), so a setup that a saved R6b run already evaluated gets that label instead of a new drive (TuRBO
r1-r9 did the same for the start batch). Reuse never informs a pick: the label arrives only after the setup was picked. Hits are
recorded per evaluation ('cached_from').

    python scripts/r6b_rl.py check                    # fairness, leakage, isolation checks (no driving) -> runs/r6b_rl/check.json
    python scripts/r6b_rl.py selftest [--scenario S]  # synthetic pipeline (mock driver; real critic, pre-training and updates)
    python scripts/r6b_rl.py selftest --summary       # all scenarios passed? resumed run identical to the uninterrupted one?
    python scripts/r6b_rl.py run --repeat K           # one search -> runs/search/r6b_v3/ac_sf70h_v3/r6b-clean/r6b_critic_ppo_obj_rank_rK
    python scripts/r6b_rl.py verify --repeat K        # mechanical check of a finished search (exit 1 on any failure)
    python scripts/r6b_rl.py table                    # incremental table: TuRBO, CMA-ES, corrected RL (partial until 10 repeats)
"""
import argparse
import dataclasses
import datetime as dt
import importlib.util
import json
import math
import os
import statistics as stt
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if os.environ.get('DCSRL_LABEL_RULE', 'clean7') != 'clean7':
    raise SystemExit('scripts/r6b_rl.py uses style-free (clean7) labels for the source drivers; unset DCSRL_LABEL_RULE')
os.environ['DCSRL_LABEL_RULE'] = 'clean7'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from dcsrl.paths import RUNS, configure  # noqa: E402

configure()
import numpy as np                                                    # noqa: E402
from dcsrl import jobs, problem, r6b_job                               # noqa: E402
from dcsrl import backend as sdb                                       # noqa: E402
from dcsrl.critic_search import VARIANTS, CriticSearch, actor_reward, train_critic  # noqa: E402
from policy_search import PREP, feasible, seed_of                      # noqa: E402

VARIANT = 'r6b_critic_ppo_obj_rank'
V4 = 'critic_ppo_history_obj_rank'
CFG = dataclasses.replace(VARIANTS[V4], history=False)
DRIVER = r6b_job.DRIVER
CKPT = r6b_job.CKPT
SOURCE_DRIVERS = ('attacker_v3', 'real_a_v3', 'wide_v3')
BUDGET, N_START = 48, 8
CAR = 'ac_sf70h_v3'
BASE_DIR = RUNS / 'search' / DRIVER / CAR / 'jad-v2-accept'          # saved R6b baselines, read only
OUT_DIR = RUNS / 'search' / DRIVER / CAR / 'r6b-clean'                # this variant's searches
WORK = RUNS / 'r6b_rl'                                                # checks, self-tests, tables
START_KEYS = ['f0e223960edf6e3a', '403dbefcfebc203a', '67c2c4c4f2e1a43e', '3fa4e6e9a95ed3d7', 'f200db23e5142b21',
              '7b17b07e2da45b9f', '0ea7ff0166d1341c', 'd48365c4516ec015']
DEFAULT_LABEL = 86.2791587829252                                      # the AC default under r6b-clean (start batch, j 0)
FIRST_BASELINE_START = dt.datetime(2026, 12, 22, 21, 25, 34)         # r6b_v3_turbo_restart_r0 start (runs/v3/progress.log)
RL_REPO, OCD_F1 = r6b_job.RL_REPO, r6b_job.OCD_F1
QUEUE_NAME = 'r6b_v3_rlc_r{}'                                         # progress.log / done-marker name of repeat K
KS = (8, 16, 24, 32, 40, 48)
_SC = None


def run_dir(repeat):
    return OUT_DIR / f'{VARIANT}_r{int(repeat)}'


def baseline_dirs():
    return [d for d in sorted(BASE_DIR.glob('*_r*')) if (d / 'state.json').exists()]


def label_cache(exclude=None, include_rl=True):
    """{key: (label, run)} of every setup a saved R6b search evaluated; raises if one setup ever got two different labels."""
    cache = {}
    dirs = baseline_dirs()
    if include_rl:
        dirs += [d for d in sorted(OUT_DIR.glob(f'{VARIANT}_r*')) if (d / 'state.json').exists()]
    for d in dirs:
        if exclude is not None and d.resolve() == Path(exclude).resolve():
            continue
        for e in json.loads((d / 'state.json').read_text())['evals']:
            k, lab = e['key'], e['label_s']
            if k in cache and cache[k][0] != lab:
                raise RuntimeError(f'R6b evaluator not deterministic? {k}: {cache[k]} vs {lab} ({d.name})')
            cache.setdefault(k, (lab, f'{d.parent.name}/{d.name}'))
    return cache


def config_diff(a, b):
    da, db = dataclasses.asdict(a), dataclasses.asdict(b)
    return {k: (da.get(k), db.get(k)) for k in sorted(set(da) | set(db)) if da.get(k) != db.get(k)}


def critic_and_data():
    ens, data, h = train_critic(DRIVER)
    if tuple(sorted(data)) != SOURCE_DRIVERS:
        raise RuntimeError(f'critic source drivers {sorted(data)} != {SOURCE_DRIVERS}')
    info = {'trained_on': sorted(data), 'data_hash': h, 'n_setups': {d: int(len(v['X'])) for d, v in data.items()},
            'n_drivable': {d: int(v['drivable'].sum()) for d, v in data.items()}, 'inputs': 'knobs only',
            'label_rule_source_drivers': jobs.LABEL_RULE, 'fixed_during_search': False, 'history': None,
            'start_batch_finetune': 'before actor pre-training and the first pick', 'variant_of': V4,
            'config_diff_vs_V4': {k: list(v) for k, v in config_diff(VARIANTS[V4], CFG).items()}}
    others = (np.vstack([v['X'] for v in data.values()]), np.concatenate([v['drivable'] for v in data.values()]),
              np.concatenate([v['gain'] for v in data.values()]))
    return ens, data, h, info, others


def pretrain_anchors(data):
    return [problem.default_setup().to_dict()] + [s for v in data.values() for s, ok in zip(v['setups'], v['drivable']) if ok]


def start_setups():
    prep = json.loads(PREP.read_text())
    out = [(problem.setup_of(s['p']), s['source']) for s in prep['start']]
    if [s.digest() for s, _ in out] != START_KEYS:
        raise RuntimeError("the start batch differs from the R6b baselines' 8 start setups")
    return out


def make_search(seed, ens, info, others):
    search = CriticSearch(seed, CFG, ens, info, others, DEFAULT_LABEL, None)
    search.r6b_cache_hits = {}
    return search


def _save(search, rdir, timing):
    for e in search.evals:
        if e['key'] in search.r6b_cache_hits and 'cached_from' not in e:
            e['cached_from'] = search.r6b_cache_hits[e['key']]
    search.save(rdir)
    tmp = rdir / 'timing.json.tmp'
    tmp.write_text(json.dumps(timing, indent=1))
    tmp.replace(rdir / 'timing.json')


def run_search(search, rdir, anchors, budget=BUDGET, log=print):
    """Shared by `run` and `selftest`. Start batch (labels from the cache), critic fine-tune on it, actor pre-training, then V4
    batches until `budget` evaluations (the last batch cut to fit). Resumable: search.pkl after every batch."""
    tp = rdir / 'timing.json'
    timing = json.loads(tp.read_text()) if tp.exists() and search.log else {'batches': []}
    if not search.log:
        t0 = time.time()
        search.start(start_setups())
        t1 = time.time()
        search._update_critic(1)          # V4 picks with a critic fine-tuned on all own data; without history: the start batch
        t2 = time.time()
        search.do_pretrain(anchors)
        t3 = time.time()
        timing.update(start_s=round(t1 - t0, 1), start_finetune_s=round(t2 - t1, 1), pretrain_s=round(t3 - t2, 1))
        _save(search, rdir, timing)
        pl = search.pretrain_log
        log(f"batch 1: start batch, best {search.best()['label_s']:.4f}; critic fine-tuned on {search.critic_log[-1]} in {t2 - t1:.0f} s; "
            f"pre-training {t3 - t2:.0f} s: {json.dumps(pl[0])} -> {json.dumps(pl[-1])}")
    while search.n_driven < budget:
        b = len(search.log) + 1
        full = search.cfg
        if budget - search.n_driven < full.batch:          # CriticConfig is frozen: swap in a copy with a smaller batch
            search.cfg = dataclasses.replace(full, batch=budget - search.n_driven)
        t0, d0 = time.time(), getattr(search, 'r6b_drive_s', 0.)
        try:
            lg = search.step(b)
        finally:
            search.cfg = full
        dt_b = time.time() - t0
        drive_b = getattr(search, 'r6b_drive_s', 0.) - d0
        timing['batches'].append({'batch': b, 'total_s': round(dt_b, 1), 'drive_s': round(drive_b, 1), 'other_s': round(dt_b - drive_b, 1)})
        _save(search, rdir, timing)
        best = lg.get('best_s')
        log(f"batch {b}: {lg['n_new']} new ({lg['n_infeasible']} infeasible skipped), labels "
            f"{[x and round(x, 4) for x in lg['new_labels']]}; P {[round(x, 3) for x in lg.get('critic_p', [])]}; anchor "
            f"{lg.get('anchor_s', float('nan')):.4f}; best {best if best is not None else float('nan'):.4f}; updated {lg.get('updated')} "
            f"kl {lg.get('kl')}; driven {search.n_driven}; {dt_b:.0f} s ({dt_b - drive_b:.0f} s not driving)")
        if lg['n_new'] == 0:
            log('no new setup found around the anchor: stop')
            break


# ------------------------------------------------------------------------------------------------------------------------------ run

def cmd_run(a):
    rdir = run_dir(a.repeat)
    identity = jobs.driver_identity(DRIVER, CKPT)
    ens, data, h, info, others = critic_and_data()
    chk = json.loads((WORK / 'check.json').read_text()) if (WORK / 'check.json').exists() else {}
    if chk.get('verdict') != 'PASS' or (chk.get('critic') or {}).get('data_hash') != h:
        raise SystemExit('run `scripts/r6b_rl.py check` first (it must pass with this critic data hash)')
    meta_path = rdir / 'meta.json'
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta['driver_identity'] != identity or meta['critic']['data_hash'] != h:
            raise SystemExit(f'{rdir} belongs to a different checkpoint or critic; use another repeat')
    if (rdir / 'search.pkl').exists():
        search = CriticSearch.load(rdir)
        print(f'resuming {rdir.name} at {search.n_driven} evaluations', flush=True)
    else:
        search = make_search(seed_of(a.repeat, 0), ens, info, others)
    cache = label_cache(exclude=rdir)

    def drive(setups):
        t0 = time.time()
        j0 = search.n_driven
        labels, todo = [None] * len(setups), []
        for i, s in enumerate(setups):
            k = s.digest()
            if k in cache:
                labels[i] = cache[k][0]
                search.r6b_cache_hits[k] = cache[k][1]
            else:
                todo.append((i, s))

        def one(i_s):
            i, s = i_s
            j = j0 + i
            out = rdir / 'jobs' / f'j{j:03d}_{s.digest()}_s{seed_of(a.repeat, j)}'
            return i, jobs.run(DRIVER, CKPT, s, seed_of(a.repeat, j), out)['label_s']
        with ThreadPoolExecutor(max(1, a.procs)) as ex:
            for i, lab in ex.map(one, todo):
                labels[i] = lab
        search.r6b_drive_s = getattr(search, 'r6b_drive_s', 0.) + time.time() - t0
        return labels

    search.bind(drive, feasible, [0.])
    rdir.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps({'variant': VARIANT, 'driver': DRIVER, 'base': str(CKPT), 'driver_identity': identity,
                                     'device': 'cpu', 'budget': BUDGET, 'procs': a.procs, 'critic': info,
                                     'config': dataclasses.asdict(CFG), 'script': 'scripts/r6b_rl.py'}, indent=1, default=str))
    run_search(search, rdir, pretrain_anchors(data), log=lambda m: print(m, flush=True))
    b = search.best()
    new = [e for e in search.evals if e['j'] >= N_START]
    print(f"done: best {b['label_s']:.4f} ({b['source']}, j {b['j']}); new drivable {sum(e['label_s'] is not None for e in new)}/{len(new)}; "
          f"labels reused {len(search.r6b_cache_hits)} (start batch {sum(k in search.r6b_cache_hits for k in START_KEYS)})", flush=True)
    return 0 if search.n_driven == BUDGET else 1


# ------------------------------------------------------------------------------------------------------------------------------ checks

def _baseline_identities():
    out = []
    for d in baseline_dirs():
        src = d / 'meta.json' if (d / 'meta.json').exists() else d / 'state.json'
        out.append(json.loads(src.read_text()).get('driver_identity'))
    return out


def _newer_files(root, since, skip=('runs', '.git', '__pycache__', '.venv')):
    ts, out = since.timestamp(), []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [x for x in dirnames if x not in skip]
        for f in filenames:
            p = Path(dirpath) / f
            try:
                if not f.endswith('.pyc') and p.stat().st_mtime > ts:
                    out.append(str(p))
            except OSError:
                pass
    return out


def cmd_check(a):
    res, fails = {}, []

    def need(ok, what):
        res[what] = bool(ok)
        if not ok:
            fails.append(what)
    need(config_diff(VARIANTS[V4], CFG) == {'history': (True, False)}, 'config = V4 (critic_ppo_history_obj_rank) except history=False')
    res['config'] = dataclasses.asdict(CFG)
    need(sdb.car_preset_name() == CAR, f'car preset {CAR}')
    public = getattr(a, 'public', False)     # --public: fresh clone of the public release (no bf1486c7 history, new file times)
    if public:
        res['public_release'] = 'original-checkout guards skipped (git history, file times): a fresh clone of the public release has neither'
    else:
        g = subprocess.run(['git', '--no-optional-locks', 'diff', '--quiet', 'bf1486c7', '--', 'scripts', 'dcsrl'], cwd=ROOT)
        need(g.returncode == 0, 'isolation: tracked scripts/ and dcsrl/ files equal bf1486c7 (stage-2 code untouched)')
    ident = jobs.driver_identity(DRIVER, CKPT)
    res['driver_identity'] = ident
    ids = _baseline_identities()
    need(len(ids) == 20 and all(x == ident for x in ids),
         'driver identity (3.4M checkpoint sha256, run config, r6b-clean, 8 starts, >= 7 clean) = all 20 baselines')
    need(ident['base_sha256'] == r6b_job.CKPT_SHA256, 'checkpoint sha256 = the frozen 3.4M')
    if not public:
        ev_m = dt.datetime.fromtimestamp((RL_REPO / 'scripts' / 'eval_setup.py').stat().st_mtime)
        res['eval_setup_mtime'] = ev_m.isoformat(timespec='seconds')
        need(ev_m < FIRST_BASELINE_START, 'evaluator eval_setup.py last changed before the first R6b baseline')
        newer = _newer_files(RL_REPO, FIRST_BASELINE_START) + _newer_files(OCD_F1, FIRST_BASELINE_START)
        res['files_changed_since_first_baseline'] = newer[:20]
        need(not newer, 'no file of the evaluator repository (outside runs/) or of the f1 OCD build changed since the first baseline')
    need([s.digest() for s, _ in start_setups()] == START_KEYS, "start batch = the baselines' 8 setups, same order")
    need(problem.default_setup().digest() == START_KEYS[0], 'AC default setup (first pre-training anchor) = start setup j 0')
    cache = label_cache(include_rl=False)
    starts = [cache.get(k) for k in START_KEYS]
    need(all(x is not None for x in starts) and starts[0][0] == DEFAULT_LABEL and all(x[0] is None for x in starts[1:]),
         'start labels from the baselines: default 86.2792 s valid, QSS ranks 1-7 undrivable')
    res['label_cache'] = {'setups': len(cache), 'from_runs': len(baseline_dirs()), 'consistent': True}
    t0 = time.time()
    ens, data, h, info, others = critic_and_data()
    res['critic_s'] = round(time.time() - t0, 1)
    res['critic'] = info
    need(DRIVER not in data and not any('r6b' in r for v in data.values() for r in v['runs']), 'no R6b row in the critic data')
    need(jobs.LABEL_RULE == 'clean7', 'source drivers labelled with the style-free clean7 rule')
    need(len(others[0]) == sum(info['n_setups'].values()), 'critic fine-tune rows = the three source drivers only')
    anchors = pretrain_anchors(data)
    res['pretrain_anchors'] = len(anchors)
    own_keys = {k for v in data.values() for k in v['keys']}
    res['setups_in_both_r6b_runs_and_critic_data'] = len(set(cache) & own_keys)
    res['note_overlap'] = "same knob grid: such setups carry the SOURCE drivers' labels in the critic data, never R6b's"
    res['fails'] = fails
    res['verdict'] = 'PASS' if not fails else 'FAIL'
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / 'check.json').write_text(json.dumps(res, indent=1, default=str))
    for k, v in res.items():
        if isinstance(v, bool):
            print(('PASS ' if v else 'FAIL ') + k)
    print(f"critic: {info['n_setups']} rows, drivable {info['n_drivable']}, hash {h}, built/loaded in {res['critic_s']} s; "
          f"pre-training anchors {len(anchors)}; label cache {res['label_cache']}; "
          f"setups in both R6b runs and the critic data: {res['setups_in_both_r6b_runs_and_critic_data']}")
    print('CHECK', res['verdict'])
    return 0 if not fails else 1


def _stage2_complete():
    global _SC
    if _SC is None:
        spec = importlib.util.spec_from_file_location('stage2_complete', ROOT / 'scripts' / 'stage2_complete.py')
        _SC = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_SC)
    return _SC


def verify_state(state, meta, expect_hash=None, budget=BUDGET, search=None):
    """Mechanical check of one finished search; [] = pass."""
    codes = []
    ev = sorted(state['evals'], key=lambda e: e['j'])
    if [e['j'] for e in ev] != list(range(budget)):
        codes.append(f'evaluations are not j 0..{budget - 1} ({len(ev)})')
    if [e['key'] for e in ev[:N_START]] != START_KEYS:
        codes.append('start batch differs')
    base = label_cache(include_rl=False)
    if any(e['label_s'] != base[e['key']][0] for e in ev[:N_START] if e['key'] in base):
        codes.append('start labels differ from the baselines')
    new = ev[N_START:]
    keys = [e['key'] for e in new]
    if len(set(keys)) != len(keys) or set(keys) & set(START_KEYS):
        codes.append('a new setup repeats another or the start batch')
    if any(e['label_s'] is not None and not (isinstance(e['label_s'], float) and math.isfinite(e['label_s']) and e['label_s'] > 0)
           for e in ev):
        codes.append('a label is neither None nor a finite positive lap')
    if any(e.get('source') != 'policy' for e in new):
        codes.append('a new setup is not a policy pick')
    if state.get('config') != json.loads(json.dumps(dataclasses.asdict(CFG), default=float)):
        codes.append('config differs from the variant')
    if not state.get('pretrain_log'):
        codes.append('actor not pre-trained')
    crit = state.get('critic') or {}
    if tuple(crit.get('trained_on') or ()) != SOURCE_DRIVERS or crit.get('label_rule_source_drivers') != 'clean7':
        codes.append('critic source data are not the three source drivers under clean7')
    if expect_hash and crit.get('data_hash') != expect_hash:
        codes.append('critic data hash differs from the checked one')
    codes += _stage2_complete()._critic_codes(state)
    lg = [e for e in state['log'] if e.get('batch', 0) >= 2]
    for e in lg:
        b = e['batch']
        if e.get('updated') and e.get('kl') is not None and e['kl'] > CFG.max_kl * (1 + 1e-9):
            codes.append(f'batch {b}: KL {e["kl"]} > cap')
        if any(abs(x - 1.0) > 1e-6 for x in e.get('std_clicks') or []):
            codes.append(f'batch {b}: spread is not one click')
        if e.get('objective') != 'anchor':
            codes.append(f'batch {b}: objective {e.get("objective")}')
        prior = [x['label_s'] for x in ev if x['batch'] < b and x['label_s'] is not None]
        if e.get('anchor_s') is None or not prior or abs(e['anchor_s'] - min(prior)) > 1e-12:
            codes.append(f'batch {b}: anchor is not the best lap so far')
        sc_ = e.get('critic_score') or []
        if any(x < y - 1e-12 for x, y in zip(sc_, sc_[1:])):
            codes.append(f'batch {b}: picks not in descending expected-reward order')
        if not e.get('updated') and e.get('n_valid', 0):
            codes.append(f'batch {b}: {e["n_valid"]} valid picks and no actor update ({e.get("reason")})')
        if e.get('updated') and e.get('n_valid', 0) == 0:
            codes.append(f'batch {b}: actor updated without a valid pick')
        labs = e.get('new_labels') or []
        if e.get('updated') and e.get('reward_mean') is not None and labs:
            r = [actor_reward(e['anchor_s'], x, CFG.crash_reward) for x in labs]
            if abs(float(np.mean(r)) - e['reward_mean']) > 1e-9:
                codes.append(f'batch {b}: actor reward {e["reward_mean"]} != mean(anchor lap - lap, crash {CFG.crash_reward})')
    cl = state.get('critic_log') or []
    if not cl or cl[0].get('batch') != 1 or cl[0].get('n_own') != N_START:
        codes.append('no critic fine-tune on the start batch before the first pick')
    if [c['batch'] for c in cl[1:]] != [e['batch'] for e in lg]:
        codes.append('critic not fine-tuned after every batch')
    for c in cl:
        if c.get('n_own') != sum(1 for x in ev if x['batch'] <= c['batch']):
            codes.append(f"critic fine-tune at batch {c['batch']} used {c.get('n_own')} own rows, not exactly this search's")
    if meta is not None:
        if meta.get('driver_identity') != jobs.driver_identity(DRIVER, CKPT):
            codes.append('driver identity differs from the baselines')
        if meta.get('critic', {}).get('data_hash') != crit.get('data_hash'):
            codes.append('meta and state critic hashes differ')
    if search is not None:
        if search.history is not None:
            codes.append('the search has a target-driver history')
        if search.default_label != DEFAULT_LABEL:
            codes.append('default label differs from the start batch default')
        if any(search.labels.get(x['key'], 'missing') != x['label_s'] for x in ev):
            codes.append('search.pkl and state.json disagree')
    return codes


def cmd_verify(a):
    rdir = run_dir(a.repeat)
    state = json.loads((rdir / 'state.json').read_text())
    meta = json.loads((rdir / 'meta.json').read_text())
    chk = json.loads((WORK / 'check.json').read_text()) if (WORK / 'check.json').exists() else {}
    codes = verify_state(state, meta, (chk.get('critic') or {}).get('data_hash'), search=CriticSearch.load(rdir))
    print('VERIFY', rdir.name, 'PASS' if not codes else 'FAIL: ' + '; '.join(codes))
    return 0 if not codes else 1


# ------------------------------------------------------------------------------------------------------------------------------ self-test

def mock_label(setup):
    """Synthetic driver: deterministic, no simulator. About a third of new setups undrivable (by key); laps vary smoothly."""
    k = setup.digest()
    if k == START_KEYS[0]:
        return DEFAULT_LABEL
    if k in START_KEYS:
        return None
    if int(k, 16) % 3 == 0:
        return None
    x = np.asarray(setup.to_normalized(), float)
    return float(DEFAULT_LABEL - 0.06 * x[7] + 0.04 * np.sum((x - 0.1) ** 2) / 15)


SCENARIOS = {          # name: (budget, batches where every new setup crashes, interrupt after this many evaluations)
    'A0_mixed': (48, (), None),
    'A1_mixed_resumed': (48, (), 24),
    'B_all_crash_b2_b3': (48, (2, 3), None),
    'D_budget44': (44, (), None),
}


def _selftest_one(name, ens, data, info, others):
    import shutil
    budget, crash_batches, cut = SCENARIOS[name]
    rdir = WORK / 'selftest' / name
    if rdir.exists():
        shutil.rmtree(rdir)
    rdir.mkdir(parents=True)
    start_cache = {k: lab for k, (lab, _) in label_cache(include_rl=False).items() if k in START_KEYS}
    seen, ref = [], {}

    def drive(setups):
        s_ = ref['s']
        batch = len(s_.log) + 1 if s_.log else 1
        labs = []
        for s in setups:
            k = s.digest()
            if k in start_cache:
                labs.append(start_cache[k])
                s_.r6b_cache_hits[k] = 'baseline'
                continue
            seen.append(k)
            labs.append(None if batch in crash_batches else mock_label(s))
        return labs
    t0 = time.time()
    ref['s'] = make_search(seed_of(0, 0), ens, info, others).bind(drive, feasible, [0.])
    lines = []
    anchors = pretrain_anchors(data)
    if cut:
        run_search(ref['s'], rdir, anchors, budget=cut, log=lines.append)
        ref['s'] = CriticSearch.load(rdir).bind(drive, feasible, [0.])        # what a restarted process does
        lines.append(f"--- reloaded from search.pkl at {ref['s'].n_driven} evaluations")
    run_search(ref['s'], rdir, anchors, budget=budget, log=lines.append)
    state = json.loads((rdir / 'state.json').read_text())
    codes = verify_state(state, None, budget=budget, search=CriticSearch.load(rdir))
    if set(seen) & set(START_KEYS):
        codes.append('the start batch reached the driver (should come from the cache)')
    if len(seen) != budget - N_START:
        codes.append(f'{len(seen)} setups reached the driver, expected {budget - N_START}')
    for b in crash_batches:
        e = [x for x in state['log'] if x.get('batch') == b][0]
        if e.get('updated') or e.get('reason') != 'no valid pick' or e.get('n_valid') != 0:
            codes.append(f"all-crash batch {b}: updated {e.get('updated')} reason {e.get('reason')}")
    tm = json.loads((rdir / 'timing.json').read_text())
    out = {'codes': codes, 'wall_s': round(time.time() - t0, 1), 'timing': tm, 'log': lines,
           'valid_new': sum(e['label_s'] is not None for e in state['evals'][N_START:]),
           'kl': [x.get('kl') for x in state['log'] if x.get('batch', 0) >= 2],
           'updated': [x.get('updated') for x in state['log'] if x.get('batch', 0) >= 2],
           'actor_mean_abs_clicks': [round(float(np.mean(np.abs(x['mean_clicks']))), 3) for x in state['log'] if x.get('mean_clicks')],
           'evals': [(e['j'], e['key'], e['label_s']) for e in state['evals']]}
    (rdir / 'result.json').write_text(json.dumps(out, indent=1, default=str))
    print(name, 'PASS' if not codes else 'FAIL ' + '; '.join(codes), f"{out['wall_s']:.0f} s; "
          f"timing {json.dumps({k: v for k, v in tm.items() if k != 'batches'})}; other_s per batch {[x['other_s'] for x in tm['batches']]}; "
          f"KL {out['kl']}; updated {out['updated']}", flush=True)
    return codes


def cmd_selftest(a):
    """Synthetic pipeline test into runs/r6b_rl/selftest/ (never runs/search): real critic, fine-tunes, pre-training and V4 updates;
    a deterministic mock driver instead of the simulator. A0 mixed outcomes; A1 = A0 interrupted at 24 evaluations and resumed from
    search.pkl (must equal A0 exactly); B every new setup crashes in batches 2-3; D budget 44 (last batch cut to 4)."""
    import torch
    torch.set_num_threads(int(os.environ.get('R6B_THREADS', '2')))
    if a.summary:
        res, fails = {}, []
        for name in SCENARIOS:
            p = WORK / 'selftest' / name / 'result.json'
            if not p.exists():
                fails.append(f'{name}: no result')
                continue
            r = json.loads(p.read_text())
            res[name] = {k: r[k] for k in ('codes', 'wall_s', 'valid_new', 'kl', 'updated', 'actor_mean_abs_clicks', 'timing')}
            fails += [f'{name}: {c}' for c in r['codes']]
        ev = {}
        for n in ('A0_mixed', 'A1_mixed_resumed'):
            p = WORK / 'selftest' / n / 'result.json'
            ev[n] = json.loads(p.read_text())['evals'] if p.exists() else None
        same = ev['A0_mixed'] is not None and ev['A0_mixed'] == ev['A1_mixed_resumed']
        res['resume_identical_to_uninterrupted'] = same
        if not same:
            fails.append('A1 (interrupted + resumed) differs from A0 (uninterrupted)')
        res['verdict'] = 'PASS' if not fails else 'FAIL'
        res['fails'] = fails
        (WORK / 'selftest.json').write_text(json.dumps(res, indent=1, default=str))
        for n in SCENARIOS:
            if n in res:
                print(n, 'PASS' if not res[n]['codes'] else res[n]['codes'], f"valid new {res[n]['valid_new']}, KL {res[n]['kl']}, "
                      f"updated {res[n]['updated']}, |actor mean| {res[n]['actor_mean_abs_clicks']}")
        print('resume identical to uninterrupted:', same)
        print('SELFTEST', res['verdict'], '; '.join(fails))
        return 0 if not fails else 1
    ens, data, h, info, others = critic_and_data()
    codes = []
    for name in ([a.scenario] if a.scenario else list(SCENARIOS)):
        codes += _selftest_one(name, ens, data, info, others)
    return 0 if not codes else 1


# ------------------------------------------------------------------------------------------------------------------------------ table

def _progress():
    p = RUNS / 'v3' / 'progress.log'
    return p.read_text().splitlines() if p.exists() else []


def _wall_min(name, prog):
    st = [ln for ln in prog if ln.startswith(f'=== {name} start ')]
    en = [ln for ln in prog if ln.startswith(f'=== {name} end ') and ln.rstrip().endswith('exit 0')]
    if not st or not en:
        return None
    t = lambda ln: dt.datetime.strptime('2026-12-' + ' '.join(ln.split()[3:5]), '%Y-%m-%d %H:%M:%S')  # noqa: E731
    return (t(en[-1]) - t(st[-1])).total_seconds() / 60


def _rows(runs, prog):
    rows = []
    for d, r, name in runs:
        if not (d / 'state.json').exists():
            continue
        ev = sorted(json.loads((d / 'state.json').read_text())['evals'], key=lambda e: e['j'])
        if len(ev) < BUDGET:
            continue
        labs = [e['label_s'] for e in ev[:BUDGET]]
        best = min(x for x in labs if x is not None)
        rows.append({'r': r, 'best': best, 'impr_ms': 1000 * (DEFAULT_LABEL - best), 'valid_new': sum(x is not None for x in labs[N_START:]),
                     'curve': [min(x for x in labs[:k] if x is not None) for k in KS], 'wall_min': _wall_min(name, prog),
                     'reused': sum(1 for e in ev[:BUDGET] if e.get('cached_from'))})
    return rows


def _summary(rs):
    best = [r['best'] for r in rs]
    imp = [r['impr_ms'] for r in rs]
    walls = [r['wall_min'] for r in rs if r['wall_min'] is not None]
    sd = lambda v: stt.stdev(v) if len(v) > 1 else float('nan')  # noqa: E731
    return {'n': len(rs), 'mean_best': stt.mean(best), 'sd_best': sd(best), 'median_best': stt.median(best),
            'mean_impr': stt.mean(imp), 'sd_impr': sd(imp), 'median_impr': stt.median(imp), 'best_best': min(best),
            'valid_pct': 100 * sum(r['valid_new'] for r in rs) / (40 * len(rs)), 'improved': sum(b < DEFAULT_LABEL for b in best),
            'wall_mean': stt.mean(walls) if walls else None, 'wall_min': min(walls) if walls else None,
            'wall_max': max(walls) if walls else None, 'curve': [stt.mean(r['curve'][i] for r in rs) for i in range(len(KS))],
            'evals_run': sum(BUDGET - r['reused'] for r in rs) / len(rs)}


def cmd_table(a):
    prog = _progress()
    arms = {'TuRBO': _rows([(BASE_DIR / f'turbo_restart_r{r}', r, f'r6b_v3_turbo_restart_r{r}') for r in range(10)], prog),
            'CMA-ES': _rows([(BASE_DIR / f'cma_r{r}', r, f'r6b_v3_cma_r{r}') for r in range(10)], prog),
            'Corrected RL': _rows([(run_dir(r), r, QUEUE_NAME.format(r)) for r in range(10)], prog)}
    chk = json.loads((WORK / 'check.json').read_text()) if (WORK / 'check.json').exists() else {}
    for row in arms['Corrected RL']:
        d = run_dir(row['r'])
        codes = verify_state(json.loads((d / 'state.json').read_text()), json.loads((d / 'meta.json').read_text()),
                             (chk.get('critic') or {}).get('data_hash'), search=CriticSearch.load(d))
        row['check'] = 'PASS' if not codes else 'FAIL'
    S = {k: _summary(v) if v else None for k, v in arms.items()}
    n_rl = len(arms['Corrected RL'])
    status = ('COMPLETE comparison (10 of 10 repeats)' if n_rl == 10 else
              f'PARTIAL: corrected RL has {n_rl} of 10 repeats, not a complete comparison')
    order = ('TuRBO', 'CMA-ES', 'Corrected RL')

    def row(label, f):
        return f'| {label} | ' + ' | '.join(f(S[k]) if S[k] else 'TBD' for k in order) + ' |'
    L = [f'# R6b comparison ({dt.datetime.now():%Y-%m-%d %H:%M} EET): {status}', '',
         'Exploratory: all R6b baseline outcomes were inspected before the corrected RL variant was written. Optimised lap = fastest '
         'valid lap among the 48 evaluations (the 8 shared start setups + 40 new); default 86.2792 s (r6b-clean label). Repeats are '
         'independent runs (not paired). Wall time includes reused labels (see "simulator evaluations run").', '',
         '| Metric | TuRBO | CMA-ES | Corrected RL |', '|---|---|---|---|',
         row('Repeats', lambda s: str(s['n'])),
         row('Evaluations per repeat', lambda s: str(BUDGET)),
         row('Default lap (s)', lambda s: f'{DEFAULT_LABEL:.3f}'),
         row('Mean optimised lap (s) (SD)', lambda s: f"{s['mean_best']:.3f} ({s['sd_best']:.3f})"),
         row('Median optimised lap (s)', lambda s: f"{s['median_best']:.3f}"),
         row('Mean improvement (ms) (SD)', lambda s: f"{s['mean_impr']:.1f} ({s['sd_impr']:.1f})"),
         row('Median improvement (ms)', lambda s: f"{s['median_impr']:.1f}"),
         row('Best lap (s)', lambda s: f"{s['best_best']:.3f}"),
         row('Drivable new setups', lambda s: f"{s['valid_pct']:.1f}%"),
         row('Improved on the default', lambda s: f"{s['improved']}/{s['n']}"),
         row('Wall time per search (min), mean (range)',
             lambda s: '-' if s['wall_mean'] is None else f"{s['wall_mean']:.0f} ({s['wall_min']:.0f}-{s['wall_max']:.0f})"),
         row('Simulator evaluations run per search (mean)', lambda s: f"{s['evals_run']:.1f}"), '',
         '## Best-so-far lap after 8, 16, 24, 32, 40, 48 evaluations (mean over repeats)', '']
    for k in order:
        if S[k]:
            L.append(f"- {k} ({S[k]['n']} repeats): " + ', '.join(f'{x:.4f}' for x in S[k]['curve']))
    L += ['', '## Individual repeats', '',
          '| Arm | r | optimised lap (s) | improvement (ms) | drivable new /40 | wall (min) | labels reused | mechanical check |',
          '|---|---|---|---|---|---|---|---|']
    for k in order:
        for r in arms[k]:
            w = '-' if r['wall_min'] is None else f"{r['wall_min']:.0f}"
            L.append(f"| {k} | {r['r']} | {r['best']:.4f} | {r['impr_ms']:.1f} | {r['valid_new']} | {w} | {r['reused']} | {r.get('check', '-')} |")
    WORK.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime('%Y%m%d_%H%M%S')
    txt = '\n'.join(L) + '\n'
    (WORK / f'table_{stamp}.md').write_text(txt)
    (WORK / 'table_latest.md').write_text(txt)
    (WORK / 'table_latest.json').write_text(json.dumps({'status': status, 'summary': S, 'rows': arms}, indent=1, default=str))
    print(txt)
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--repeat', type=int, required=True)
    r.add_argument('--procs', type=int, default=8)
    v = sub.add_parser('verify')
    v.add_argument('--repeat', type=int, required=True)
    sub.add_parser('check').add_argument('--public', action='store_true', help='fresh clone of the public release: skip the '
                                         'original-checkout guards (git history, file times); every other check runs')
    s = sub.add_parser('selftest')
    s.add_argument('--scenario', choices=sorted(SCENARIOS))
    s.add_argument('--summary', action='store_true')
    sub.add_parser('table')
    a = ap.parse_args()
    if a.cmd == 'run':
        if not 0 <= a.repeat <= 9:
            raise SystemExit('repeats r0-r9 only')
        return cmd_run(a)
    return {'check': cmd_check, 'verify': cmd_verify, 'selftest': cmd_selftest, 'table': cmd_table}[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
