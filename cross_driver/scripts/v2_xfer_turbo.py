"""TuRBO-T on the V2 car, for Table IX of the 499 report (Ibrahim, 26 Dec 2026 ~08:19: "yes go ahead").

Written 26 Dec 2026 from 08:33 EET. EXPLORATORY row for a historical table. Isolated: this untracked file only (no tracked file
changes), its own run folders runs/search/<driver>/ac_sf70h_v2/v2-xfer/xfer_turbo_r<K>/ (outside jad-v2-accept, so no V2 data set,
critic data hash or label cache reads them) and the work folder runs/v2_xfer/. Nothing is driven before the reviewer has confirmed the
offline checks (Ibrahim's plan); `repro` and `run` refuse to start without the check files.

Why: in Table IX (~/Documents/report-499/main.tex, tab:v2search) the critic of critic-guided PPO was trained on the other two V2
drivers' laps; TuRBO and the other searchers had none. TuRBO-T gives TuRBO exactly that data and nothing else (TuRBO as is), as on
R6b (scripts/r6b_xfer_turbo.py) and in stage 2.

What it runs: the V2 TuRBO baseline's loop (scripts/turbo_restart.py cmd_run; its helpers imported unchanged: the 8 shared start
setups as batch 1, TuRBO-1 batches of 8, a restart below L_min or when the region holds no new setup, Latin-hypercube designs until 2
are drivable, budget 200, TuRBO's optimiser seeds, job seeds 40000 + 1000 repeat + j) with the frozen TuRBO-T changes of
dcsrl/turbo_transfer.py (imported unchanged):
  * the GP of the first trust region (restart 0) also holds every DRIVABLE row of the critic-guided PPO critic's data for this driver:
    dcsrl.turbo_transfer.source_data = the other two V2 drivers' policy_* and turbo_* runs under jad-v2-accept. Its data hash must
    equal critic_ppo_r0-r2/meta.json (attacker_v2 d9d4d0878298221d, real_a_v2 06bfbd335ef3f5d3, wide_v2 dc755ff01767a4b7). Each
    row is placed on this driver's default: y = D_target - (D_source - lap_source);
  * one learned noise variance (FastMaternGP); the trust-region centre is the best measured lap; a source setup may be proposed (it
    has no lap of this driver); later restarts see only their own laps.
Labels: the old V2 rule, as for Table IX's critic_ppo and TuRBO runs: dcsrl.jobs under jad-v2-accept (Jad's style check on the
standard lap included), the frozen V2 checkpoint, 8 alternate starts, >= 7 clean, device cpu, the V2 car (DCSRL_CAR unset =
configs/car_v2.json), the AC build of OCD_FIRST_LAP_DIR. NO label reuse: every setup of a run is driven by that run (the saved V2
TuRBO runs reused labels). In Table IX's runs a setup driven again on the same machine always gave the same lap (Mac: 9 / 9 / 61
setups of attacker_v2 / real_a_v2 / wide_v2 in 529 drives; PC: 58 / 32 setups in 344 drives; 0 differences), but the PC's lap differs
from the Mac's by 3e-8 to 4.2e-6 s for the same setup (10 + 10 setups driven on both, 0 drivability changes; check.json
'cross_machine'). The attacker_v2 / real_a_v2 policy_* and turbo_* runs were driven on the PC, every critic_* / td3_* run and every
wide_v2 run on this Mac (check.json 'machines', from each job's own argv). So `repro` re-drives Mac-driven critic_ppo setups and needs
every lap to be bit-identical, and these runs are driven on this Mac, as critic-guided PPO was.
Information TuRBO-T gets vs critic-guided PPO (disclosed, not equalised): the same source data set, but only its drivable rows (TuRBO-1
drops failures; PPO's critic also learns from the undrivable rows); no actor pre-training (TuRBO has no actor); the source rows leave
the GP at the first restart (frozen rule; the saved V2 TuRBO runs restarted after 80-104 setups), so 48 evaluations is the equal-data
comparison and each run's restart point is reported beside the 100 / 200 columns.
Execution detail (as scripts/r6b_xfer_turbo.py): this process runs Apple Accelerate on ONE thread, so GP fits are bit-reproducible and
a resumed run continues exactly as an uninterrupted one; the drive jobs keep their own environment.

    python scripts/v2_xfer_turbo.py check [--driver D]            sources, hash, identity, sigma, starts, job command (no driving)
    python scripts/v2_xfer_turbo.py replay [--driver D]           no driving: WITHOUT sources this loop must re-plan the saved V2
                                                                  TuRBO runs pick for pick (gate: wide_v2, planned on this Mac)
    python scripts/v2_xfer_turbo.py plan2 [--driver D]            no driving: batch 2 planned WITH the sources (full-size GP fit)
    python scripts/v2_xfer_turbo.py mock [--driver D] [--cut N]   no driving: source-enabled mock search (resume, budget, isolation)
    python scripts/v2_xfer_turbo.py repro                         DRIVES 26 jobs: old Mac critic_ppo setups must give the old laps
    python scripts/v2_xfer_turbo.py run --driver D --repeat K     one search of 200 (gated on all of the above)
    python scripts/v2_xfer_turbo.py verify --driver D --repeat K  a finished run's files and invariants (no driving)
"""
import os
# One BLAS thread in THIS process: the reason and the test are in scripts/r6b_xfer_turbo.py (runs/r6b_xfer/fit_once.jsonl,
# blas_pin_test.log). Set before numpy loads, put back after the imports, so the drive jobs get the environment they would have had.
_VECLIB_BEFORE = os.environ.get('VECLIB_MAXIMUM_THREADS')
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '4')   # as turbo_restart / turbo_transfer: cap BLAS threads before numpy loads
if (os.environ.get('DCSRL_LABEL_RULE') or 'jad-v2-accept') != 'jad-v2-accept':
    raise SystemExit('scripts/v2_xfer_turbo.py uses the old V2 label rule (jad-v2-accept, as Table IX); unset DCSRL_LABEL_RULE')
if 'DCSRL_CAR' in os.environ:
    raise SystemExit('scripts/v2_xfer_turbo.py drives the V2 car (the default configs/car_v2.json); unset DCSRL_CAR')
import argparse
import hashlib
import importlib.util
import json
import pickle
import re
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

from dcsrl import jobs, problem                          # noqa: E402
from dcsrl import ocd_critic as oc                       # noqa: E402
from dcsrl import turbo_transfer as tt                   # noqa: E402
from dcsrl.backend import car_preset_name                # noqa: E402
from dcsrl.paths import RUNS                             # noqa: E402
from rlsetup.a3 import search                            # noqa: E402
from rlsetup.a3.gp import MaternGP                       # noqa: E402

if _VECLIB_BEFORE is None:                               # the pin stays in this process only (see the top of the file)
    os.environ.pop('VECLIB_MAXIMUM_THREADS', None)
else:
    os.environ['VECLIB_MAXIMUM_THREADS'] = _VECLIB_BEFORE
BLAS = {'veclib_threads': 1, 'jobs_env_veclib': _VECLIB_BEFORE}

VARIANT = 'v2_xfer_turbo'
CAR = 'ac_sf70h_v2'
PROTO = 'jad-v2-accept'
WORK = RUNS / 'v2_xfer'
BUDGET, N_START = 200, 8
REPORT_AT = (48, 100, 200)
OCD_BUILD = os.environ.get('OCD_FIRST_LAP_DIR', '')   # the native OCD build (public release: scripts/env.sh; originally the Mac's build)
MAIN = ROOT  # READ ONLY: the original-car critic_ppo runs (public release: cross_driver/runs/search/*_v2)
AGENTS = ROOT / 'external' / 'style-rl' / 'agents'
ORDER = ('attacker_v2', 'real_a_v2', 'wide_v2')
DRIVERS = {      # checkpoint, critic_ppo critic data hash, source drivers, drivable source rows, saved V2 TuRBO runs (loop, machine)
    'attacker_v2': {'ckpt': AGENTS / 'attacker_monza_v2' / 'attacker_v2_250k.zip', 'hash': 'd9d4d0878298221d',
                    'sources': ('real_a_v2', 'wide_v2'), 'n_gp': 1648, 'saved': ('turbo_restart', 'PC')},
    'real_a_v2': {'ckpt': AGENTS / 'real_a_monza_v2' / 'real_a_v2_275k.zip', 'hash': '06bfbd335ef3f5d3',
                  'sources': ('attacker_v2', 'wide_v2'), 'n_gp': 1454, 'saved': ('turbo_long', 'PC')},
    'wide_v2': {'ckpt': AGENTS / 'wide_monza_v2' / 'wide_v2_225k.zip', 'hash': 'dc755ff01767a4b7',
                'sources': ('attacker_v2', 'real_a_v2'), 'n_gp': 2046, 'saved': ('turbo_restart', 'Mac')},
}
REPLAY_GATE = 'wide_v2'           # its saved TuRBO runs were planned on this Mac with this loop: they must replay pick for pick
GP_KEYS = ('gp', 'n_own', 'n_source', 'noise_std_units', 'noise_s2', 'y_sd_s', 'nll', 'signal_var', 'lengthscales', 'fit_s',
           'sample_s', 'starts')
REPRO_DRIVABLE = 3                # repro: the first 3 drivable setups + the first setup of every failure class, per driver
REPRO_FIELDS = ('label_s', 'reason', 'det_lap2_s', 'det_clean', 'det_end', 'starts_lap2_s', 'starts_clean', 'starts_ends', 'zone_D')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def base_dir(driver):                     # Table IX's V2 runs as copied into this worktree (read only)
    return RUNS / 'search' / driver / CAR / PROTO


def run_dir(driver, repeat):
    return RUNS / 'search' / driver / CAR / 'v2-xfer' / f'xfer_turbo_r{int(repeat)}'


def ppo_dir(driver, r):
    return MAIN / 'runs' / 'search' / driver / CAR / PROTO / f'critic_ppo_r{int(r)}'


def ppo_meta(driver, r):
    return json.loads((ppo_dir(driver, r) / 'meta.json').read_text())


def ppo_state(driver, r):
    return json.loads((ppo_dir(driver, r) / 'state.json').read_text())


def saved_names(driver):
    return [f"{DRIVERS[driver]['saved'][0]}_r{r}" for r in range(3)]


def saved_state(driver, name):
    return json.loads((base_dir(driver) / name / 'state.json').read_text())


def ppo_hashes(driver):
    return [ppo_meta(driver, r)['critic']['data_hash'] for r in range(3)]


def env_info():
    return {'DCSRL_CAR': os.environ.get('DCSRL_CAR'), 'car_preset': car_preset_name(), 'label_rule': jobs.LABEL_RULE,
            'style_protocol': jobs.STYLE_PROTOCOL, 'OCD_FIRST_LAP_DIR': os.environ.get('OCD_FIRST_LAP_DIR'),
            'python': sys.executable, 'script_sha256': sha(__file__)}


def env_ok():
    e = env_info()
    return (e['DCSRL_CAR'] is None and e['car_preset'] == CAR and e['label_rule'] == PROTO and e['style_protocol'] == PROTO
            and e['OCD_FIRST_LAP_DIR'] == OCD_BUILD)


def source_rows(driver):
    """dcsrl.turbo_transfer.source_data (unchanged) for a V2 driver; its hash must be the critic_ppo critic's (all 3 repeats)."""
    cfg = DRIVERS[driver]
    src = tt.source_data(driver)
    if tuple(src['drivers']) != cfg['sources']:
        raise SystemExit(f"{driver}: source drivers {src['drivers']} != {cfg['sources']}")
    want = {cfg['hash'], *ppo_hashes(driver)}
    if want != {src['hash']}:
        raise SystemExit(f"{driver}: source data hash {src['hash']} != critic_ppo critic data hash {sorted(want)}")
    if len(src['y']) != cfg['n_gp']:
        raise SystemExit(f"{driver}: {len(src['y'])} drivable source rows, expected {cfg['n_gp']}")
    return src


def source_info(driver, src):
    return {'hash': src['hash'], 'critic_ppo_hashes': ppo_hashes(driver), 'drivers': src['drivers'], 'default_s': src['default_s'],
            'n_rows': src['n_rows'], 'n_drivable': src['n_drivable'], 'n_gp_rows': len(src['y'])}


def sigma_identity(driver):
    cal = S.read(S.sigma_path(driver))
    return cal['sigma_seed_s'], cal['driver_identity'], cal.get('device'), cal.get('mean_s')


def start_batch(driver):
    prep = S.read(S.PREP)
    props = [{'p': s['p'], 'key': problem.key_of(s['p']), 'source': s['source'], 'repaired': False} for s in prep['start']]
    if [x['key'] for x in props] != [e['key'] for e in ppo_state(driver, 0)['evals'][:N_START]]:
        raise SystemExit(f"{driver}: the start batch differs from Table IX's critic_ppo start setups")
    return props


def search_loop(st, rdir, driver, repeat, budget, src, label_one, save=True, out=print, agent_kw=None):
    """scripts/turbo_restart.py cmd_run's loop (no --hb) with the TuRBO-T changes of scripts/turbo_transfer.py search_loop
    (line for line the loop of scripts/r6b_xfer_turbo.py; only the start batch is the V2 one)."""
    while len(st['evals']) < budget:
        evals = st['evals']
        b = len(st['batches']) + 1
        segment = [e for e in evals if e['restart'] == st['restart']]
        log = {'restart': st['restart']}
        t0 = time.time()
        if b == 1:
            kind, props = 'start', start_batch(driver)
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
            props, extra = TR.assemble(st['agent'].propose, evals, h['p'])   # source setups stay eligible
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
            f"({st['batches'][-1]['n_cached']} cached); L {log.get('L_after')}; best {best if best is None else round(best, 3)}; "
            f"driven {len(evals)}; plan {log['plan_s']} s" + (f"; GP {gp.get('gp')} own {gp.get('n_own')} + source "
                                                               f"{gp.get('n_source')}, noise {gp.get('noise_s2')} s^2, "
                                                               f"fit {gp.get('fit_s')} s" if gp else ''))
    return st


def new_state(driver, repeat, identity, sigma):
    return {'driver': driver, 'base': str(DRIVERS[driver]['ckpt']), 'driver_identity': identity, 'device': 'cpu',
            'repeat': int(repeat), 'sigma_seed_s': sigma, 'evals': [], 'batches': [], 'agent': None, 'restart': 0,
            'designing': False, 'blas': dict(BLAS), 'label_reuse': False}


def machine_of(result):
    return 'PC' if str(result['argv'][0]).lower().startswith('c:') else 'Mac'


def run_machines(driver):
    """{run folder: machine} of Table IX's saved runs of this driver in the main repository (from a job's own argv)."""
    out = {}
    for rd in sorted((MAIN / 'runs' / 'search' / driver / CAR / PROTO).glob('*_r*')):
        js = sorted(rd.glob('jobs/*/result.json'))
        out[rd.name] = machine_of(json.loads(js[0].read_text())) if js else 'no jobs (all labels reused)'
    return out


def cross_machine(driver, machines):
    """Labels of the same setup driven more than once in Table IX's saved runs (labels not reused): within one machine, and Mac vs PC."""
    by = {'Mac': {}, 'PC': {}}
    for name, m in machines.items():
        if m not in by:
            continue
        for e in json.loads((MAIN / 'runs' / 'search' / driver / CAR / PROTO / name / 'state.json').read_text())['evals']:
            if e.get('cached_from') is None:
                by[m].setdefault(e['key'], set()).add(e['label_s'])
    out = {m: {'setups': len(v), 'driven_with_2plus_labels': sum(len(s) > 1 for s in v.values())} for m, v in by.items()}
    common = sorted(set(by['Mac']) & set(by['PC']))
    diffs, flips = [], 0
    for k in common:
        a, b = next(iter(by['Mac'][k])), next(iter(by['PC'][k]))
        if (a is None) != (b is None):
            flips += 1
        elif a is not None:
            diffs.append(abs(a - b))
    out['mac_vs_pc'] = {'common_setups': len(common), 'drivability_flips': flips, 'both_drivable': len(diffs),
                        'max_abs_diff_s': max(diffs) if diffs else None, 'identical': sum(x == 0 for x in diffs)}
    return out


def setup_from_result(res):
    """The ACSetup a stored job drove (critic_ppo records keep only the key; the job's result.json keeps the setup)."""
    problem._init()
    from rlsetup.ac.knobs import ACSetup
    s = ACSetup.from_dict(res['setup'])
    if s.digest() != res['setup_digest']:
        raise SystemExit(f"setup of {res.get('argv', ['?'])[:1]} does not give its digest {res['setup_digest']}")
    return s


def norm_argv(argv, job_dir):
    out = []
    for x in argv:
        x = str(x).replace(str(job_dir), '<JOB>').replace(str(MAIN), '<ROOT>').replace(str(ROOT), '<ROOT>')
        out.append(x)
    return out


# ------------------------------------------------------------------------------------------------------------------------- commands
def check_driver(driver):
    cfg, res, fails = DRIVERS[driver], {}, []
    src = source_rows(driver)                                            # raises on a wrong hash / drivers / row count
    res['source'] = source_info(driver, src)
    if len(src['y']) != sum(src['n_drivable'].values()):
        fails.append('GP source rows != drivable rows')
    sig, ident, dev, mean_s = sigma_identity(driver)
    res['sigma'] = {'sigma_seed_s': sig, 'device': dev, 'mean_s': mean_s}
    if sig != 0.0 or dev != 'cpu':
        fails.append('sigma.json: sigma_seed_s != 0 or device != cpu')
    now = jobs.driver_identity(driver, cfg['ckpt'])
    res['identity_now'] = now
    others = {'sigma.json': ident, **{f'critic_ppo_r{r}': ppo_meta(driver, r)['driver_identity'] for r in range(3)},
              **{n: saved_state(driver, n)['driver_identity'] for n in saved_names(driver)}}
    res['identity_equal'] = {k: v == now for k, v in others.items()}
    if not all(res['identity_equal'].values()):
        fails.append('driver identity differs from the saved V2 runs')
    starts = [x['key'] for x in start_batch(driver)]
    lists = {**{f'critic_ppo_r{r}': [e['key'] for e in ppo_state(driver, r)['evals'][:N_START]] for r in range(3)},
             **{n: [e['key'] for e in saved_state(driver, n)['evals'][:N_START]] for n in saved_names(driver)}}
    res['starts_equal'] = {k: v == starts for k, v in lists.items()}
    if not all(res['starts_equal'].values()):
        fails.append('start setups differ')
    d_t = src['default_s'][driver]
    res['default'] = {'source_data_target_default_s': d_t, 'oc_default_label': float(oc.default_label(driver)), 'sigma_mean_s': mean_s,
                      'critic_ppo_r0_j0_label_s': ppo_state(driver, 0)['evals'][0]['label_s']}
    if not d_t == res['default']['oc_default_label'] == mean_s:
        fails.append('target default differs between source_data, ocd_critic and sigma.json')
    # the job command today vs the Mac critic_ppo job of the default setup (7 Dec), paths normalised
    old_dir = sorted((ppo_dir(driver, 0) / 'jobs').glob('j000_*'))[0]
    old = json.loads((old_dir / 'result.json').read_text())
    tmp = WORK / 'check_cmd' / driver / old_dir.name
    tmp.mkdir(parents=True, exist_ok=True)
    setup = setup_from_result(old)
    argv, _ = jobs.command(driver, Path(cfg['ckpt']).resolve(), setup, old['seed'], tmp, device='cpu', train_dir=tmp / 'train')
    a_old, a_new = norm_argv(old['argv'], old_dir), norm_argv(argv, tmp)
    res['job_command_equal'] = a_old == a_new
    if not res['job_command_equal']:
        res['job_command_diff'] = [[i, x, y] for i, (x, y) in enumerate(zip(a_old, a_new)) if x != y] + \
            ([['length', len(a_old), len(a_new)]] if len(a_old) != len(a_new) else [])
        fails.append('job command differs from the 7 Dec Mac critic_ppo job')
    res['style_contract_equal'] = old['style_contract'] == jobs.style_contract(jobs.driver_config(driver))
    res['setup_digest_equal'] = old['setup_digest'] == setup.digest() == ppo_state(driver, 0)['evals'][0]['key']
    res['job_identity_equal'] = old['job_identity'] == jobs.job_identity(driver, cfg['ckpt'], setup, old['seed'], device='cpu')
    for k in ('style_contract_equal', 'setup_digest_equal', 'job_identity_equal'):
        if not res[k]:
            fails.append(k.replace('_', ' ') + ': no')
    res['machines'] = run_machines(driver)
    res['cross_machine'] = cross_machine(driver, res['machines'])
    res['saved_turbo'] = {'runs': saved_names(driver), 'machine': cfg['saved'][1],
                          'restart_at_j': [next((e['j'] for e in saved_state(driver, n)['evals'] if e.get('restart', 0) > 0), None)
                                           for n in saved_names(driver)]}
    res['fails'] = fails
    return res


def cmd_check(a):
    out, fails = {'env': env_info(), 'blas': BLAS}, []
    if not env_ok():
        fails.append(f'environment: {env_info()}')
    for d in ([a.driver] if a.driver else ORDER):
        r = check_driver(d)
        out[d] = r
        fails += [f'{d}: {f}' for f in r['fails']]
    out['fails'] = fails
    out['verdict'] = 'PASS' if not fails else 'FAIL'
    WORK.mkdir(parents=True, exist_ok=True)
    name = 'check.json' if not a.driver else f'check_{a.driver}.json'
    (WORK / name).write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))
    print('CHECK', out['verdict'], '; '.join(fails))
    return 0 if not fails else 1


def cmd_replay(a):
    """Parity: without sources, A3's GP and no dedupe (TuRBO1T's A3 mode, as scripts/r6b_xfer_turbo.py replay), this loop must
    re-plan a saved V2 TuRBO run pick for pick from its own labels. Gate: wide_v2's turbo_restart_r0-r2 (planned on this Mac with
    this loop). attacker_v2's turbo_restart runs were planned on the PC (other floating point) and real_a_v2 has only turbo_long
    (A3's loop: no restart, no key dedupe), so those two are reported with the first difference and its cause, not gated."""
    out, bad = [], 0
    for d in ([a.driver] if a.driver else ORDER):
        for name in saved_names(d):
            saved = saved_state(d, name)
            r = int(name[-1])
            by_j = {e['j']: e for e in saved['evals']}
            st = new_state(d, r, saved['driver_identity'], saved['sigma_seed_s'])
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
            try:
                search_loop(st, None, d, r, len(saved['evals']), None, label_one, save=False, out=lambda m: None,
                            agent_kw={'gp_cls': MaternGP, 'dedupe': False})
                err = None
            except SystemExit as ex:              # e.g. no reliable centre after a divergence
                err = str(ex)
            same_batches = [b['batch'] for b in st['batches']] == [b['batch'] for b in saved['batches']]
            first = mism[0]['j'] if mism else None
            cause = None
            if name.startswith('turbo_long') and first is not None:
                rn = [b for b in saved['batches'] if b.get('restart_needed')]
                keys, dup = set(), None
                for e in saved['evals']:
                    if e['key'] in keys:
                        dup = e['j']
                        break
                    keys.add(e['key'])
                cause = {'first_restart_needed_batch': rn[0]['batch'] if rn else None,
                         'first_restart_needed_after_j': (max(e['j'] for e in saved['evals'] if e['batch'] <= rn[0]['batch'])
                                                         if rn else None),
                         'first_repeated_key_at_j': dup}
            gate = d == REPLAY_GATE
            line = {'driver': d, 'run': name, 'gate': gate, 'evals': len(st['evals']), 'pick_mismatches': len(mism),
                    'first_mismatch_j': first, 'first_mismatch': mism[:1], 'batches_same': same_batches,
                    'restarts_same': st['restart'] == saved.get('restart'), 'by_design_cause': cause, 'error': err,
                    's': round(time.time() - t0, 1)}
            if gate:
                bad += bool(mism) or not same_batches or err is not None
            out.append(line)
            print(json.dumps(line, default=str), flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    gated = [x for x in out if x['gate']]
    verdict = 'PASS' if bad == 0 and len(gated) == 3 else ('FAIL' if bad else 'INCOMPLETE')
    name = 'replay.json' if not a.driver else f'replay_{a.driver}.json'
    (WORK / name).write_text(json.dumps({'verdict': verdict, 'runs': out, 'script_sha256': sha(__file__)}, indent=1, default=str))
    print(f'replay {verdict}: {len(gated) - bad}/{len(gated)} gated runs (wide_v2) re-planned pick for pick; '
          f'{sum(1 for x in out if not x["gate"] and not x["pick_mismatches"])}/{sum(1 for x in out if not x["gate"])} others in full')
    return 0 if verdict == 'PASS' else 1


def start_labels(driver):
    """The 8 start setups' labels from the 7 Dec Mac critic_ppo_r0 run (read only; for the no-driving commands)."""
    return {e['key']: (e['label_s'], None) for e in ppo_state(driver, 0)['evals'][:N_START]}


def cmd_plan2(a):
    """Batch 2 planned WITH the sources from the start batch (no outcome beyond it); nothing is driven. Timing of the full fit."""
    out = {}
    for d in ([a.driver] if a.driver else ORDER):
        src = source_rows(d)
        sig, ident, _, _ = sigma_identity(d)
        st = new_state(d, a.repeat, ident, sig)
        lab = start_labels(d)

        def label_one(props):
            return [{'label_s': lab[x['key']][0]} for x in props]
        search_loop(st, None, d, a.repeat, N_START, src, label_one, save=False, out=lambda m: None)   # batch 1 only
        evals = st['evals']
        h = search.hand_over(evals, None)
        st['agent'] = tt.TuRBO1T(search.optimiser_seed(a.repeat), sig)
        t0 = time.time()
        st['agent'].begin_batch(2, evals, h['p'], source=src)
        props, extra = TR.assemble(st['agent'].propose, evals, h['p'])
        g = st['agent'].log[-1]
        res = {'driver': d, 'repeat': a.repeat, 'plan_s': round(time.time() - t0, 1),
               **{k: g.get(k) for k in GP_KEYS if k not in ('starts', 'lengthscales')},
               'centre_rule': g.get('centre_rule'), 'L': g.get('L'),
               'proposals': [{'key': x['key'], 'source_drivers': src['drove_key'].get(x['key'], [])} for x in props], **extra}
        out[d] = res
        print(json.dumps(res, default=str), flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / f'plan2_r{a.repeat}.json').write_text(json.dumps(out, indent=1, default=str))
    return 0


def mock_label(p, default):
    """Deterministic fake lap of a normalised setup (smooth bowl + a crash region), for the mechanics checks only."""
    p = np.asarray(p, float)
    if p[7] < -0.6 and p[1] > 0.2:            # an arbitrary undrivable corner
        return None
    return float(default - 0.3 + 0.4 * np.sum((p - 0.1) ** 2) / len(p))


def cmd_mock(a):
    """A SOURCE-ENABLED mock search, no driving (as scripts/r6b_xfer_turbo.py mock). All drivable source rows (as a real run), saved
    after every batch exactly as cmd_run (TR.save), start labels from the 7 Dec critic_ppo_r0 run, mock_label for every other setup
    (no label reuse, as cmd_run). Part A0 runs to 200 uninterrupted and keeps the search.pkl written after --cut evaluations; part A1
    (a NEW python process, as after a crash) loads it and continues to 200. Checks: resume (A1 = A0 bit for bit: evaluations, batches,
    restarts, GP fits), budget (j 0..199 once each, batches of <= 8), isolation (every label in a GP is one of this search's earlier
    evaluations in the current restart; a label looked up only for this search's own proposals, once each; the source rows, hash =
    the critic_ppo critic's, only in restart 0)."""
    import shutil
    import subprocess
    d = a.driver or ORDER[0]
    mdir = WORK / f'mock_{d}'
    src = source_rows(d)
    sig, ident, _, mean_s = sigma_identity(d)
    lab = start_labels(d)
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
            if x['j'] < N_START:
                res.append({'label_s': lab[x['key']][0], 'reason': 'critic_ppo_r0 start label'})
            else:
                res.append({'label_s': mock_label(x['p'], mean_s), 'reason': 'mock'})
        return res
    lines = []
    if a.part == 'A1':
        st = pickle.loads((mdir / f'A0_snapshot_{a.cut}.pkl').read_bytes())
        lines.append(f"A1: new process, loaded A0's search.pkl written at {len(st['evals'])} evaluations")
        rdir = mdir / 'A1'
        if rdir.exists():
            shutil.rmtree(rdir)
        search_loop(st, rdir, d, a.repeat, BUDGET, src, label_one, out=lines.append)
        (mdir / 'A1_rec.json').write_text(json.dumps({**rec, 'lines': lines, 'blas': BLAS,
                                                      'env_veclib': os.environ.get('VECLIB_MAXIMUM_THREADS')}, default=str))
        return 0
    if mdir.exists():
        shutil.rmtree(mdir)
    rdir = mdir / 'A0'
    st = new_state(d, a.repeat, ident, sig)
    st['source'] = source_info(d, src)
    st['variant'] = VARIANT + '_MOCK'
    t0 = time.time()

    def out(m):
        lines.append(m)
        print(m, flush=True)
        if len(st['evals']) == a.cut and not (mdir / f'A0_snapshot_{a.cut}.pkl').exists():
            shutil.copyfile(rdir / 'search.pkl', mdir / f'A0_snapshot_{a.cut}.pkl')
    search_loop(st, rdir, d, a.repeat, BUDGET, src, label_one, out=out)
    a0_s = time.time() - t0
    fails = []
    if not (mdir / f'A0_snapshot_{a.cut}.pkl').exists():
        fails.append(f'no search.pkl was written at exactly {a.cut} evaluations (choose a cut at a batch end)')
        a1, r1, a1_s = None, {'lines': [], 'lookups': []}, 0.0
    else:
        t1 = time.time()
        p = subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), 'mock', '--part', 'A1', '--driver', d,
                            '--repeat', str(a.repeat), '--cut', str(a.cut)], env={**os.environ}, cwd=ROOT)
        a1_s = time.time() - t1
        if p.returncode != 0:
            fails.append(f'A1 process exit {p.returncode}')
        a1 = pickle.loads((mdir / 'A1' / 'search.pkl').read_bytes())
        r1 = json.loads((mdir / 'A1_rec.json').read_text())
    a0 = pickle.loads((rdir / 'search.pkl').read_bytes())

    def ev_sig(s):                                       # bit-level: the unrounded proposal p too (one BLAS thread, see the top)
        return [(e['j'], e['key'], e['label_s'], e['batch'], e['restart'], e['source'], e.get('cached_from'),
                 tuple(float(v) for v in e['p'])) for e in s['evals']]

    def b_sig(s):                                        # bit-level: the fitted GP's NLL and hyper-parameters too
        return [(b['batch'], b['kind'], b['restart'], (b.get('gp') or {}).get('n_own'), (b.get('gp') or {}).get('n_source'),
                 b.get('L_after'), repr((b.get('gp') or {}).get('nll')), repr((b.get('gp') or {}).get('lengthscales')),
                 repr((b.get('gp') or {}).get('noise_s2')), repr((b.get('gp') or {}).get('signal_var'))) for b in s['batches']]
    resume_same = a1 is not None and ev_sig(a0) == ev_sig(a1) and b_sig(a0) == b_sig(a1) and a0['restart'] == a1['restart']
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
    if len({e['key'] for e in a0['evals']}) != BUDGET:
        fails.append('a setup was proposed twice')
    if [e['key'] for e in a0['evals'][:N_START]] != list(lab) or [e['label_s'] for e in a0['evals'][:N_START]] != [v[0] for v in lab.values()]:
        fails.append('start batch or its labels differ')
    by_j = {e['j']: e for e in a0['evals']}
    if not rec['gp_inputs']:
        fails.append('no GP fit recorded')
    for g in rec['gp_inputs']:
        bj, restart = g['n_total'], g['restart']
        for j, k, labv, rs in g['own']:
            e = by_j.get(j)
            if e is None or j >= bj or e['key'] != k or e['label_s'] != labv or rs != restart or e['restart'] != restart:
                fails.append(f"isolation: batch {g['batch']} GP got a row (j {j}) that is not this search's earlier evaluation "
                             f"in restart {restart}")
                break
        want = len(src['y']) if restart == 0 else 0
        if g['n_source'] != want or (want and g['source_hash'] != DRIVERS[d]['hash']):
            fails.append(f"isolation: batch {g['batch']} restart {restart} got {g['n_source']} source rows, expected {want}")
    if sorted(map(tuple, rec['lookups'])) != sorted((e['j'], e['key']) for e in a0['evals']):
        fails.append("isolation: labels were looked up for setups that are not this search's proposals (or twice)")
    if a1 is not None and [tuple(x) for x in r1['lookups']] != [(e['j'], e['key']) for e in a0['evals'] if e['j'] >= a.cut]:
        fails.append('resume: A1 looked up other setups than A0 after the cut')
    res = {'driver': d, 'repeat': a.repeat, 'cut': a.cut, 'n_source_rows': len(src['y']), 'source_hash': src['hash'],
           'critic_ppo_hash': DRIVERS[d]['hash'], 'evals': len(a0['evals']), 'batch_sizes': sizes, 'restarts': a0['restart'],
           'restart_at_j': next((e['j'] for e in a0['evals'] if e['restart'] > 0), None),
           'undrivable_counted': sum(e['label_s'] is None for e in a0['evals']),
           'cached_reused': sum(e.get('cached_from') is not None for e in a0['evals']),
           'new_in_source_data': sum(bool(e['source_drivers']) for e in a0['evals'] if e['j'] >= N_START),
           'gp_batches': [{'batch': b['batch'], 'kind': b['kind'], 'restart': b['restart'], 'plan_s': b.get('plan_s'),
                           **{k: (b.get('gp') or {}).get(k) for k in ('gp', 'n_own', 'n_source', 'fit_s', 'noise_s2')}}
                          for b in a0['batches']],
           'resume_identical': resume_same, 'A0_s': round(a0_s, 1), 'A1_s': round(a1_s, 1), 'script_sha256': sha(__file__),
           'blas': BLAS, 'fails': fails, 'verdict': 'PASS' if not fails else 'FAIL', 'A0_log': lines, 'A1_log': r1['lines']}
    (WORK / f'mock_{d}.json').write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k not in ('A0_log', 'A1_log', 'gp_batches')}, indent=1, default=str))
    print('MOCK', res['verdict'], '; '.join(fails))
    return 0 if not fails else 1


def repro_selection(driver):
    """Fixed before any drive (26 Dec): in the 7 Dec Mac critic_ppo_r0 run, class every evaluation by its outcome (drivable, or its
    failure reason with every number replaced by '#', first 70 characters); take the first REPRO_DRIVABLE drivable evaluations
    (lowest j) and the first evaluation (lowest j) of every failure class."""
    rd = ppo_dir(driver, 0)
    pick, seen, n_drv = [], set(), 0
    for e in sorted(ppo_state(driver, 0)['evals'], key=lambda e: e['j']):
        old_dir = sorted((rd / 'jobs').glob(f"j{e['j']:03d}_{e['key']}_s*"))
        if len(old_dir) != 1:
            raise SystemExit(f"{driver} critic_ppo_r0 j {e['j']}: {len(old_dir)} job folders")
        old = json.loads((old_dir[0] / 'result.json').read_text())
        if old['label_s'] != e['label_s'] or machine_of(old) != 'Mac':
            raise SystemExit(f"{driver} critic_ppo_r0 j {e['j']}: result.json differs from state.json or was not driven on the Mac")
        if old['label_s'] is not None:
            if n_drv < REPRO_DRIVABLE:
                n_drv += 1
                pick.append((e, old_dir[0], old, 'drivable'))
            continue
        cls = re.sub(r'[0-9.]+', '#', old['reason'])[:70]
        if cls not in seen:
            seen.add(cls)
            pick.append((e, old_dir[0], old, cls))
    return pick


def cmd_repro(a):
    """DRIVES: the reproduction drive (Ibrahim's plan: 'Mac-driven critic_ppo setups, drivable and undrivable, must give exactly the
    old laps, or stop'). The setups of repro_selection (attacker_v2 10, real_a_v2 7, wide_v2 9), each driven once with today's code,
    the same checkpoint, the same seed and device cpu, into runs/v2_xfer/repro/. PASS only if every field of REPRO_FIELDS is
    identical (bit for bit) for every setup."""
    if not (WORK / 'check.json').exists() or json.loads((WORK / 'check.json').read_text()).get('verdict') != 'PASS':
        raise SystemExit('run `scripts/v2_xfer_turbo.py check` first')
    if not env_ok():
        raise SystemExit(f'environment: {env_info()}')
    rows, fails = [], []
    for d in ([a.driver] if a.driver else ORDER):
        ckpt = DRIVERS[d]['ckpt']
        sel = repro_selection(d)

        def one(item):
            e, od, old, cls = item
            out = WORK / 'repro' / d / od.name
            setup = setup_from_result(old)
            if setup.digest() != e['key']:
                raise SystemExit(f"{d} j {e['j']}: setup digest {setup.digest()} != key {e['key']}")
            new = jobs.run(d, ckpt, setup, old['seed'], out, device='cpu')
            diff = {f: [old.get(f), new.get(f)] for f in REPRO_FIELDS if old.get(f) != new.get(f)}
            return {'driver': d, 'j': e['j'], 'key': e['key'], 'seed': old['seed'], 'class': cls, 'old_label_s': old['label_s'],
                    'new_label_s': new['label_s'], 'identical': not diff, 'diff': diff, 'wall_s': new.get('wall_s')}
        with ThreadPoolExecutor(max(1, a.procs)) as ex:
            got = list(ex.map(one, sel))
        for g in got:
            print(json.dumps(g, default=str), flush=True)
            if not g['identical']:
                fails.append(f"{d} j {g['j']} ({g['class']}): {sorted(g['diff'])}")
        rows += got
    verdict = 'PASS' if not fails and rows and all(r['identical'] for r in rows) else 'FAIL'
    res = {'verdict': verdict, 'n': len(rows), 'identical': sum(r['identical'] for r in rows), 'rows': rows, 'fails': fails,
           'env': env_info(), 'when': time.strftime('%Y-%m-%d %H:%M:%S')}
    (WORK / ('repro.json' if not a.driver else f'repro_{a.driver}.json')).write_text(json.dumps(res, indent=1, default=str))
    print('REPRO', verdict, f"{res['identical']}/{res['n']} identical", '; '.join(fails))
    return 0 if verdict == 'PASS' else 1


def gate_files():
    need = {'check.json': 'check', 'replay.json': 'replay', 'repro.json': 'repro',
            **{f'mock_{d}.json': f'mock --driver {d}' for d in ORDER}}
    for f, cmd in need.items():
        p = WORK / f
        if not p.exists() or json.loads(p.read_text()).get('verdict') != 'PASS':
            raise SystemExit(f'run `scripts/v2_xfer_turbo.py {cmd}` first ({f} missing or not PASS)')


def cmd_run(a):
    gate_files()
    if not env_ok():
        raise SystemExit(f'environment: {env_info()}')
    d = a.driver
    ckpt = DRIVERS[d]['ckpt']
    src = source_rows(d)
    sig, ident, _, _ = sigma_identity(d)
    if jobs.driver_identity(d, ckpt) != ident:
        raise SystemExit('checkpoint identity differs from the saved V2 runs')
    rdir = run_dir(d, a.repeat)
    if (rdir / 'search.pkl').exists():
        st = pickle.loads((rdir / 'search.pkl').read_bytes())
        if st['driver_identity'] != ident or st.get('source', {}).get('hash') != src['hash'] or st['driver'] != d:
            raise SystemExit(f'{rdir} belongs to a different driver, checkpoint or source data')
        print(f"resuming {rdir.name} of {d} at {len(st['evals'])} evaluations", flush=True)
    else:
        st = new_state(d, a.repeat, ident, sig)
        st['source'] = source_info(d, src)
        st['variant'] = VARIANT
        st['env'] = env_info()

    def label_one(props):                    # no label reuse: every setup is driven by this run (a job of this run resumes)
        def one(x):
            return jobs.run(d, ckpt, problem.setup_of(x['p']), x['seed'], S.job_dir(rdir, x['j'], x['p'], x['seed']), device='cpu')
        with ThreadPoolExecutor(max(1, a.procs)) as ex:
            return list(ex.map(one, props))
    rdir.mkdir(parents=True, exist_ok=True)
    search_loop(st, rdir, d, a.repeat, BUDGET, src, label_one, out=lambda m: print(m, flush=True))
    new = [e for e in st['evals'] if e['j'] >= N_START]
    best = min((e for e in st['evals'] if e['label_s'] is not None), key=lambda e: (e['label_s'], e['j']))
    print(f"done: best {best['label_s']:.4f} (j {best['j']}); new drivable {sum(e['label_s'] is not None for e in new)}/{len(new)}; "
          f"restart at j {next((e['j'] for e in st['evals'] if e['restart'] > 0), None)}", flush=True)
    return 0 if len(st['evals']) == BUDGET else 1


def cmd_verify(a):
    """A finished run: files and invariants (no driving). Writes runs/v2_xfer/verify_<driver>_r<K>.json."""
    d, fails = a.driver, []
    rdir = run_dir(d, a.repeat)
    st = pickle.loads((rdir / 'search.pkl').read_bytes())
    sj = json.loads((rdir / 'state.json').read_text())
    ev = st['evals']
    sig, ident, _, _ = sigma_identity(d)
    if [e['j'] for e in ev] != list(range(BUDGET)):
        fails.append('j is not 0..199')
    if len({e['key'] for e in ev}) != len(ev):
        fails.append('a setup was driven twice')
    if [e['key'] for e in ev[:N_START]] != [e['key'] for e in ppo_state(d, 0)['evals'][:N_START]]:
        fails.append('start setups differ')
    if any(e.get('cached_from') is not None for e in ev):
        fails.append('a label was reused')
    if any(e['seed'] != TR.seed_of(a.repeat, e['j']) for e in ev):
        fails.append('job seeds differ from 40000 + 1000 repeat + j')
    if st['driver_identity'] != ident or st['driver'] != d:
        fails.append('identity')
    if (st.get('source') or {}).get('hash') != DRIVERS[d]['hash']:
        fails.append('source hash')
    if (st.get('blas') or {}).get('veclib_threads') != 1:
        fails.append('BLAS pin not recorded')
    if [e['key'] for e in sj['evals']] != [e['key'] for e in ev] or [e['label_s'] for e in sj['evals']] != [e['label_s'] for e in ev]:
        fails.append('state.json differs from search.pkl')
    n_job = 0
    for e in ev:
        jd = S.job_dir(rdir, e['j'], e['p'], e['seed'])
        rp = jd / 'result.json'
        if not rp.exists():
            fails.append(f"j {e['j']}: no result.json")
            continue
        r = json.loads(rp.read_text())
        n_job += 1
        ok = (r['label_s'] == e['label_s'] and r.get('reason') == e['clean'] and r['style_protocol'] == PROTO
              and r['job_identity'] == jobs.job_identity(d, DRIVERS[d]['ckpt'], problem.setup_of(e['p']), e['seed'], device='cpu')
              and machine_of(r) == 'Mac' and not r.get('reused_from'))
        if not ok:
            fails.append(f"j {e['j']}: result.json does not match the evaluation")
    for b in st['batches']:
        g = b.get('gp')
        if g is None:
            continue
        want = DRIVERS[d]['n_gp'] if b['restart'] == 0 else 0
        if (g.get('n_source') or 0) != want:
            fails.append(f"batch {b['batch']} (restart {b['restart']}): {g.get('n_source')} source rows, expected {want}")
    best_at = {}
    for n in REPORT_AT:
        lab = [e['label_s'] for e in ev[:n] if e['label_s'] is not None]
        best_at[n] = min(lab) if lab else None
    res = {'driver': d, 'repeat': a.repeat, 'evals': len(ev), 'jobs_checked': n_job, 'best_at': best_at,
           'drivable_new': sum(e['label_s'] is not None for e in ev[N_START:]), 'restarts': st['restart'],
           'restart_at_j': next((e['j'] for e in ev if e['restart'] > 0), None),
           'new_in_source_data': sum(bool(e['source_drivers']) for e in ev[N_START:]),
           'fails': fails[:20], 'n_fails': len(fails), 'verdict': 'PASS' if not fails else 'FAIL', 'script_sha256': sha(__file__)}
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / f'verify_{d}_r{a.repeat}.json').write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))
    print('VERIFY', res['verdict'])
    return 0 if not fails else 1


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('check')
    c.add_argument('--driver', choices=ORDER)
    r = sub.add_parser('replay')
    r.add_argument('--driver', choices=ORDER)
    q = sub.add_parser('plan2')
    q.add_argument('--driver', choices=ORDER)
    q.add_argument('--repeat', type=int, default=0)
    k = sub.add_parser('mock')
    k.add_argument('--driver', choices=ORDER)
    k.add_argument('--repeat', type=int, default=0)
    k.add_argument('--cut', type=int, default=48)
    k.add_argument('--part', choices=('A0', 'A1'), default='A0')
    x = sub.add_parser('repro')
    x.add_argument('--driver', choices=ORDER)
    x.add_argument('--procs', type=int, default=8)
    u = sub.add_parser('run')
    u.add_argument('--driver', choices=ORDER, required=True)
    u.add_argument('--repeat', type=int, required=True, choices=(0, 1, 2))
    u.add_argument('--procs', type=int, default=8)
    v = sub.add_parser('verify')
    v.add_argument('--driver', choices=ORDER, required=True)
    v.add_argument('--repeat', type=int, required=True, choices=(0, 1, 2))
    a = p.parse_args()
    return {'check': cmd_check, 'replay': cmd_replay, 'plan2': cmd_plan2, 'mock': cmd_mock, 'repro': cmd_repro, 'run': cmd_run,
            'verify': cmd_verify}[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
