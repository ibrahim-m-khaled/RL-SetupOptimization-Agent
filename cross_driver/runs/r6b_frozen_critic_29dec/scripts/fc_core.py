"""Shared pieces of the frozen-critic ablation on Driver D: environment, saved originals, label reuse, planning, replay, start."""
import json
import os
import pickle
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]                            # cross_driver/ (public release; originally the v3-search checkout)
REAL_HOME = ROOT / 'runs' / 'r6b_frozen_critic_29dec'
HOME = Path(os.environ.get('FC_HOME', REAL_HOME))                      # FC_HOME: sandbox of the rehearsal only
SCRIPTS = Path(__file__).resolve().parent
# OCD_FIRST_LAP_DIR: the native OCD build (public release: set by scripts/env.sh; originally fixed to the Mac's build)
os.environ['DCSRL_CAR'] = 'configs/car_v3.json'
os.environ.pop('DCSRL_LABEL_RULE', None)
os.chdir(ROOT)
for p in (str(ROOT / 'scripts'), str(ROOT), str(SCRIPTS)):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)
import numpy as np                                                    # noqa: E402
import r6b_rl as R                                                    # noqa: E402  the original runner, imported unchanged
from dcsrl import jobs                                                # noqa: E402
from dcsrl.critic_search import CriticSearch                          # noqa: E402
from fc_search import VARIANT, FrozenCriticSearch, critic_sha, shas   # noqa: E402

R.WORK = HOME / 'verify' / 'r6b_rl_work'                              # anything the original module writes goes here, never to runs/r6b_rl
DATA_HASH = '7cfcafc08ad8a2f6'                                        # the source data of the original ten searches (runs/r6b_rl/check.json)
REPEATS = [int(x) for x in os.environ['FC_REPEATS'].split()] if 'FC_REPEATS' in os.environ else list(range(10))
if HOME == REAL_HOME and ('FC_MOCK' in os.environ or 'FC_REPEATS' in os.environ):
    raise SystemExit('mock runs and partial runs are for the sandbox only')
SEARCH = HOME / 'search'
REPLAY = HOME / 'replay'


def rdir_of(r):
    return SEARCH / f'{VARIANT}_r{int(r)}'


def context():
    """Source critic, its 5,136 rows and the pre-training anchors, built by the original code and kept (loading takes 40 s)."""
    p = REPLAY / 'context.pkl'
    if not p.exists():
        ens, data, h, info, others = R.critic_and_data()
        if h != DATA_HASH or len(others[0]) != 5136:
            raise RuntimeError(f'source data {h}, {len(others[0])} rows: not the data of the original searches')
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f'.tmp{os.getpid()}')
        tmp.write_bytes(pickle.dumps({'ens': ens, 'hash': h, 'info': info, 'others': others, 'anchors': R.pretrain_anchors(data)}))
        tmp.replace(p)
    c = pickle.loads(p.read_bytes())
    if c['hash'] != DATA_HASH:
        raise RuntimeError('context.pkl holds other source data')
    return c


def orig_state(r):
    return json.loads((R.run_dir(r) / 'state.json').read_text())


def _identity_of(d):
    src = d / 'meta.json' if (d / 'meta.json').exists() else d / 'state.json'
    return json.loads(src.read_text()).get('driver_identity')


def label_cache(own=True, exclude=None):
    """{setup: (label, search)} of every saved Driver D search on this Mac with the same driver, car, simulator and label rule.
    Raises if one setup ever got two labels. A label is used only after a setup has been picked."""
    ident, cache, used, skipped = jobs.driver_identity(R.DRIVER, R.CKPT), {}, [], []
    dirs = R.baseline_dirs() + [d for d in sorted(R.OUT_DIR.glob('*_r*')) if (d / 'state.json').exists()]
    if own:
        dirs += [rdir_of(r) for r in REPEATS if (rdir_of(r) / 'state.json').exists()]
    for d in dirs:
        if exclude is not None and Path(exclude).resolve() == d.resolve():
            continue
        if _identity_of(d) != ident:
            skipped.append(d.name)
            continue
        used.append(d.name)
        for e in json.loads((d / 'state.json').read_text())['evals']:
            k, lab = e['key'], e['label_s']
            if k in cache and cache[k][0] != lab:
                raise RuntimeError(f'one setup, two labels: {k} {cache[k]} against {lab} in {d.name}')
            cache.setdefault(k, (lab, f'{d.parent.name}/{d.name}'))
    label_cache.used, label_cache.skipped = used, skipped
    return cache


def new_search(cls, r, ctx, **more):
    info = {**ctx['info'], **more}
    s = cls(R.seed_of(r, 0), R.CFG, ctx['ens'], info, ctx['others'], R.DEFAULT_LABEL, None)
    s.r6b_cache_hits = {}
    return s


# ---------------------------------------------------------------------------------------------------------------- planning without driving
class _Planned(Exception):
    pass


class _Tap:
    """The critic with a record of the candidate pool it was asked to rank."""
    def __init__(self, ens):
        self.ens, self.pool = ens, []

    def predict(self, X, S):
        self.pool.append(np.array(X, float))
        return self.ens.predict(X, S)

    def predict_members(self, X, S):
        return self.ens.predict_members(X, S)


def plan(search):
    """(setups of the next batch, candidate pool) from a copy of the search, by the original step(); the search itself is untouched."""
    s = pickle.loads(pickle.dumps(search))
    s.critic = _Tap(s.critic)
    got = {}

    def drive(setups):
        got['setups'] = setups
        raise _Planned
    s.bind(drive, R.feasible, [0.])
    try:
        CriticSearch.step(s, len(s.log) + 1)
    except _Planned:
        pass
    return got['setups'], s.critic.pool[0]


# ---------------------------------------------------------------------------------------------------------------- snapshots per batch
class snapshots:
    """Copy search.pkl after every batch (snap/after_bN.pkl), so every pool and critic can be rebuilt later."""
    def __init__(self, sdir):
        self.sdir = Path(sdir)

    def __enter__(self):
        self.sdir.mkdir(parents=True, exist_ok=True)
        self.save0 = R._save

        def save(search, rdir, timing):
            self.save0(search, rdir, timing)
            shutil.copyfile(Path(rdir) / 'search.pkl', self.sdir / f'after_b{len(search.log)}.pkl')
        R._save = save
        return self

    def __exit__(self, *a):
        R._save = self.save0


def snap(where, b):
    return pickle.loads((Path(where) / 'snap' / f'after_b{b}.pkl').read_bytes())


# ---------------------------------------------------------------------------------------------------------------- replay and start
def replay_original(r, ctx):
    """Run the original V4 search again from its own saved labels (no driving) and compare it with the saved search."""
    t0, out = time.time(), REPLAY / f'r{r}'
    if out.exists():
        shutil.rmtree(out)
    orig = orig_state(r)
    lab = {e['key']: e['label_s'] for e in orig['evals']}
    s = new_search(CriticSearch, r, ctx)
    s.bind(lambda setups: [lab[x.digest()] for x in setups], R.feasible, [0.])       # KeyError: a pick the original never drove
    lines = []
    with snapshots(out / 'snap'):
        R.run_search(s, out, ctx['anchors'], budget=48, log=lines.append)
    new, saved = json.loads((out / 'state.json').read_text()), CriticSearch.load(R.run_dir(r))
    strip = lambda ev: [{k: v for k, v in e.items() if k != 'cached_from'} for e in ev]  # noqa: E731
    a, b = shas(s), shas(saved)
    chk = {'evals_equal': strip(new['evals']) == strip(orig['evals']), 'log_equal': new['log'] == orig['log'],
           'pretrain_log_equal': new['pretrain_log'] == orig['pretrain_log'], 'critic_log_equal': new['critic_log'] == orig['critic_log'],
           'config_equal': new['config'] == orig['config'], **{f'final_{k}_equal': a[k] == b[k] for k in a}}
    return {'repeat': r, 'verdict': 'PASS' if all(chk.values()) else 'FAIL', **chk, 'final': a, 'seconds': round(time.time() - t0, 1)}


def start_frozen(r, ctx):
    """The new variant up to evaluation 16: every label is the original search's own; then the comparison with the original."""
    t0, rdir = time.time(), rdir_of(r)
    if (rdir / 'search.pkl').exists():
        raise RuntimeError(f'{rdir.name} exists already')
    orig = orig_state(r)
    lab = {e['key']: e['label_s'] for e in orig['evals'][:16]}
    s = new_search(FrozenCriticSearch, r, ctx, variant=VARIANT, fixed_during_search=True,
                   critic_refits='once, on the start batch, before pre-training and the first pick; none after')

    def drive(setups):
        for x in setups:
            s.r6b_cache_hits[x.digest()] = f'r6b-clean/{R.run_dir(r).name}'
        return [lab[x.digest()] for x in setups]
    s.bind(drive, R.feasible, [0.])
    rdir.mkdir(parents=True)
    (rdir / 'meta.json').write_text(json.dumps({'variant': VARIANT, 'driver': R.DRIVER, 'base': str(R.CKPT),
                                                'driver_identity': jobs.driver_identity(R.DRIVER, R.CKPT), 'device': 'cpu', 'budget': 48,
                                                'critic': s.critic_info, 'config': R.dataclasses.asdict(R.CFG), 'seed': R.seed_of(r, 0),
                                                'script': 'runs/r6b_frozen_critic_29dec/scripts/fc_campaign.py'}, indent=1, default=str))
    with snapshots(rdir / 'snap'):
        R.run_search(s, rdir, ctx['anchors'], budget=16, log=lambda m: None)
    return {'repeat': r, **equivalence(r), 'seconds': round(time.time() - t0, 1)}


def equivalence(r):
    """Request section 2, points 1-7, on the saved snapshots: new variant after 16 evaluations against the original (saved run and replay)."""
    orig, saved = orig_state(r), CriticSearch.load(R.run_dir(r))
    rp, fr = REPLAY / f'r{r}', rdir_of(r)
    new = json.loads(json.dumps(snap(fr, 2).__dict__['evals'], default=float))
    f1, f2, o1, o2 = snap(fr, 1), snap(fr, 2), snap(rp, 1), snap(rp, 2)
    F1, F2, O1, O2 = shas(f1), shas(f2), shas(o1), shas(o2)
    key = lambda ev: [(e['j'], e['batch'], e['key'], e['label_s'], e['clicks'], e['anchor_key']) for e in ev]  # noqa: E731
    lg = lambda s: {k: v for k, v in json.loads(json.dumps(s.log[1], default=float)).items() if not k.startswith('critic_sha256')}  # noqa: E731
    (pf, Xf), (po, Xo) = plan(f2), plan(o2)
    real3 = [e['key'] for e in orig['evals'][16:24]]
    chk = {'1_start_setups': key(new)[:8] == key(orig['evals'])[:8],
           '2_actor_pretraining_equals_saved_run': F2['start_actor'] == shas(saved)['start_actor']
           and json.loads(json.dumps(f2.pretrain_log, default=float)) == orig['pretrain_log'],
           '3_critic_start_equals_replay': F1['critic'] == O1['critic'],
           '3_first_predictions_equal_saved_run': all(lg(f2)[k] == orig['log'][1][k] for k in ('critic_p', 'critic_gain', 'critic_score')),
           '4_first_eight_picks_and_order': key(new)[8:16] == key(orig['evals'])[8:16],
           '5_labels': [e['label_s'] for e in new] == [e['label_s'] for e in orig['evals'][:16]],
           '6_anchor_and_actor_after_16': all(F2[k] == O2[k] for k in ('anchor', 'actor', 'optimiser', 'labels', 'setups', 'n_evals')),
           '6_batch_log_equals_saved_run': lg(f2) == orig['log'][1],
           '7_random_numbers_after_16': F2['numpy_rng'] == O2['numpy_rng'],
           '7_next_pool_identical': Xf.shape == Xo.shape and bool((Xf == Xo).all()),
           'critic_frozen_after_16': F2['critic'] == F1['critic'], 'original_critic_did_change': O2['critic'] != O1['critic'],
           'original_next_picks_reproduced': [x.digest() for x in po] == real3}
    pick = [x.digest() for x in pf]
    return {'verdict': 'PASS' if all(chk.values()) else 'FAIL', **chk, 'pool': int(len(Xf)), 'critic_sha256': F1['critic'],
            'next_picks': pick, 'next_picks_shared_with_original': len(set(pick) & set(real3))}


# ---------------------------------------------------------------------------------------------------------------- checks of a saved search
def n_evals(r):
    p = rdir_of(r) / 'state.json'
    return len(json.loads(p.read_text())['evals']) if p.exists() else 0


def check_search(r, budget):
    """[] if the saved search is sound: the original's mechanical check (its one expected complaint is the missing refit), the same first
    16 evaluations as the original, no setup twice, and one critic from the start fine-tune to the last batch."""
    rdir, orig = rdir_of(r), orig_state(r)
    state, meta, s = json.loads((rdir / 'state.json').read_text()), json.loads((rdir / 'meta.json').read_text()), CriticSearch.load(rdir)
    codes = R.verify_state(state, meta, DATA_HASH, budget=budget, search=s)
    want = 'critic not fine-tuned after every batch'
    out = [c for c in codes if c != want]
    if want not in codes:
        out.append('the critic log shows refits')
    key = lambda ev: [(e['j'], e['key'], e['label_s']) for e in ev[:16]]  # noqa: E731
    if key(state['evals']) != key(orig['evals']):
        out.append('the first 16 evaluations differ from the original')
    if len({e['key'] for e in state['evals']}) != len(state['evals']):
        out.append('a setup was evaluated twice')
    first = json.loads((HOME / 'verify' / f'equiv_r{r}.json').read_text())['critic_sha256']
    seen = {critic_sha(s.critic), s.frozen_sha} | {e['critic_sha256'] for e in s.freeze_log} \
        | {e[k] for e in state['log'][1:] for k in ('critic_sha256_before', 'critic_sha256_after')}
    if seen != {first}:
        out.append(f'the critic changed: {sorted(x[:12] for x in seen)}')
    if [e['refit'] for e in s.freeze_log] != [True] + [False] * (len(state['log']) - 1):
        out.append('the refit record is not one refit followed by none')
    if not all(e.get('updated') or e.get('n_valid') == 0 for e in state['log'][1:]):
        out.append('the actor did not learn in a batch with a valid setup')
    return out
