"""Corrected RL WITHOUT transferred knowledge, for R6b (Ibrahim, 24 Dec 2026: "Investigate an RL variant without transferred knowledge,
using only the same eight starting setups and subsequent R6b evaluations"). EXPLORATORY. Isolated: this untracked file only;
scripts/r6b_rl.py (the running campaign's code) is imported, never changed; own variant ID, run folders
runs/search/r6b_v3/ac_sf70h_v3/r6b-clean/r6b_notransfer_rl_r<K>/ and work folder runs/r6b_rl_nt/.

Variant r6b_notransfer_rl = the corrected RL (scripts/r6b_rl.py: V4 = critic_ppo_history_obj_rank with history=False) with every
input that comes from the source drivers removed:
  1. critic: the same 5-member ensemble (dcsrl.ocd_critic.Critic, 64 hidden), untrained (ocd_critic.fit with 0 steps); the transfer
     critic's 1,500 steps on the 5,136 source rows have no counterpart (no source rows). From the start batch on it gets
     CriticSearch's fine-tune after every batch (300 AdamW steps, lr 3e-3, same losses) on R6b's own rows only;
  2. own rows weight 1: CriticSearch weights them n_others / n_own (balance against the source rows), which is 0 with no source rows;
  3. unchanged: start batch (8 shared setups, labels from the cache), seeds (seed_of(K, 0) and job seeds), budget 48, the
     feasibility gate, rank update, fixed one-click spread, KL <= 0.5, 256 candidates, label reuse, mechanical verification.
Design knowledge is not removed (as for TuRBO / CMA-ES, whose settings come from the literature): the network sizes, learning
rates, KL cap, spread and objective were chosen on Jad's drivers' data before stage 2. Disclosed, not equalised.

AMENDMENT 24 Dec 2026 ~02:45 EET (before any run of this variant; no R6b outcome of this variant exists). The version before this
amendment is kept as runs/r6b_rl_nt/r6b_rl_nt_PRE_AMENDMENT_24DEC.py (sha256 d3740819...). Diagnostic: runs/r6b_rl_nt/verify_fixes.py
(outcome-free: start-batch labels only, picks never driven), log verify_fixes.log:
  FIX 1, critic initial weights per repeat. Before: member seeds 0-4 in EVERY repeat, so the untrained critic was the same network
     in all ten repeats; the actor's first move pointed the same way in every repeat (direction cosine between repeats +0.99, range
     +0.98 to +1.00), which would understate the between-repeat SD. Now: member seeds 5K..5K+4 for repeat K (r0 = seeds 0-4, as
     before); cosine +0.11 (-0.75 to +0.93). (The transfer RL's critic is trained once on the source rows and shared by its ten
     repeats; that is the running campaign, unchanged.)
  FIX 2, no actor pre-training. Before: 400 pre-training steps against a critic fine-tuned on 8 rows (1 drivable), with the AC
     default as the only anchor. With per-repeat seeds the pre-trained actor's mean sits 3.3 clicks from the default in a direction
     that differs between repeats (above), i.e. set by the random critic weights, not by the data; its first 8 picks share a common
     shift of 4.5 clicks (mean distance from the default 5.2). Without pre-training: actor mean = the default, common shift 2.4,
     distance 3.9; CMA-ES's first 8 new setups (saved runs, setups only): 1.5 and 3.7. Pre-training is how the transfer RL moves the
     source critic's knowledge into the actor; with no source data it only adds a random start offset. Now: pretrain=False, the
     ONLY config field that differs from the corrected RL (checked); the pre-training log holds a skip marker.

    python scripts/r6b_rl_nt.py check                     isolation, no-source, config, identity, init-seed checks (no driving)
    python scripts/r6b_rl_nt.py selftest [--scenario S]   synthetic pipeline (mock driver), scenarios of scripts/r6b_rl.py
    python scripts/r6b_rl_nt.py selftest --summary
    python scripts/r6b_rl_nt.py run --repeat K            one search
    python scripts/r6b_rl_nt.py verify --repeat K
"""
import argparse
import dataclasses
import hashlib
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('r6b_rl_campaign', ROOT / 'scripts' / 'r6b_rl.py')
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)                      # the corrected RL, unchanged (sets DCSRL_LABEL_RULE=clean7, configures paths)

import numpy as np                               # noqa: E402
from dcsrl import jobs, problem                  # noqa: E402
from dcsrl import ocd_critic as oc               # noqa: E402
from dcsrl.critic_search import CriticSearch     # noqa: E402
from dcsrl.paths import RUNS                     # noqa: E402
from policy_search import feasible, seed_of      # noqa: E402

VARIANT = 'r6b_notransfer_rl'
WORK = RUNS / 'r6b_rl_nt'
QUEUE_NAME = 'r6b_v3_rlnt_r{}'
CFG = dataclasses.replace(R.CFG, pretrain=False)  # FIX 2: the only field that differs from the corrected RL (checked)
CFG_DIFF = {'pretrain': (True, False)}
NO_SOURCE = (np.empty((0, 15)), np.empty(0, bool), np.empty(0))
SKIP_MARK = {'skipped': True, 'why': 'no actor pre-training in the no-transfer arm (amendment 24 Dec 2026)'}


def config_diff(a, b):
    da, db = dataclasses.asdict(a), dataclasses.asdict(b)
    return {k: (da[k], db[k]) for k in da if da[k] != db.get(k)}


def init_seeds(repeat):
    """FIX 1: critic member seeds 5K..5K+4 for repeat K (r0 = 0-4, the transfer critic's member seeds)."""
    return list(range(5 * int(repeat), 5 * int(repeat) + 5))


def repeat_of_seed(seed):
    k = (int(seed) - seed_of(0, 0)) // (seed_of(1, 0) - seed_of(0, 0))
    if seed_of(k, 0) != int(seed):
        raise ValueError(f'seed {seed} is not seed_of(K, 0) for any repeat K')
    return k


def params_sha(members):
    h = hashlib.sha256()
    for m in members:
        for p in m.parameters():
            h.update(np.ascontiguousarray(p.detach().cpu().numpy(), dtype=np.float32).tobytes())
    return h.hexdigest()


class CriticSearchNT(CriticSearch):
    """CriticSearch with no source rows: own rows weight 1 (item 2) and no actor pre-training (FIX 2). Everything else inherited."""

    def _finetune(self, Xn, dn, gn, batch):
        from dcsrl.td3_search import finetune
        Xo = self.others[0]
        if len(Xo):
            raise RuntimeError('no-transfer variant got source rows')
        if self.history is not None:
            raise RuntimeError('no-transfer variant got a history')
        finetune(self.critic.members, np.asarray(Xn, float), np.asarray(dn, bool), np.asarray(gn, float), np.ones(len(Xn)),
                 self.cfg, 1000 * batch + self.seed)

    def do_pretrain(self, anchor_setups):
        if self.cfg.pretrain:
            raise RuntimeError('no-transfer variant: actor pre-training is off (amendment 24 Dec 2026)')
        self.pretrain_log = [dict(SKIP_MARK)]
        self._keep_start_actor()                 # as CriticSearch.do_pretrain does after (here: without) pre-training


def untrained_ensemble(repeat):
    """Untrained members (ocd_critic.fit with steps=0: same architecture and eval mode as the transfer critic's members before
    training), member seeds init_seeds(repeat)."""
    z = np.zeros((1, 15))
    return oc.Ensemble([oc.fit(z, np.array([True]), np.zeros(1), seed=s, steps=0) for s in init_seeds(repeat)], False)


def critic_info(repeat=None):
    info = {'trained_on': [], 'data_hash': None, 'n_setups': {}, 'n_drivable': {}, 'inputs': 'knobs only', 'transfer': 'none',
            'init': 'ocd_critic.fit with 0 steps, member seeds 5K..5K+4 for repeat K (r0 = 0-4 = the transfer critic members '
                    'before training)',
            'fine_tune': "CriticSearch fine-tune after every batch on R6b's own rows only, weight 1", 'history': None,
            'label_rule_source_drivers': None, 'variant_of': 'r6b_critic_ppo_obj_rank (scripts/r6b_rl.py)',
            'pretrain': 'none (amendment 24 Dec 2026)'}
    if repeat is not None:
        info.update(repeat=int(repeat), init_seeds=init_seeds(repeat), init_sha=params_sha(untrained_ensemble(repeat).members))
    return info


def make_search_nt(seed, ens=None, info=None, others=None):
    k = repeat_of_seed(seed)
    s = CriticSearchNT(seed, CFG, untrained_ensemble(k), critic_info(k), NO_SOURCE, R.DEFAULT_LABEL, None)
    s.r6b_cache_hits = {}
    return s


def run_dir(repeat):
    return R.OUT_DIR / f'{VARIANT}_r{int(repeat)}'


def label_cache(exclude=None):
    """{key: (label, run)} of every saved R6b search (baselines, corrected RL, TuRBO-T, this variant); raises on two labels."""
    cache = {}
    dirs = [d for d in sorted(R.BASE_DIR.glob('*_r*')) + sorted(R.OUT_DIR.glob('*_r*')) if (d / 'state.json').exists()]
    for d in dirs:
        if exclude is not None and d.resolve() == Path(exclude).resolve():
            continue
        for e in json.loads((d / 'state.json').read_text())['evals']:
            k, lab = e['key'], e['label_s']
            if k in cache and cache[k][0] != lab:
                raise RuntimeError(f'R6b evaluator not deterministic? {k}: {cache[k][0]} vs {lab} ({d.name})')
            cache.setdefault(k, (lab, f'{d.parent.name}/{d.name}'))
    return cache


def _forbid_sources():
    """Any use of the source drivers' data in this process raises (the no-transfer guarantee, enforced at run time)."""
    def boom(*a, **k):
        raise RuntimeError('no-transfer variant: source-driver data requested')
    for mod, name in ((oc, 'dataset'), (oc, 'driver_rows'), (R, 'train_critic'), (R, 'critic_and_data')):
        setattr(mod, name, boom)


SOURCE_CODE = 'critic source data are not the three source drivers under clean7'
V4_CFG_CODE = 'config differs from the variant'
V4_PRE_CODE = 'actor not pre-trained'
_VERIFY_V4 = R.verify_state                   # the campaign's check, kept before cmd_selftest swaps in verify_state_nt


def verify_state_nt(state, meta, expect_hash=None, budget=R.BUDGET, search=None):
    codes = [c for c in _VERIFY_V4(state, meta, None, budget=budget, search=search) if c not in (SOURCE_CODE, V4_CFG_CODE, V4_PRE_CODE)]
    if state.get('config') != json.loads(json.dumps(dataclasses.asdict(CFG), default=float)):
        codes.append('config differs from the no-transfer variant (the corrected RL with pretrain=False)')
    if state.get('pretrain_log') != [SKIP_MARK]:
        codes.append('pre-training log is not the skip marker')
    crit = state.get('critic') or {}
    if crit.get('trained_on') != [] or crit.get('transfer') != 'none' or crit.get('data_hash') is not None:
        codes.append('critic info is not the no-transfer critic')
    k = repeat_of_seed(search.seed) if search is not None else (meta or {}).get('repeat')
    if k is None or crit.get('repeat') != k or crit.get('init_seeds') != init_seeds(k) or \
            crit.get('init_sha') != params_sha(untrained_ensemble(k).members):
        codes.append('critic initial weights are not member seeds 5K..5K+4 of this repeat')
    if search is not None:
        if len(search.others[0]) or len(search.others[1]) or len(search.others[2]):
            codes.append('the search holds source rows')
        if type(search).__name__ != 'CriticSearchNT':
            codes.append(f'search class {type(search).__name__}')
    if meta is not None and (meta.get('pretrain') is not False or meta.get('repeat') != k):
        codes.append('meta: pre-training not off or repeat mismatch')
    return codes


# ------------------------------------------------------------------------------------------------------------------------------ check
def cmd_check(a):
    import subprocess
    import torch
    res, fails = {}, []

    def need(ok, what):
        res[what] = bool(ok)
        if not ok:
            fails.append(what)
    need(config_diff(R.CFG, CFG) == CFG_DIFF, 'config = the corrected RL (V4 with history=False) except pretrain=False')
    if getattr(a, 'public', False):          # --public: fresh clone of the public release (no bf1486c7 history)
        res['public_release'] = 'original-checkout guards skipped (git history, file times): a fresh clone of the public release has neither'
    else:
        g = subprocess.run(['git', '--no-optional-locks', 'diff', '--quiet', 'bf1486c7', '--', 'scripts', 'dcsrl'], cwd=ROOT)
        need(g.returncode == 0, 'isolation: tracked scripts/ and dcsrl/ files equal bf1486c7')
    ident = jobs.driver_identity(R.DRIVER, R.CKPT)
    ids = R._baseline_identities()
    need(len(ids) == 20 and all(x == ident for x in ids), 'driver identity = all 20 baselines')
    need([s.digest() for s, _ in R.start_setups()] == R.START_KEYS, "start batch = the baselines' 8 setups, same order")
    cache = label_cache()
    need(cache[R.START_KEYS[0]][0] == R.DEFAULT_LABEL and all(cache[k][0] is None for k in R.START_KEYS[1:]),
         'start labels: default 86.2792 s valid, the 7 others undrivable')
    _forbid_sources()
    s0 = make_search_nt(seed_of(0, 0))
    need(len(s0.others[0]) == 0 and s0.history is None, 'no source rows and no history in the search')
    ref = oc.fit(np.zeros((1, 15)), np.array([True]), np.zeros(1), seed=3, steps=0)
    need(all(np.array_equal(p.detach().numpy(), q.detach().numpy()) for p, q in zip(ref.parameters(), s0.critic.members[3].parameters())),
         'r0 critic member 3 = ocd_critic.fit seed 3 before training (the transfer critic initialisation)')
    s3 = make_search_nt(seed_of(3, 0))
    ref = oc.fit(np.zeros((1, 15)), np.array([True]), np.zeros(1), seed=18, steps=0)
    need(all(np.array_equal(p.detach().numpy(), q.detach().numpy()) for p, q in zip(ref.parameters(), s3.critic.members[3].parameters())),
         'r3 critic member 3 = ocd_critic.fit seed 18 (FIX 1: seeds 5K..5K+4)')
    shas = [critic_info(k)['init_sha'] for k in range(10)]
    res['init_sha_r0_r9'] = shas
    need(len(set(shas)) == 10, 'critic initial weights differ between all ten repeats')
    before = [p.detach().clone() for p in s0.policy.parameters()]
    s0.do_pretrain([])
    need(s0.pretrain_log == [SKIP_MARK] and all(torch.equal(p, q) for p, q in zip(before, s0.policy.parameters())),
         'no actor pre-training (FIX 2): actor unchanged, skip marker logged')
    try:
        R.critic_and_data()
        need(False, 'source data blocked at run time')
    except RuntimeError:
        need(True, 'source data blocked at run time')
    res['fails'] = fails
    res['verdict'] = 'PASS' if not fails else 'FAIL'
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / 'check.json').write_text(json.dumps(res, indent=1, default=str))
    for k, v in res.items():
        if isinstance(v, bool):
            print(('PASS ' if v else 'FAIL ') + k)
    print('CHECK', res['verdict'])
    return 0 if not fails else 1


# ------------------------------------------------------------------------------------------------------------------------------ self-test
def cmd_selftest(a):
    """scripts/r6b_rl.py's scenarios (mock driver: A0 mixed, A1 = A0 cut at 24 and resumed, B all-crash batches 2-3, D budget 44) with
    the no-transfer search and its verification, into runs/r6b_rl_nt/selftest/."""
    import torch
    torch.set_num_threads(int(os.environ.get('R6B_THREADS', '2')))
    _forbid_sources()
    R.WORK, R.make_search, R.verify_state, R.pretrain_anchors = WORK, make_search_nt, verify_state_nt, lambda data: []
    if a.summary:
        return R.cmd_selftest(a)
    codes = []
    for name in ([a.scenario] if a.scenario else list(R.SCENARIOS)):
        codes += R._selftest_one(name, None, None, critic_info(), NO_SOURCE)
    return 0 if not codes else 1


# ------------------------------------------------------------------------------------------------------------------------------ run
def cmd_run(a):
    _forbid_sources()
    for f, what in ((WORK / 'check.json', 'check'), (WORK / 'selftest.json', 'selftest --summary')):
        if not f.exists() or json.loads(f.read_text()).get('verdict') != 'PASS':
            raise SystemExit(f'run `scripts/r6b_rl_nt.py {what}` first (it must pass)')
    rdir = run_dir(a.repeat)
    identity = jobs.driver_identity(R.DRIVER, R.CKPT)
    meta_path = rdir / 'meta.json'
    if (rdir / 'search.pkl').exists():
        search = CriticSearch.load(rdir)
        if type(search).__name__ != 'CriticSearchNT' or repeat_of_seed(search.seed) != a.repeat:
            raise SystemExit(f'{rdir} is not a no-transfer search of repeat {a.repeat}')
        print(f'resuming {rdir.name} at {search.n_driven} evaluations', flush=True)
    else:
        search = make_search_nt(seed_of(a.repeat, 0))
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
            return i, jobs.run(R.DRIVER, R.CKPT, s, seed_of(a.repeat, j), out)['label_s']
        with ThreadPoolExecutor(max(1, a.procs)) as ex:
            for i, lab in ex.map(one, todo):
                labels[i] = lab
        search.r6b_drive_s = getattr(search, 'r6b_drive_s', 0.) + time.time() - t0
        return labels

    search.bind(drive, feasible, [0.])
    rdir.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps({'variant': VARIANT, 'repeat': int(a.repeat), 'driver': R.DRIVER, 'base': str(R.CKPT),
                                     'driver_identity': identity, 'device': 'cpu', 'budget': R.BUDGET, 'procs': a.procs,
                                     'critic': critic_info(a.repeat), 'pretrain': False, 'config': dataclasses.asdict(CFG),
                                     'script': 'scripts/r6b_rl_nt.py'}, indent=1, default=str))
    R.run_search(search, rdir, [], log=lambda m: print(m, flush=True))
    b = search.best()
    new = [e for e in search.evals if e['j'] >= R.N_START]
    print(f"done: best {b['label_s']:.4f} ({b['source']}, j {b['j']}); new drivable {sum(e['label_s'] is not None for e in new)}/{len(new)}; "
          f"labels reused {len(search.r6b_cache_hits)}", flush=True)
    return 0 if search.n_driven == R.BUDGET else 1


def cmd_verify(a):
    rdir = run_dir(a.repeat)
    state = json.loads((rdir / 'state.json').read_text())
    meta = json.loads((rdir / 'meta.json').read_text())
    codes = verify_state_nt(state, meta, search=CriticSearch.load(rdir))
    print('VERIFY', rdir.name, 'PASS' if not codes else 'FAIL: ' + '; '.join(codes))
    return 0 if not codes else 1


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    sub.add_parser('check').add_argument('--public', action='store_true', help='fresh clone of the public release: skip the '
                                         'original-checkout guard (git history); every other check runs')
    t = sub.add_parser('selftest')
    t.add_argument('--scenario', choices=list(R.SCENARIOS))
    t.add_argument('--summary', action='store_true')
    u = sub.add_parser('run')
    u.add_argument('--repeat', type=int, required=True)
    u.add_argument('--procs', type=int, default=8)
    v = sub.add_parser('verify')
    v.add_argument('--repeat', type=int, required=True)
    a = p.parse_args()
    return {'check': cmd_check, 'selftest': cmd_selftest, 'run': cmd_run, 'verify': cmd_verify}[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
