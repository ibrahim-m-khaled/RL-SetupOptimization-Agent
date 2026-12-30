"""The next batch of one arm of the Real-A AC head-to-head (PLAN_28dec.md). No driving.   propose.py R | propose.py B   [--home DIR for tests]
  R  our RL agent, V4 = dcsrl.critic_search variant critic_ppo_history_obj_rank, code unchanged. Before the search: critic trained on Attacker and Wide, then
     V4's fine-tune with Real-A's own simulator rows (they count as much as the other two together); policy pre-trained on that critic.
     After each AC batch: rank-weighted, step-bounded policy update on the driven picks, then critic refit on all 5,136 simulator rows (weight 1) plus this
     arm's AC laps (default and picks so far), weighted so that together they count as much as all simulator rows (V4's rule, as on R6b).
  B  TuRBO-T = dcsrl.turbo_transfer.TuRBO1T, code unchanged. GP on this arm's AC laps plus the drivable simulator rows of the three drivers (3,979), each as gain
     over its own driver's default, one learned noise variance; centre and success threshold = this arm's best measured AC lap.
Both: start = the AC default alone (gain 0), picks in simulator knob values, AC setup = frozen mapping v1. A pick whose AC setup is the default or one this arm
already has is replaced, never driven or counted. No earlier AC drive of any setup is read; an arm never sees the other arm's file.
Labels: <home>/labels/<arm>.json {AC digest: gain over the AC default [s], or null = the driver could not drive it}. The search is re-run from the start; every
earlier batch must come out as saved in <home>/picks, else it stops."""
if __package__:
    from .env import ROOT
else:
    from env import ROOT
import argparse, copy, hashlib, json, time
from datetime import datetime
from pathlib import Path
import numpy as np
from dcsrl import jobs, ocd_critic as oc, problem, turbo_transfer as tt
from dcsrl.critic_search import VARIANTS, CriticSearch, expected_reward, train_critic
from policy_search import feasible, seed_of
from rlsetup.a3 import search as a3s
from rlsetup.ac.knobs import ACSetup
import importlib.util
import knob_map as km

DRV, REPEAT, N, BATCHES, HASH3 = 'real_a_v3', 13, 8, 2, '7cfcafc08ad8a2f6'
MAPF = ROOT / 'runs/ac/knob_map/mapping_v1_frozen.json'
FIT = json.load(open(MAPF)); assert hashlib.sha256(MAPF.read_bytes()).hexdigest().startswith('27dcdcb8') and jobs.LABEL_RULE == 'clean7'
to_ac = lambda s: km.mapped(s.to_dict(), FIT)                                       # noqa: E731


class Pending(Exception):
    pass


class Book:
    def __init__(self, arm, home):
        self.arm, self.home, self.b, self.t0, self.t1 = arm, home, 0, time.time(), time.time()
        f = home / f'labels/{arm}.json'; self.labels = json.load(open(f)) if f.exists() else {}
        self.default = ACSetup.from_dict(problem.default_setup().to_dict()); self.seen = {to_ac(self.default).digest()}; self.replaced = 0

    def fresh(self, q):
        d = to_ac(q).digest()
        if d in self.seen: self.replaced += 1; return False
        self.seen.add(d); return True

    def batch(self, setups, extra, pred):
        """Save or check batch b; return its labels, or stop when one is missing."""
        self.b += 1; f = self.home / f'picks/{self.arm}{self.b}.json'
        rows = [dict(name=f'{self.arm}{(self.b - 1) * N + i + 1}', own_digest=q.digest(), own_setup=q.to_dict(), digest=to_ac(q).digest(), setup=to_ac(q).to_dict(), **{k: float(v[i]) for k, v in pred.items()})
                for i, q in enumerate(setups)]
        assert len(rows) == N and len({r['digest'] for r in rows}) == N
        if f.exists():
            old = json.load(open(f)); assert [r['digest'] for r in old['picks']] == [r['digest'] for r in rows], f'{self.arm}: batch {self.b} is not the saved one'
        else:
            f.write_text(json.dumps(dict(arm=self.arm, batch=self.b, made=datetime.now().isoformat(timespec='seconds'), planning_s=round(time.time() - self.t1, 1), since_start_s=round(time.time() - self.t0, 1), labels_used=len(self.labels),
                                         replaced_same_ac_setup=self.replaced, picks=rows, extra=extra), indent=1, default=float))
        miss = [r['name'] for r in rows if r['digest'] not in self.labels]
        if miss: raise Pending(f'{self.arm} batch {self.b}: picks saved, laps missing for {len(miss)} of {N}')
        self.t1 = time.time(); return [self.labels[r['digest']] for r in rows]


def sd_hash(ms): return hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for m in ms for p in m.parameters())).hexdigest()[:16]


def agent(book):
    data3 = oc.dataset(['attacker_v3', DRV, 'wide_v3']); assert tt.data_hash(data3) == HASH3; own = data3[DRV]
    stack = lambda ds: tuple(np.vstack([d['X'] for d in ds]) if k == 'X' else np.concatenate([d[k] for d in ds]) for k in ('X', 'drivable', 'gain'))   # noqa: E731
    ens, data, h = train_critic(DRV); assert sorted(data) == ['attacker_v3', 'wide_v3']
    cfg = VARIANTS['critic_ppo_history_obj_rank']
    s = CriticSearch(seed_of(REPEAT, 0), cfg, ens, {'data_hash': h, 'trained_on': sorted(data)}, stack([data[d] for d in sorted(data)]), 0., (own['X'], own['drivable'], own['gain']))
    s.others, s.history = stack([data3[d] for d in sorted(data3)]), None                 # from now on: all simulator rows against this arm's AC laps
    hs, d0, log = [sd_hash(s.critic.members)], [True], []

    def drive(ss):                                                                       # labels = minus the gain over the AC default
        if d0[0]: d0[0] = False; return [0.]
        a = s.best(); X = np.array([q.to_normalized() for q in ss]); p, g = s.critic.predict(X, None); xa = ACSetup.from_dict(s.setups[a['key']])
        import torch
        with torch.no_grad(): mu = s.policy.dist(torch.as_tensor(xa.to_normalized(), dtype=torch.float32)[None]).mean[0].numpy().tolist()
        ex = dict(anchor=dict(own_setup=xa.to_dict(), digest=to_ac(xa).digest(), measured_gain=-a['label_s'], is_default=a['source'] == 'start'), policy_mean_clicks=mu, critic_hash=sd_hash(s.critic.members),
                  critic_log=s.critic_log, updates=log, simulator_rows=len(s.others[0]), ac_rows=len(s.evals), weight_per_ac_row=len(s.others[0]) / len(s.evals), seed=s.seed, data_hash=HASH3)
        lab = book.batch(ss, ex, dict(pred_gain=g, pred_valid=p, score=expected_reward(s.critic, X, -a['label_s'], cfg.crash_reward))); return [None if x is None else -x for x in lab]
    s.bind(drive, lambda q: feasible(q) and book.fresh(q), [0.])
    s.start([(book.default, 'start')])
    s.do_pretrain([problem.default_setup().to_dict()] + [x for d in (*(data[k] for k in sorted(data)), own) for x, ok in zip(d['setups'], d['drivable']) if ok])
    while s.n_driven < 1 + BATCHES * N:
        lg = s.step(len(s.log) + 1); hs.append(sd_hash(s.critic.members))
        log.append({k: lg.get(k) for k in ('batch', 'n_new', 'n_infeasible', 'n_valid', 'n_improving', 'updated', 'kl', 'epochs', 'backtrack', 'dmu_norm', 'weights')} | {'critic_hash_before_after': hs[-2:], 'critic_rows': s.critic_log[-1]})
        print('R update', json.dumps(log[-1], default=float), flush=True)
    return -s.best()['label_s']


def turbo(book):
    sp = importlib.util.spec_from_file_location('tr', ROOT / 'scripts/turbo_restart.py'); TR = importlib.util.module_from_spec(sp); sp.loader.exec_module(TR)
    data3 = oc.dataset(['attacker_v3', DRV, 'wide_v3']); assert tt.data_hash(data3) == HASH3; D = float(oc.default_label(DRV)); src = tt.source_data(DRV); ok = np.asarray(data3[DRV]['drivable'], bool)
    src = {**src, 'X': np.vstack([src['X'], np.asarray(data3[DRV]['X'], float)[ok]]), 'y': np.r_[src['y'], D - np.asarray(data3[DRV]['gain'], float)[ok]]}; assert len(src['y']) == 3979
    p0 = [float(v) for v in problem.p_of(book.default)]
    ev = [dict(j=0, batch=1, p=p0, physical=p0, clean=True, key=problem.key_of(p0), label_s=D, source='start', restart=0, repaired=False)]
    ag, log = tt.TuRBO1T(a3s.optimiser_seed(REPEAT), 0.), []
    for b in range(2, 2 + BATCHES):
        h = a3s.hand_over(ev, None); ag.begin_batch(b, ev, h['p'], source=src); c = min((e for e in ev if e['label_s'] is not None), key=lambda e: (e['label_s'], e['j']))

        def propose(n):                                                                  # TuRBO's own proposals, minus those whose AC setup this arm already has
            out = []
            for q in ag.propose(n):
                r, _ = a3s.repair(q[1], h['p'], problem.feasible)
                if to_ac(problem.setup_of(r)).digest() in book.seen: book.replaced += 1; continue
                out.append(q)
            return out
        acc = []
        while len(acc) < N:                                                              # two proposals of one batch can fall on one AC setup: the later one is replaced
            got, ex = TR.assemble(propose, ev + [dict(p=x['p'], key=x['key']) for x in acc], h['p'], n=N - len(acc)); assert got, 'the trust region holds no new setup'
            acc += [x for x in got if book.fresh(problem.setup_of(x['p']))]
        g = ag.log[-1]; assert np.allclose(ag.centre, c['p']) and g['centre_rule'] == 'best measured own lap'
        mu, var = ag.gp.predict(np.array([x['p'] for x in acc])); m0 = float(ag.gp.predict(np.array([p0]))[0][0]); w = problem.setup_of(c['p'])
        ex = dict(anchor=dict(own_setup=w.to_dict(), digest=to_ac(w).digest(), measured_gain=D - c['label_s'], is_default=c['source'] == 'start'), gp={k: g.get(k) for k in ('gp', 'n_own', 'n_source', 'noise_s2', 'y_sd_s', 'L', 'lengthscales', 'signal_var', 'lb', 'ub', 'centre_rule', 'centre_post_mu_s', 'fit_s')},
                  gp_gain_at_default=D - m0, updates=copy.deepcopy(log), simulator_rows=len(src['y']), ac_rows=sum(e['label_s'] is not None for e in ev), seed=a3s.optimiser_seed(REPEAT), data_hash=HASH3)
        lab = book.batch([problem.setup_of(x['p']) for x in acc], ex, dict(pred_gain=D - mu, pred_sd=np.sqrt(var)))
        for x, y in zip(acc, lab): ev.append(dict(j=len(ev), batch=b, p=x['p'], physical=x['p'], clean=y is not None, key=x['key'], label_s=None if y is None else D - y, source='turbo', restart=0, repaired=x['repaired']))
        ag.observe(b, acc, [e['label_s'] for e in ev[-N:]]); t = ag.log[-1]; assert not t['restart_needed']
        log.append(dict(batch=b, L_before=t['L_before'], L_after=t['L_after'], centre_was_default=c['source'] == 'start')); print('B update', json.dumps(log[-1], default=float), flush=True)
    return D - min(e['label_s'] for e in ev if e['label_s'] is not None)


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('arm', choices='RB'); a.add_argument('--home', default=str(ROOT / 'runs/ac_h2h_28dec')); a = a.parse_args(); t = time.time()
    try: print(a.arm, 'SEARCH COMPLETE, best measured gain', round({'R': agent, 'B': turbo}[a.arm](Book(a.arm, Path(a.home))), 3), 's')
    except Pending as e: print('PENDING', e)
    print(a.arm, round(time.time() - t, 1), 's')
