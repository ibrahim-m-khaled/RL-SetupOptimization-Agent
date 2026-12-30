"""TD3-style setup agent whose critic keeps learning from the new driver's laps (Ibrahim, 7 Dec).

One setup gives one label (no sequence of decisions), so the TD3 update is the one-step (gamma 0) deterministic policy gradient:
  critic   the OCD critic ensemble (dcsrl.ocd_critic, knobs only), first trained on the OTHER drivers' laps (critic_search.train_critic);
           td3_online: after every batch, every member is fine-tuned (warm start) on the other drivers' rows plus all of the new
           driver's driven setups so far (weight own_weight; gain = his default label - lap, crash = not drivable)
           td3_fixed (control): never fine-tuned on the new driver
  Q        TD3's clipped double Q: the minimum over two members of P(drivable) gain + (1 - P)(-1 s)
  actor    a network anchor setup -> step, step = r tanh(net(x)) per knob (normalised units); zero step at the start; trained each batch
           by gradient ascent on Q from the new driver's best drivable setups (actor_anchors of them) and KEPT across batches
  batch    the actor's step from the best setup so far, then the same step plus TD3 exploration noise (sd explore x r per knob) until
           `batch` new feasible setups (snapped to the AC grid, inside setup.ini)
  radius   r x grow if the batch beat the best setup so far, else x shrink, inside [r_min, r_max]
The only difference between td3_online and td3_fixed is the critic's learning from the new driver. Settings fixed before any run.
td3_history (22 Dec, small-history test #1): td3_online with the driver's history session: its laps are known labels (never driven
again), they join the own rows of every critic fine-tune (same own_weight) and the actor's anchors are the actor_anchors fastest
drivable setups known (history + own laps); the search starts from the history best (dcsrl.history_start.preload).
"""
import copy
from dataclasses import dataclass, asdict
import json

import numpy as np
import torch
from torch import nn

from . import ocd_critic as oc
from .global_search import snap
from .setup_policy import PolicyConfig, PolicySearch


@dataclass(frozen=True)
class TD3Config:
    batch: int = 8
    max_draws: int = 2000
    r0: float = 0.15
    r_min: float = 0.05
    r_max: float = 0.5
    grow: float = 1.5
    shrink: float = 0.5
    explore: float = 0.3
    actor_steps: int = 200
    actor_lr: float = 1e-3
    actor_anchors: int = 4
    critic_online: bool = True
    critic_steps: int = 300
    critic_lr: float = 3e-3
    own_weight: float = 5.
    gain_scale: float = 0.5


VARIANTS = {'td3_online': TD3Config(), 'td3_fixed': TD3Config(critic_online=False), 'td3_history': TD3Config()}


class StepActor(nn.Module):
    def __init__(self, n=15, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n, hidden), nn.Tanh(), nn.Linear(hidden, n))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, r):
        return r * torch.tanh(self.net(x))


def q_twin(members, x):
    """TD3 clipped double Q on normalised setups x (differentiable)."""
    qs = []
    for m in members[:2]:
        logit, g = m(x)
        p = torch.sigmoid(logit)
        qs.append(p * g + (1 - p) * oc.CRASH_S)
    return torch.minimum(qs[0], qs[1])


def finetune(members, X, d, g, w, cfg, seed):
    torch.manual_seed(seed)
    x = torch.as_tensor(X, dtype=torch.float32)
    y = torch.as_tensor(d, dtype=torch.float32)
    ok = torch.as_tensor(d, dtype=torch.bool)
    gg = torch.as_tensor(np.nan_to_num(g), dtype=torch.float32)
    ww = torch.as_tensor(w, dtype=torch.float32)
    for m in members:
        m.train()
        opt = torch.optim.AdamW(m.parameters(), lr=cfg.critic_lr, weight_decay=1e-3)
        for _ in range(cfg.critic_steps):
            logit, gp = m(x)
            loss = (nn.functional.binary_cross_entropy_with_logits(logit, y, reduction='none') * ww).sum() / ww.sum()
            if ok.any():
                loss = loss + ((((gp - gg) / cfg.gain_scale) ** 2) * ww)[ok].sum() / ww[ok].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        m.eval()


class TD3Search(PolicySearch):
    history = None                              # (X, drivable, gain) of the history session (td3_history); older pickles: None

    def __init__(self, seed, cfg, ens, critic_info, others, default_label, history=None):
        super().__init__(1, 15, seed, PolicyConfig())
        self.cfg = cfg
        torch.manual_seed(int(seed))
        self.members = [copy.deepcopy(m) for m in ens.members]
        self.others = others                    # (X, drivable, gain) of the other drivers, for the online critic
        self.critic_info, self.default_label = critic_info, float(default_label)
        self.actor = StepActor()
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.r = cfg.r0
        self.pretrain_log = []
        self.history = history

    def _own_rows(self):
        from rlsetup.ac.knobs import ACSetup
        rows = [(np.asarray(ACSetup.from_dict(self.setups[e['key']]).to_normalized(), float), e['label_s']) for e in self.evals]
        X = np.array([x for x, _ in rows])
        lab = np.array([np.nan if l is None else l for _, l in rows])
        if self.history is not None:
            Xh, dh, gh = self.history
            return np.vstack([Xh, X]), np.r_[dh, ~np.isnan(lab)], np.r_[gh, self.default_label - lab]
        return X, ~np.isnan(lab), self.default_label - lab

    def _update_critic(self, batch):
        Xo, do, go = self.others
        Xn, dn, gn = self._own_rows()
        X = np.vstack([Xo, Xn])
        w = np.r_[np.ones(len(Xo)), np.full(len(Xn), self.cfg.own_weight)]
        finetune(self.members, X, np.r_[do, dn], np.r_[go, gn], w, self.cfg, 1000 * batch + self.seed)

    def _train_actor(self, anchors_x):
        xa = torch.as_tensor(anchors_x, dtype=torch.float32)
        for _ in range(self.cfg.actor_steps):
            x = torch.clamp(xa + self.actor(xa, self.r), -1., 1.)
            loss = -q_twin(self.members, x).mean()
            self.actor_opt.zero_grad()
            loss.backward()
            self.actor_opt.step()
        with torch.no_grad():
            return float(q_twin(self.members, torch.clamp(xa + self.actor(xa, self.r), -1., 1.)).mean())

    def step(self, batch):
        from rlsetup.ac.knobs import ACSetup
        _, feasible_fn, _ = self._rt
        cfg = self.cfg
        a = self.best()
        if a is None:
            raise RuntimeError('no drivable setup to anchor on')
        if cfg.critic_online:
            self._update_critic(batch)
        if self.history is not None:            # td3_history: the fastest drivable setups known (history + own laps)
            keys = [k for _, k in sorted((l, k) for k, l in self.labels.items() if l is not None)[:cfg.actor_anchors]]
        else:
            keys = [e['key'] for e in sorted((e for e in self.evals if e['label_s'] is not None), key=lambda e: e['label_s'])[:cfg.actor_anchors]]
        anchors_x = np.array([ACSetup.from_dict(self.setups[k]).to_normalized() for k in keys])
        q_after = self._train_actor(anchors_x)
        xa = np.asarray(ACSetup.from_dict(self.setups[a['key']]).to_normalized(), float)
        with torch.no_grad():
            step = self.actor(torch.as_tensor(xa[None], dtype=torch.float32), self.r)[0].numpy()
        target = np.clip(xa + step, -1., 1.)
        new, keys, n_infeasible, n_draws = [], set(), 0, 0
        while len(new) < cfg.batch and n_draws < cfg.max_draws:
            x = target if n_draws == 0 else np.clip(target + self.rng.normal(0., cfg.explore * self.r, 15), -1., 1.)
            n_draws += 1
            s, _ = snap(x)
            k = s.digest()
            if k in self.labels or k in keys:
                continue
            if not feasible_fn(s):
                self.labels[k], self.setups[k] = None, s.to_dict()
                n_infeasible += 1
                continue
            keys.add(k)
            new.append({'setup': s, 'source': 'policy', 'anchor_key': a['key'], 'clicks': None})
        labs = self._drive(new, batch)
        improved = any(l is not None and l < a['label_s'] for l in labs)
        r_used = self.r
        self.r = min(self.r * cfg.grow, cfg.r_max) if improved else max(self.r * cfg.shrink, cfg.r_min)
        b = self.best()
        self.log.append({'batch': batch, 'anchor_key': a['key'], 'anchor_s': a['label_s'], 'n_new': len(new), 'n_draws': n_draws,
                         'n_infeasible': n_infeasible, 'new_labels': list(labs), 'radius': r_used, 'improved': improved,
                         'step_abs_mean': float(np.abs(step).mean()), 'q_actor': q_after, 'best_s': b and b['label_s']})
        return self.log[-1]

    def save(self, rdir):
        super().save(rdir)
        st = json.loads((rdir / 'state.json').read_text())
        st['config'] = asdict(self.cfg)
        st['critic'] = self.critic_info
        (rdir / 'state.json').write_text(json.dumps(st, indent=1, default=float))


__all__ = ['VARIANTS', 'TD3Config', 'TD3Search', 'StepActor', 'q_twin']
