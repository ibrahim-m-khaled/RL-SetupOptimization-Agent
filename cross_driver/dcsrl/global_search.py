"""Option B (Ibrahim, 7 Dec): a setup policy that proposes WHOLE setups, never anchored to the best setup so far.

Why: every other arm (policy_*, critic_*) proposes small click steps (+-2) around the best setup so far; if that region is poor, they stay
in it. Here the policy is a Gaussian over the whole normalised knob box (ACSetup.to_normalized, [-1, 1]^15), snapped to the AC grid
(ACSetup.from_normalized, never outside setup.ini). The best setup so far is only reported, never used.

Arms (same code, seeds, start batch, budget, label rule as the other searches):
  global_ppo     pre-trained against the critic (other drivers' laps only, dcsrl.critic_search.train_critic), then PPO on the
                 driver's real laps
  global_frozen  the control: the same pre-trained distribution, never updated (lr 0): what the real-lap learning adds

Settings of global_ppo / global_frozen, fixed before any run (7 Dec, not tuned on results):
  start          mean = the AC default setup, spread 0.25 per knob (normalised units; the box is 2 wide), spread bounds [0.03, 0.5]
  pre-training   300 steps x 256 samples, Adam lr 0.02, PPO clip 0.2, 5 epochs; reward = the critic's expected reward
                 P gain + (1 - P)(-1 s) minus 1.0 x the ensemble's spread of the predicted gain (pessimism off the critic's data)
  search         batch 8 new feasible setups; reward = driver's default label - lap [s], crash or infeasible -1 s; every draw of the
                 batch counts (known setups with their label, infeasible ones as crashes); PPO clip 0.2, 10 epochs, Adam lr 0.01;
                 advantages (r - mean) / max(sd, 0.05)
Result (Wide, r0, stopped after 104 setups): the critic's region was 0 % drivable for Wide (off at the first chicane, ~1,000 m), every
reward was -1, so PPO had no signal and never moved. Hence option A (Ibrahim, 7 Dec), settings fixed before its runs:
  global_default_ppo     no pre-training: mean = the AC default, spread 0.25; crash reward shaped by progress:
                         -1 + 0.5 x min(distance driven on the standard lap / (2 x lap length), 1), from the lap trace (train/laps)
  global_default_frozen  the control: the same distribution, never updated (a global random search around the default)
  everything else as above
"""
from dataclasses import dataclass, asdict
import json

import numpy as np
import torch
from torch import nn

from . import ocd_critic as oc
from .setup_policy import PolicyConfig, PolicySearch


@dataclass(frozen=True)
class GlobalConfig:
    init_std: float = 0.25
    std_bounds: tuple = (0.03, 0.5)
    pretrain_steps: int = 300
    pretrain_samples: int = 256
    pretrain_lr: float = 0.02
    pessimism: float = 1.0
    lr: float = 0.01
    ppo_epochs: int = 10
    pretrain_epochs: int = 5
    ppo_clip: float = 0.2
    crash_reward: float = -1.0
    adv_scale_min: float = 0.05
    batch: int = 8
    max_draws: int = 2000
    pretrain: bool = True
    progress_weight: float = 0.


VARIANTS = {'global_ppo': GlobalConfig(), 'global_frozen': GlobalConfig(lr=0.),
            'global_default_ppo': GlobalConfig(pretrain=False, progress_weight=0.5),
            'global_default_frozen': GlobalConfig(pretrain=False, progress_weight=0.5, lr=0.)}
LAP_M = 5753.                            # Monza standard-lap station range (max station_m of the eval traces)


def lap_progress(job_dir):
    """Share of the two standard laps driven before the lap ended (1.0 if both laps were completed), from train*/laps/*.npz."""
    from pathlib import Path
    files = sorted(Path(job_dir).glob('train*/laps/*.npz'))
    if not files:
        return 0.
    s = np.load(files[-1])['station_m']
    if len(s) < 2:
        return 0.
    ds = np.diff(s)
    ds[ds < -LAP_M / 2] += LAP_M
    return float(min(max(ds.sum(), 0.) / (2 * LAP_M), 1.))


class GlobalPolicy(nn.Module):
    def __init__(self, x0, cfg):
        super().__init__()
        self.cfg = cfg
        self.mu = nn.Parameter(torch.as_tensor(np.asarray(x0, float), dtype=torch.float32).clone())
        self.log_std = nn.Parameter(torch.full((len(x0),), float(np.log(cfg.init_std))))

    def dist(self):
        lo, hi = np.log(self.cfg.std_bounds[0]), np.log(self.cfg.std_bounds[1])
        return torch.distributions.Normal(self.mu, self.log_std.clamp(lo, hi).exp())


def snap(x):
    """normalised point -> (ACSetup on the grid inside the box, its normalised value)."""
    from rlsetup.ac.knobs import ACSetup
    s = ACSetup.from_normalized(np.clip(np.asarray(x, float), -1., 1.))
    return s, np.asarray(s.to_normalized(), float)


@torch.no_grad()
def critic_reward(ens, X, pessimism):
    """Expected reward under the critic minus pessimism x the ensemble's spread of the predicted gain."""
    z = torch.as_tensor(oc.inputs(np.asarray(X, float), None, ens.use_style), dtype=torch.float32)
    outs = [m(z) for m in ens.members]
    p = torch.stack([torch.sigmoid(o[0]) for o in outs]).mean(0).numpy()
    g = torch.stack([o[1] for o in outs])
    return p * g.mean(0).numpy() + (1 - p) * oc.CRASH_S - pessimism * g.std(0).numpy()


def _ppo(policy, opt, X, rewards, old_mean, old_std, epochs, clip, adv_min):
    adv = torch.as_tensor((rewards - rewards.mean()) / max(float(rewards.std()), adv_min), dtype=torch.float32)
    X = torch.as_tensor(np.asarray(X), dtype=torch.float32)
    old_lp = torch.distributions.Normal(torch.as_tensor(old_mean), torch.as_tensor(old_std)).log_prob(X).sum(-1)
    for _ in range(epochs):
        lp = policy.dist().log_prob(X).sum(-1)
        ratio = (lp - old_lp).clamp(max=80.).exp()          # exp(>88.7) overflows float32 -> inf -> NaN weights (PC, 14 Dec); identical below
        loss = -torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return float(loss.detach())


def pretrain(policy, ens, cfg, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.pretrain_lr)
    log = []
    for step in range(cfg.pretrain_steps):
        with torch.no_grad():
            d = policy.dist()
            mean, std = d.mean.numpy().copy(), d.stddev.numpy().copy()
        raw = rng.normal(mean, std, size=(cfg.pretrain_samples, len(mean)))
        xs = np.array([snap(r)[1] for r in raw])
        r = critic_reward(ens, xs, cfg.pessimism)
        _ppo(policy, opt, raw, r, mean, std, cfg.pretrain_epochs, cfg.ppo_clip, cfg.adv_scale_min)
        if step % 50 == 0 or step == cfg.pretrain_steps - 1:
            log.append({'step': step, 'critic_reward_mean': float(r.mean()), 'critic_reward_best': float(r.max()),
                        'mean_shift_from_start': float(np.abs(mean - policy_start(policy)).mean()), 'spread_mean': float(std.mean())})
    return log


def policy_start(policy):
    return policy._start


class GlobalSearch(PolicySearch):
    """PolicySearch bookkeeping (start batch, labels, evals, save / load); proposals from the whole-setup policy."""

    def __init__(self, seed, cfg, ens, critic_info, x0, default_label):
        super().__init__(1, 15, seed, PolicyConfig())
        self.cfg = cfg
        torch.manual_seed(int(seed))
        self.policy = GlobalPolicy(x0, cfg)
        self.policy._start = np.asarray(x0, float)
        self.opt = None
        self.critic, self.critic_info, self.default_label, self.pretrain_log = ens, critic_info, float(default_label), []
        self.progress = {}                      # setup key -> lap progress (filled by the drive function; used if progress_weight)

    def do_pretrain(self):
        if self.cfg.pretrain:
            self.pretrain_log = pretrain(self.policy, self.critic, self.cfg, self.seed)
        self.opt = torch.optim.Adam(self.policy.parameters(), lr=self.cfg.lr) if self.cfg.lr > 0 else None

    def step(self, batch):
        _, feasible_fn, _ = self._rt
        cfg = self.cfg
        with torch.no_grad():
            d = self.policy.dist()
            mean, std = d.mean.numpy().copy(), d.stddev.numpy().copy()
        samples, new, keys, n_infeasible = [], [], set(), 0
        for _ in range(cfg.max_draws):
            if len(new) == cfg.batch:
                break
            raw = self.rng.normal(mean, std)
            s, _ = snap(raw)
            k = s.digest()
            samples.append({'x': raw, 'key': k})
            if k in self.labels or k in keys:
                continue
            if not feasible_fn(s):
                self.labels[k], self.setups[k] = None, s.to_dict()
                n_infeasible += 1
                continue
            keys.add(k)
            new.append({'setup': s, 'source': 'policy', 'anchor_key': None, 'clicks': None})
        self._drive(new, batch)
        rewards = np.array([self.default_label - self.labels[x['key']] if self.labels[x['key']] is not None
                            else cfg.crash_reward + cfg.progress_weight * self.progress.get(x['key'], 0.) for x in samples])
        info = {'updated': False}
        if self.opt is not None and len(samples) > 1:
            info = {'updated': True, 'loss': _ppo(self.policy, self.opt, [x['x'] for x in samples], rewards, mean, std,
                                                   cfg.ppo_epochs, cfg.ppo_clip, cfg.adv_scale_min)}
        b = self.best()
        self.log.append({'batch': batch, 'n_samples': len(samples), 'n_new': len(new), 'n_infeasible': n_infeasible,
                         'new_labels': [self.labels[x['setup'].digest()] for x in new], 'mean': mean.tolist(), 'std': std.tolist(),
                         'mean_shift_from_default': float(np.abs(mean - self.policy._start).mean()), 'best_s': b and b['label_s'], **info})
        return self.log[-1]

    def save(self, rdir):
        super().save(rdir)
        st = json.loads((rdir / 'state.json').read_text())
        st['config'] = asdict(self.cfg)
        st['critic'], st['pretrain_log'] = self.critic_info, self.pretrain_log
        (rdir / 'state.json').write_text(json.dumps(st, indent=1, default=float))


__all__ = ['lap_progress', 'VARIANTS', 'GlobalConfig', 'GlobalPolicy', 'GlobalSearch', 'pretrain', 'critic_reward', 'snap']
