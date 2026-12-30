"""Option 1 of the RL question (Ibrahim, 3 Dec): a style-conditioned setup policy fine-tuned with RL on the frozen driver's laps.

The driver stays frozen (dcsrl.jobs, K_STEPS = 1); the setup agent learns. One step = one batch:
  - the anchor = the fastest drivable setup so far (batch 1 = the search's start batch, as every other method);
  - the policy reads the driver's state (the C3 critic's normalised state at Monza with the driver's 12 style numbers,
    style_critic) and gives per knob a Gaussian over click offsets: mean MAX_CLICKS tanh(net(state)), learned log std per knob;
  - a sample is rounded to whole clicks in [-MAX_CLICKS, MAX_CLICKS] and added to the anchor on the AC grid (ACSetup.snap_value,
    so never outside the setup.ini box); infeasible setups (ground-contact gate) get the crash reward without driving;
  - reward = anchor lap - lap [s] (positive = faster), CRASH_REWARD for a crash or an infeasible setup;
  - update = PPO (clipped ratio) over the batch's samples plus the anchor itself (0 clicks, reward 0), ppo_epochs passes;
    advantages normalised over that set (after an all-crash batch the anchor is the best point and pulls the policy back).
Labels are deterministic (same setup = same lap), so a setup is driven once and its label reused; the budget counts driven setups.
With one driver the state is a constant: the policy then learns this driver's best direction. Style conditioning is tested only
once a second driver gives a second state.
"""
from dataclasses import dataclass, asdict
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from torch import nn

MAX_CLICKS = 2


@dataclass(frozen=True)
class PolicyConfig:
    max_clicks: int = MAX_CLICKS
    hidden: int = 32
    init_std: float = 1.0           # clicks
    std_bounds: tuple = (0.25, 2.0)
    lr: float = 0.03
    ppo_epochs: int = 10
    ppo_clip: float = 0.2
    crash_reward: float = -1.0      # s
    adv_scale_min: float = 0.05     # s: advantages = (reward - mean) / max(reward std, this)
    batch: int = 8
    max_draws: int = 400            # samples tried per batch to find `batch` new setups
    reset_on_new_anchor: bool = False   # fix A: mean back to 0 clicks (and a fresh optimiser) when the anchor changes
    mean_penalty: float = 0.            # fix B: loss + mean_penalty * mean(pre-tanh output ** 2), keeps the tanh off saturation


VARIANTS = {                        # Findings 18: policy_r0 = 'base' collapsed into crashes after batch 12 (saturated mean)
    'base': PolicyConfig(),
    'reset': PolicyConfig(reset_on_new_anchor=True),
    'reg': PolicyConfig(mean_penalty=.2, std_bounds=(.25, 1.)),
    'both': PolicyConfig(reset_on_new_anchor=True, mean_penalty=.2, std_bounds=(.25, 1.)),
    # ablation of 'reg' with learning switched off (lr 0): the network keeps its start, mean 0 clicks and spread 1 click, so every
    # batch is random clicks (rounded, within +-2) around the best setup; same code and seeds as 'reg' (Ibrahim, 4 Dec)
    'random': PolicyConfig(lr=0., mean_penalty=.2, std_bounds=(.25, 1.)),
}


class SetupPolicy(nn.Module):
    def __init__(self, n_state, n_knobs, cfg=PolicyConfig()):
        super().__init__()
        self.cfg = cfg
        self.net = nn.Sequential(nn.Linear(n_state, cfg.hidden), nn.Tanh(), nn.Linear(cfg.hidden, n_knobs))
        nn.init.zeros_(self.net[-1].weight)             # start: mean 0 clicks (the anchor itself)
        nn.init.zeros_(self.net[-1].bias)
        self.log_std = nn.Parameter(torch.full((n_knobs,), float(np.log(cfg.init_std))))

    def reset_mean(self):
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def dist(self, state):
        mean = self.cfg.max_clicks * torch.tanh(self.net(state))
        lo, hi = np.log(self.cfg.std_bounds[0]), np.log(self.cfg.std_bounds[1])
        return torch.distributions.Normal(mean, self.log_std.clamp(lo, hi).exp())


def clicks_of(x, max_clicks=MAX_CLICKS):
    return np.clip(np.rint(np.asarray(x, float)), -max_clicks, max_clicks).astype(int)


def apply_clicks(anchor, clicks):
    """ACSetup `anchor` moved by whole clicks per knob, on the AC grid and inside the knob box."""
    from rlsetup.ac.knobs import KNOBS
    return anchor.replace(**{k.field: anchor.snap_value(k, getattr(anchor, k.field) + int(n) * k.step)
                             for k, n in zip(KNOBS, clicks)})


class PolicySearch:
    """The search state: evals, anchor, policy and optimiser. Pickled whole after each batch (resumable).

    Bind (not pickled): drive_fn(list of ACSetup) -> list of label_s or None, feasible_fn(ACSetup) -> bool, state (1, d) tensor."""

    def __init__(self, n_state, n_knobs, seed, cfg=PolicyConfig()):
        torch.manual_seed(int(seed))
        self.cfg, self.seed = cfg, int(seed)
        self.policy = SetupPolicy(n_state, n_knobs, cfg)
        self.opt = torch.optim.Adam(self.policy.parameters(), lr=cfg.lr)
        self.rng = np.random.default_rng(int(seed))
        self.labels = {}                 # setup digest -> label_s or None
        self.setups = {}                 # setup digest -> setup dict
        self.evals = []                  # driven setups in order: {'j', 'batch', 'key', 'label_s', 'source', 'anchor_key', 'clicks'}
        self.log = []
        self._rt = None

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if not k.startswith('_')}

    def __setstate__(self, d):
        self.__dict__.update(d)
        self._rt = None

    def bind(self, drive_fn, feasible_fn, state):
        self._rt = (drive_fn, feasible_fn, torch.as_tensor(state, dtype=torch.float32).reshape(1, -1))
        return self

    # --- bookkeeping -------------------------------------------------------------------------------------------
    @property
    def n_driven(self):
        return len(self.evals)

    def best(self):
        rel = [e for e in self.evals if e['label_s'] is not None]
        return min(rel, key=lambda e: e['label_s']) if rel else None

    def _drive(self, items, batch):
        """items [{'setup', 'source', ...}] with new setups -> appended to evals with their labels."""
        drive_fn = self._rt[0]
        labs = drive_fn([x['setup'] for x in items])
        for x, lab in zip(items, labs):
            k = x['setup'].digest()
            self.labels[k], self.setups[k] = lab, x['setup'].to_dict()
            self.evals.append({'j': self.n_driven, 'batch': batch, 'key': k, 'label_s': lab, 'source': x['source'],
                               'anchor_key': x.get('anchor_key'), 'clicks': x.get('clicks')})
        return labs

    # --- batches -----------------------------------------------------------------------------------------------
    def start(self, setups):
        """Batch 1: the given setups (the search's start batch)."""
        items = [{'setup': s, 'source': src} for s, src in setups if s.digest() not in self.labels]
        self._drive(items, 1)
        self.log.append({'batch': 1, 'n_new': len(items), 'best_s': self.best() and self.best()['label_s']})

    def step(self, batch):
        """One policy batch: sample until cfg.batch new setups (or max_draws), drive them, PPO update on every sample."""
        from rlsetup.ac.knobs import ACSetup
        _, feasible_fn, state = self._rt
        cfg = self.cfg
        a = self.best()
        if a is None:
            raise RuntimeError('no drivable setup to anchor on')
        anchor, anchor_lap = ACSetup.from_dict(self.setups[a['key']]), a['label_s']
        last = getattr(self, 'last_anchor', None)
        reset = bool(cfg.reset_on_new_anchor and last is not None and a['key'] != last)
        if reset:
            self.policy.reset_mean()
            self.opt = torch.optim.Adam(self.policy.parameters(), lr=cfg.lr)
        self.last_anchor = a['key']
        with torch.no_grad():
            d = self.policy.dist(state)
            mean, std = d.mean[0].numpy().copy(), d.stddev[0].numpy().copy()
        samples, new, new_keys, n_infeasible = [], [], set(), 0
        for _ in range(cfg.max_draws):
            if len(new) == cfg.batch:
                break
            x = self.rng.normal(mean, std)
            c = clicks_of(x, cfg.max_clicks)
            s = apply_clicks(anchor, c)
            k = s.digest()
            samples.append({'x': x, 'key': k, 'setup': s, 'clicks': c})
            if k in self.labels or k in new_keys:
                continue
            if not feasible_fn(s):
                self.labels[k] = None                     # never driven: the gate already fails
                self.setups[k] = s.to_dict()
                n_infeasible += 1
                continue
            new_keys.add(k)
            new.append({'setup': s, 'source': 'policy', 'anchor_key': a['key'], 'clicks': c.tolist()})
        self._drive(new, batch)
        rewards = np.array([cfg.crash_reward if self.labels[s['key']] is None else anchor_lap - self.labels[s['key']]
                            for s in samples])
        info = self._update(state, samples, rewards, mean, std)
        b = self.best()
        self.log.append({'batch': batch, 'anchor_key': a['key'], 'anchor_s': anchor_lap, 'reset': reset, 'n_samples': len(samples),
                         'n_new': len(new), 'n_infeasible': n_infeasible,
                         'new_labels': [self.labels[x['setup'].digest()] for x in new],
                         'mean_clicks': mean.tolist(), 'std_clicks': std.tolist(), 'best_s': b and b['label_s'], **info})
        return self.log[-1]

    def _update(self, state, samples, rewards, mean, std):
        if not len(samples):
            return {'updated': False}
        # the anchor itself (0 clicks, reward 0) joins the batch: after an all-crash batch it is the best point and pulls the policy back
        rewards = np.append(rewards, 0.)
        adv = torch.as_tensor((rewards - rewards.mean()) / max(float(rewards.std()), self.cfg.adv_scale_min), dtype=torch.float32)
        X = torch.as_tensor(np.array([s['x'] for s in samples] + [np.zeros_like(mean)]), dtype=torch.float32)
        old = torch.distributions.Normal(torch.as_tensor(mean, dtype=torch.float32), torch.as_tensor(std, dtype=torch.float32))
        old_lp = old.log_prob(X).sum(-1)
        for _ in range(self.cfg.ppo_epochs):
            lp = self.policy.dist(state).log_prob(X).sum(-1)
            ratio = (lp - old_lp).clamp(max=80.).exp()          # exp(>88.7) overflows float32 -> inf -> NaN weights (PC, 14 Dec); identical below
            loss = -torch.min(ratio * adv, ratio.clamp(1 - self.cfg.ppo_clip, 1 + self.cfg.ppo_clip) * adv).mean()
            if self.cfg.mean_penalty:
                loss = loss + self.cfg.mean_penalty * (self.policy.net(state) ** 2).mean()
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
        return {'updated': True, 'loss': float(loss.detach()), 'reward_mean': float(rewards.mean()), 'reward_max': float(rewards.max())}

    # --- persistence -------------------------------------------------------------------------------------------
    def save(self, rdir):
        rdir = Path(rdir)
        rdir.mkdir(parents=True, exist_ok=True)
        b = self.best()
        summary = {'config': asdict(self.cfg), 'seed': self.seed, 'n_driven': self.n_driven, 'evals': self.evals, 'log': self.log,
                   'best': b and {**b, 'setup': self.setups[b['key']]}}
        tmp = rdir / 'state.json.tmp'
        tmp.write_text(json.dumps(summary, indent=1, default=float))
        tmp.replace(rdir / 'state.json')
        (rdir / 'search.pkl').write_bytes(pickle.dumps(self))

    @staticmethod
    def load(rdir):
        return pickle.loads((Path(rdir) / 'search.pkl').read_bytes())


__all__ = ['VARIANTS', 'PolicyConfig', 'SetupPolicy', 'PolicySearch', 'apply_clicks', 'clicks_of', 'MAX_CLICKS']
