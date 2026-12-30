"""Option C (Ibrahim, 7 Dec): the setup agent with a critic trained on OTHER drivers' OCD laps, and its control.

Two arms, same code, seeds, start batch, anchor rule (fastest drivable setup so far), click proposals (whole clicks, +-2, AC grid)
and budget as scripts/policy_search.py; the only differences are named here:
  critic_ppo     the actor reads the anchor setup (15 normalised knobs) and gives a Gaussian over click offsets; it is pre-trained
                 against the critic (no driving) and then keeps learning from the driver's laps with PPO, as policy_reg does
  critic_random  the control: the same critic filter, but the actor is never pre-trained and never learns (mean 0, spread 1 click):
                 random clicks around the anchor. critic_ppo vs critic_random = what the actor's learning adds beyond the critic
  critic_ppo_online  (Ibrahim, 14 Dec, after critic_ppo r0 on car v3: the other drivers' critic ranked the held-out driver's setups
                 at or below chance, AUC(P) 0.33-0.58) critic_ppo, but after every batch the critic is fine-tuned (warm start, as
                 td3_online: td3_search.finetune) on the other drivers' rows plus all of this driver's laps so far, the driver's own
                 rows weighted so that they count as much as the other drivers' rows together (weight n_others / n_own). Only laps
                 of its own budget; the driver's earlier searches are never used. Choice of the weighting: offline replay of
                 policy_random_r0's laps on car v3 (balanced vs td3's weight 5), the only thing tried before this variant ran.
  critic_ppo_history_rot  (21 Dec, after small-history test #1: in every session where critic_ppo_history never beat the start,
                 all 48 setups were drawn around that one start, the anchor never moved) critic_ppo_history with anchor rotation: after a
                 batch that does not beat the best so far, the next anchor is the next of the K = 4 fastest drivable setups known (history
                 + own laps), 2nd, 3rd, 4th, then the best again; any new best resets to the best. K fixed before any run, never tuned.
  critic_ppo_history_kl  (22 Dec, root cause of critic_ppo_history fading in test #1: its per-batch PPO update had no working
                 step-size control, median KL(old || new) 66 nats per update (mean moved ~25 clicks, 2.5x past the batch's best sample,
                 direction right: cos +0.31), and proposals got worse after the first update while TD3's improved) critic_ppo_history
                 with a trust region: KL(old || new) <= max_kl = 0.5 nats per batch (= moving the mean by one sampling std along one
                 direction), enforced by back-tracking the step that crosses it. critic_ppo_history_frozen: the same with no update
                 (lr 0; pre-trained actor + online critic), the causal check.
  critic_ppo_history  (Ibrahim, 14 Dec) the "driver with history" scenario, NOT comparable to the arms above at equal budget:
                 critic_ppo_online whose critic is first fine-tuned (same rule, same balanced weight) on this driver's own earlier
                 learning-off searches (policy_random_r*: up to 600 laps, ~584 distinct setups) before the search starts; those rows then
                 stay in the own rows of every per-batch fine-tune. The search itself still has the same 200-setup budget; the history
                 laps are extra and must be reported as such.
Every batch: draw candidates from the actor around the anchor until N_CAND new setups, rank them by the critic's expected reward
P(drivable) gain + (1 - P) crash, and drive the first `batch` feasible ones (infeasible: ground-contact gate, never driven).

The critic (dcsrl.ocd_critic.Ensemble, knobs only: the style input made it worse, critic test 7 Dec) is trained on the other drivers'
search laps only (policy_* and turbo_* runs; critic_* runs are excluded) and stays FIXED during the search (adapting it on the first
16-48 laps did not help, critic_adapt.py). The driver under test is never in the critic's or the pre-training's data.
"""
import copy
from dataclasses import dataclass, asdict
import hashlib
import json
import pickle

import numpy as np
import torch
from torch import nn

from . import ocd_critic as oc
from .paths import RUNS
from .setup_policy import MAX_CLICKS, PolicyConfig, PolicySearch, apply_clicks, clicks_of

N_CAND = 256


@dataclass(frozen=True)
class CriticConfig(PolicyConfig):
    pretrain: bool = True
    pretrain_steps: int = 400
    pretrain_anchors: int = 32
    pretrain_samples: int = 8
    pretrain_lr: float = 3e-3
    n_cand: int = N_CAND
    max_draws: int = 4000
    critic_online: bool = False
    history: bool = False
    critic_steps: int = 300
    critic_lr: float = 3e-3
    gain_scale: float = 0.5
    rotate_k: int = 0                    # 0: anchor = fastest so far. K > 0: see critic_ppo_history_rot
    max_kl: float = 0.                   # > 0: trust region on the per-batch actor update, KL(old || new) <= max_kl (see _update_anchor)
    objective: str = 'default'           # 'default': rank by P g + (1 - P) crash, g = gain over the DEFAULT setup (as before 23 Dec).
                                         # 'anchor': rank and pre-train by the actor's own expected reward (see expected_reward)
    actor_update: str = 'selected'       # 'selected': PPO on the batch's critic-selected driven setups + a 0-click pseudo-sample (as
                                         # before 23 Dec). 'onpolicy': PPO on the first n_update raw draws of the batch (i.i.d. from the
                                         # actor), real reward where the outcome is known, the critic's expected reward elsewhere
    n_update: int = 256
    # 23 Dec: 'rank' = the actor learns only from the batch's REAL driven picks, with non-negative rank weights (CMA-ES default
    # recombination weights over the better half of the valid picks; invalid picks weight 0; no pseudo-sample), inside the same
    # PPO clipped-ratio surrogate, epochs, lr and mean penalty (see _update_rank and rank_weights). NOT AWR: AWR is a weighted
    # log-likelihood regression with exp(advantage / beta) weights; this is a clipped likelihood-ratio objective with rank weights,
    # which matches a weighted-likelihood step only in its first gradient (exact statement and what it does not inherit:
    # _update_rank docstring; 2nd review, 23 Dec, point 3).
    std_param: str = 'clamp'             # 'clamp': spread = exp(clamp(log_std)) (as before 23 Dec): once log_std leaves the bounds its
                                         # gradient is 0 for good (test #1 logs: 80 % of knobs stuck at the cap, 16 % at the floor).
                                         # 'project': same forward, but log_std is projected back into the bounds after every optimiser
                                         # step (projected gradient descent), so it never leaves them and its gradient never dies.
                                         # 'fixed': spread = init_std on every knob, not learned (what the Mac's torch 2.14 effectively
                                         # did with 'clamp'), identical on every machine. With 'project' the mean-reward pre-training
                                         # shrinks the spread from 1.0 to 0.29 clicks (Wide smoke test, 23 Dec): the objective's risk
                                         # aversion removes the exploration a best-of search needs, so the corrected arm uses 'fixed'.


VARIANTS = {
    'critic_ppo': CriticConfig(mean_penalty=.2, std_bounds=(.25, 1.)),
    'critic_random': CriticConfig(lr=0., mean_penalty=.2, std_bounds=(.25, 1.), pretrain=False),
    'critic_ppo_online': CriticConfig(mean_penalty=.2, std_bounds=(.25, 1.), critic_online=True),
    'critic_ppo_history': CriticConfig(mean_penalty=.2, std_bounds=(.25, 1.), critic_online=True, history=True),
    'critic_ppo_history_rot': CriticConfig(mean_penalty=.2, std_bounds=(.25, 1.), critic_online=True, history=True, rotate_k=4),
    'critic_ppo_history_frozen': CriticConfig(lr=0., mean_penalty=.2, std_bounds=(.25, 1.), critic_online=True, history=True),
    'critic_ppo_history_kl': CriticConfig(mean_penalty=.2, std_bounds=(.25, 1.), critic_online=True, history=True, max_kl=.5),
    # 22 Dec (Ibrahim OK, R6b searches without history): critic_ppo with the same KL trust region; the only change is max_kl
    'critic_ppo_kl': CriticConfig(mean_penalty=.2, std_bounds=(.25, 1.), max_kl=.5),
    # 23 Dec (Ibrahim OK, review point 3a): the critic ranked candidates by expected gain over the DEFAULT setup while the actor is
    # rewarded against the ANCHOR; one objective for ranking, pre-training and the update. The only change vs critic_ppo_history /
    # critic_ppo_history_frozen is objective='anchor'.
    'critic_ppo_history_obj': CriticConfig(mean_penalty=.2, std_bounds=(.25, 1.), critic_online=True, history=True, objective='anchor'),
    'critic_ppo_history_obj_frozen': CriticConfig(lr=0., mean_penalty=.2, std_bounds=(.25, 1.), critic_online=True, history=True,
                                                  objective='anchor'),
    # 23 Dec (review point 3b, CANDIDATE, not yet validated): the PPO update learned from the 8 critic-SELECTED setups (atypical tail
    # draws of the actor: bottom 5 % of typicality in 33-70 % of dev batches) as if they were draws from the actor, plus a 0-click
    # sample that was never drawn (the top-reward sample in 73 of 90 dev batches). Here the update uses the batch's first n_update raw
    # draws, which are i.i.d. from the actor whatever the candidate loop does later; objective as critic_ppo_history_obj.
    'critic_ppo_history_obj_onpolicy': CriticConfig(mean_penalty=.2, std_bounds=(.25, 1.), critic_online=True, history=True,
                                                    objective='anchor', actor_update='onpolicy'),
    # 23 Dec (instruction points 3 and 5, CORRECTED RL CANDIDATE, not yet validated on real drives). Three changes vs
    # critic_ppo_history_obj, each from a diagnosed defect: (1) the actor learns from the real picks with non-negative rank weights
    # inside the PPO clipped-ratio objective (an experimental rank-weighted, KL-constrained policy update; NOT AWR, and it inherits
    # no improvement guarantee from AWR or PPO: see _update_rank), not signed advantages on critic-selected samples plus a
    # pseudo-sample, which pushed the
    # mean outward (|mean| 0.96 -> 1.3 clicks by batch 4; median KL 66 nats per batch); (2) no 0-click pseudo-sample (never drawn);
    # (3) std_param='fixed' (spread 1 click, not learned, on every machine: with 'clamp' it depended on the torch version, since Mac
    # torch 2.14 gives clamp a 0 gradient AT the bound where the spread starts (100 % of Attacker knob-batches stayed at the cap)
    # while PC torch 2.11 does not (Real A, Wide: 22-24 % at the floor); letting it learn ('project') collapses it to 0.29 clicks
    # under the mean-reward pre-training, see CriticConfig.std_param); (4) the same KL trust region as
    # critic_ppo_history_kl (max_kl 0.5): in a synthetic closed-loop check the rank step without it moved 42 nats per batch (median)
    # and drifted toward the critic's errors (valid 84 % vs 100 % frozen). The matched control is ..._rank_frozen (same
    # pre-training and spread parameterisation, no online actor update).
    'critic_ppo_history_obj_rank': CriticConfig(mean_penalty=.2, std_bounds=(.25, 1.), critic_online=True, history=True,
                                                objective='anchor', actor_update='rank', std_param='fixed', max_kl=.5),
    'critic_ppo_history_obj_rank_frozen': CriticConfig(lr=0., mean_penalty=.2, std_bounds=(.25, 1.), critic_online=True, history=True,
                                                       objective='anchor', actor_update='rank', std_param='fixed', max_kl=.5),
    # 23 Dec (2nd review, point 5): the matched RANDOM-PROPOSAL control. The actor is never pre-trained and never learns: its output
    # layer starts at zero (AnchorActor), so every proposal is anchor + N(0, 1 click) per knob, rounded to clicks. Everything else is
    # ..._rank_frozen's: the same online critic (transfer + the same history fine-tune + per-batch updates), the same objective,
    # anchor rule, 256 candidates, top-8 selection and budget; the ONLY difference is pretrain=False. ..._rank_frozen vs this =
    # what the RL pre-training of the proposal actor adds beyond critic selection (V4 vs ..._rank_frozen = the online update).
    'critic_random_history_obj': CriticConfig(lr=0., mean_penalty=.2, std_bounds=(.25, 1.), critic_online=True, history=True,
                                              objective='anchor', actor_update='rank', std_param='fixed', max_kl=.5, pretrain=False),
}
HISTORY_PREFIX = 'policy_random_r'


class AnchorActor(nn.Module):
    """anchor (15 normalised knobs) -> Gaussian over click offsets per knob; starts at mean 0, spread init_std."""
    def __init__(self, n_knobs=15, cfg=PolicyConfig(), hidden=64):
        super().__init__()
        self.cfg = cfg
        self.net = nn.Sequential(nn.Linear(n_knobs, hidden), nn.Tanh(), nn.Linear(hidden, n_knobs))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        fixed = getattr(cfg, 'std_param', 'clamp') == 'fixed'
        self.log_std = nn.Parameter(torch.full((n_knobs,), float(np.log(cfg.init_std))), requires_grad=not fixed)

    def dist(self, x):
        mean = self.cfg.max_clicks * torch.tanh(self.net(x))
        lo, hi = np.log(self.cfg.std_bounds[0]), np.log(self.cfg.std_bounds[1])
        if getattr(self.cfg, 'std_param', 'clamp') in ('project', 'fixed'):
            log_std = self.log_std            # 'project': kept inside [lo, hi] by project_(); 'fixed': the constant init_std, no gradient
        else:
            log_std = self.log_std.clamp(lo, hi)
        return torch.distributions.Normal(mean, log_std.exp().expand_as(mean))

    @torch.no_grad()
    def project_(self):
        """Projected gradient step for std_param='project': put log_std back inside the bounds. dist() then needs no clamp, whose
        gradient is 0 outside the bounds AND, in torch 2.14 (Mac), exactly at them: init_std = 1.0 is the upper bound, so on the Mac
        the spread never learned at all (test #1: 100 % of Attacker knob-batches at the cap), while torch 2.11 (PC) passes the
        gradient at the bound (Real A, Wide: 22-24 % at the floor, 70-73 % at the cap)."""
        lo, hi = np.log(self.cfg.std_bounds[0]), np.log(self.cfg.std_bounds[1])
        self.log_std.clamp_(float(lo), float(hi))


def rank_weights(rewards, valid, k=None):
    """Non-negative recombination weights for the real picks of one batch (the CMA-ES default positive weights,
    ln((lambda + 1) / 2) - ln(rank) for the better half, lambda = 2 m; rank-based fitness shaping as in NES, Wierstra et al. 2014
    sec 3.1): the valid picks are ranked by reward (best first); the best m = min(k // 2, n_valid) get ln(m + 1/2) - ln(rank),
    normalised to sum 1; every other pick, and every invalid one, gets 0. A monotone transform of the rewards (e.g. the crash
    value) changes nothing. Returns None when no pick is valid (nothing to move toward)."""
    rewards, valid = np.asarray(rewards, float), np.asarray(valid, bool)
    k = len(rewards) if k is None else k
    idx = [i for i in np.argsort(-rewards, kind='stable') if valid[i]]
    m = min(k // 2, len(idx))
    if m == 0:
        return None
    w = np.zeros(len(rewards))
    raw = np.log(m + .5) - np.log(np.arange(1, m + 1))
    w[idx[:m]] = raw / raw.sum()
    return w


# --- the critic of a held-out driver ------------------------------------------------------------------------------------------
def train_critic(test_driver, members=5):
    """Ensemble on every driver but `test_driver` (cached per driver set and data hash)."""
    others = [d for d in oc.DRIVERS if d != test_driver]
    data = oc.dataset(others)
    h = hashlib.sha256(json.dumps({d: sorted(zip(v['keys'], np.nan_to_num(v['gain']).round(9).tolist())) for d, v in data.items()},
                                  sort_keys=True).encode()).hexdigest()[:16]
    path = RUNS / 'critic_ocd' / 'transfer' / f'without_{test_driver}_{h}_m{members}.pkl'
    if path.exists():
        return pickle.loads(path.read_bytes()), data, h
    ens = oc.Ensemble.train([(v['X'], v['S'], v['drivable'], v['gain']) for v in data.values()], False, n=members)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(ens))
    return ens, data, h


def critic_score(ens, X):
    p, g = ens.predict(np.asarray(X, float), None)
    return p * g + (1 - p) * oc.CRASH_S


def actor_reward(anchor_lap, label, crash=oc.CRASH_S):
    """The reward the actor is trained on for one driven setup (CriticSearch.step): anchor lap - lap [s], `crash` if not drivable."""
    return crash if label is None else anchor_lap - label


def expected_reward(ens, X, a, crash=oc.CRASH_S):
    """S(x) = E[actor_reward | x] for an anchor whose gain over the default is a (= default - anchor lap) (23 Dec, review 3a).
    The critic predicts P(drivable) p and the CONDITIONAL gain over the default g = default - lap given drivable, so a drivable lap
    gives anchor lap - lap = g - a and S = p (g - a) + (1 - p) crash. The ensemble is an equal-weight mixture of its members, so the
    expectation is the members' mean of p_m (g_m - a) + (1 - p_m) crash (not mean(p) (mean(g) - a) + ..., which drops cov(p, g)).
    `a`: scalar or one value per row of X."""
    P, G = ens.predict_members(np.asarray(X, float), None)
    return (P * (G - np.asarray(a, float)) + (1 - P) * crash).mean(0)


def pretrain(actor, ens, anchor_setups, cfg, seed):
    """PPO-style updates of the actor against the critic only (no driving): from anchors drawn from the training drivers' drivable
    setups and the default, reward = critic score of the moved setup - critic score of the anchor. Returns a log."""
    from rlsetup.ac.knobs import ACSetup
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    opt = torch.optim.Adam(actor.parameters(), lr=cfg.pretrain_lr)
    anchors = [ACSetup.from_dict(s) for s in anchor_setups]
    ax = np.array([a.to_normalized() for a in anchors])
    a_score = critic_score(ens, ax)
    if cfg.objective == 'anchor':           # the anchor's gain over the default as the critic sees it (mixture mean, given drivable)
        a_gain = ens.predict_members(ax, None)[1].mean(0)
    log = []
    for step in range(cfg.pretrain_steps):
        idx = rng.choice(len(anchors), cfg.pretrain_anchors, replace=False)
        xa = torch.as_tensor(ax[idx], dtype=torch.float32)
        with torch.no_grad():
            d = actor.dist(xa)
            raw = d.sample((cfg.pretrain_samples,))                       # (S, A, 15)
        clicks = clicks_of(raw.numpy(), cfg.max_clicks)
        xn = np.array([[apply_clicks(anchors[i], clicks[s, j]).to_normalized() for j, i in enumerate(idx)]
                       for s in range(cfg.pretrain_samples)])
        if cfg.objective == 'anchor':       # the actor's expected reward, in the critic's model, against the critic's anchor gain
            r = expected_reward(ens, xn.reshape(-1, 15), np.tile(a_gain[idx], cfg.pretrain_samples)).reshape(cfg.pretrain_samples, len(idx))
        else:
            r = critic_score(ens, xn.reshape(-1, 15)).reshape(cfg.pretrain_samples, len(idx)) - a_score[idx][None]
        adv = torch.as_tensor((r - r.mean(0, keepdims=True)) / max(float(r.std()), cfg.adv_scale_min), dtype=torch.float32)
        old_lp = d.log_prob(raw).sum(-1)
        for _ in range(cfg.ppo_epochs):
            lp = actor.dist(xa).log_prob(raw).sum(-1)
            ratio = (lp - old_lp).clamp(max=80.).exp()          # exp(>88.7) overflows float32 -> inf -> NaN weights (PC, 14 Dec); identical below
            loss = -torch.min(ratio * adv, ratio.clamp(1 - cfg.ppo_clip, 1 + cfg.ppo_clip) * adv).mean()
            loss = loss + cfg.mean_penalty * (actor.net(xa) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if getattr(cfg, 'std_param', 'clamp') == 'project':
                actor.project_()
        if step % 50 == 0 or step == cfg.pretrain_steps - 1:
            log.append({'step': step, 'critic_gain_mean': float(r.mean()), 'critic_gain_best_per_anchor': float(r.max(0).mean()),
                        'mean_abs_clicks': float(d.mean.abs().mean()), 'std_clicks': float(d.stddev.mean())})
    return log


class CriticSearch(PolicySearch):
    """PolicySearch with the anchor-reading actor and a fixed critic filter (see the module docstring)."""

    history = None                               # search.pkl saved before critic_ppo_history has no such attribute
    stall = 0                                    # batches in a row without a new best (critic_ppo_history_rot)

    def __init__(self, seed, cfg, ens, critic_info, others=None, default_label=None, history=None):
        super().__init__(1, 15, seed, cfg)
        torch.manual_seed(int(seed))
        self.policy = AnchorActor(15, cfg)
        self.opt = torch.optim.Adam(self.policy.parameters(), lr=cfg.lr) if cfg.lr > 0 else None
        self._keep_start_actor()
        self.critic, self.critic_info, self.pretrain_log = ens, critic_info, []
        if cfg.critic_online or cfg.history:     # own copy: the cached ensemble is never changed
            if others is None or default_label is None:
                raise ValueError('critic_online needs the other drivers\' rows and the driver\'s default label')
            self.critic = oc.Ensemble([copy.deepcopy(m) for m in ens.members], ens.use_style)
        self.others, self.default_label, self.critic_log = others, default_label, []
        self.history = history                   # (X, drivable, gain) of this driver's earlier searches (critic_ppo_history only)
        if cfg.history:
            if history is None or not len(history[0]):
                raise ValueError('critic_ppo_history needs the driver\'s earlier learning-off laps')
            self._finetune(np.empty((0, 15)), np.empty(0, bool), np.empty(0), 999)
            self.critic_log.append({'batch': 0, 'n_own': 0, 'own_drivable': 0, 'n_history': int(len(history[0]))})

    def _update_critic(self, batch):
        """critic_ppo_online: fine-tune every member on the other drivers' rows + this driver's laps so far (balanced weight)."""
        from rlsetup.ac.knobs import ACSetup
        keys = [e['key'] for e in self.evals]
        Xn = np.array([ACSetup.from_dict(self.setups[k]).to_normalized() for k in keys], float)
        lab = np.array([np.nan if self.labels[k] is None else self.labels[k] for k in keys])
        dn, gn = ~np.isnan(lab), self.default_label - lab
        self._finetune(Xn, dn, gn, batch)
        self.critic_log.append({'batch': batch, 'n_own': int(len(Xn)), 'own_drivable': int(dn.sum())})

    def _finetune(self, Xn, dn, gn, batch):
        """Every member on the other drivers' rows + the own rows (history first, if any), own rows weighted n_others / n_own."""
        from .td3_search import finetune
        Xo, do, go = self.others
        if self.history is not None:
            Xh, dh, gh = self.history
            Xn, dn, gn = np.vstack([Xh, Xn]), np.r_[dh, dn], np.r_[gh, gn]
        w = np.r_[np.ones(len(Xo)), np.full(len(Xn), len(Xo) / len(Xn))]
        finetune(self.critic.members, np.vstack([Xo, Xn]), np.r_[do, dn], np.r_[go, gn], w, self.cfg, 1000 * batch + self.seed)

    def do_pretrain(self, anchor_setups):
        if self.cfg.pretrain:
            self.pretrain_log = pretrain(self.policy, self.critic, anchor_setups, self.cfg, self.seed)
            if self.cfg.lr > 0:
                self.opt = torch.optim.Adam(self.policy.parameters(), lr=self.cfg.lr)     # fresh optimiser for the real laps
        self._keep_start_actor()

    def _keep_start_actor(self):
        """'rank' arms: a frozen copy of the actor as the search starts (after any pre-training), the reference of the drift
        instrumentation (_rank_diag). No random numbers; other arms unchanged."""
        if self.cfg.actor_update == 'rank':
            self.policy0 = copy.deepcopy(self.policy).requires_grad_(False)

    def step(self, batch):
        from rlsetup.ac.knobs import ACSetup
        _, feasible_fn, _ = self._rt
        cfg = self.cfg
        a = self.best()
        if a is None:
            raise RuntimeError('no drivable setup to anchor on')
        best_before = a['label_s']
        anchor, anchor_lap = ACSetup.from_dict(self.setups[a['key']]), a['label_s']
        if cfg.rotate_k and self.stall:
            a = self._rotated_anchor(a)
            anchor, anchor_lap = ACSetup.from_dict(a['setup']), a['label_s']
        self.last_anchor = a['key']
        xa = torch.as_tensor(anchor.to_normalized(), dtype=torch.float32)[None]
        with torch.no_grad():
            d = self.policy.dist(xa)
            mean, std = d.mean[0].numpy().copy(), d.stddev[0].numpy().copy()
        cand, seen, draws = [], set(), []
        for _ in range(cfg.max_draws):
            if len(cand) == cfg.n_cand and (cfg.actor_update != 'onpolicy' or len(draws) >= cfg.n_update):
                break                                       # 'selected': exactly the draws (and random stream) as before 23 Dec
            x = self.rng.normal(mean, std)
            c = clicks_of(x, cfg.max_clicks)
            s = apply_clicks(anchor, c)
            k = s.digest()
            if cfg.actor_update == 'onpolicy' and len(draws) < cfg.n_update:
                draws.append({'x': x, 'key': k, 'setup': s})       # every raw draw, kept or not: an i.i.d. sample of the actor
            if len(cand) == cfg.n_cand:
                continue
            if k in self.labels or k in seen:
                continue
            seen.add(k)
            cand.append({'x': x, 'key': k, 'setup': s, 'clicks': c})
        if not cand:
            self.log.append({'batch': batch, 'n_new': 0, 'n_infeasible': 0, 'new_labels': []})
            return self.log[-1]
        Xc = np.array([c['setup'].to_normalized() for c in cand])
        p, g = self.critic.predict(Xc, None)
        if cfg.objective == 'anchor':
            if self.default_label is None:
                raise ValueError("objective 'anchor' needs the driver's default label")
            sc = expected_reward(self.critic, Xc, self.default_label - anchor_lap, cfg.crash_reward)
        else:
            sc = p * g + (1 - p) * oc.CRASH_S
        order = np.argsort(-sc)
        picked, n_infeasible = [], 0
        for i in order:
            if len(picked) == cfg.batch:
                break
            c = cand[i]
            if not feasible_fn(c['setup']):
                self.labels[c['key']] = None
                self.setups[c['key']] = c['setup'].to_dict()
                n_infeasible += 1
                continue
            picked.append((i, c))
        new = [{'setup': c['setup'], 'source': 'policy', 'anchor_key': a['key'], 'clicks': c['clicks'].tolist()} for _, c in picked]
        self._drive(new, batch)
        samples = [c for _, c in picked]
        rewards = np.array([actor_reward(anchor_lap, self.labels[s['key']], cfg.crash_reward) for s in samples])
        if cfg.actor_update == 'onpolicy':
            if cfg.critic_online:                    # the critic learns this batch's laps first; its estimates then fill the rest
                self._update_critic(batch)
            r_draw, n_real = self._draw_rewards(draws, anchor_lap, feasible_fn)
            info = (self._update_onpolicy(xa, draws, r_draw, mean, std) if cfg.lr > 0 else {'updated': False})
            info.update(n_draws=len(draws), n_real_reward=n_real)
        elif cfg.actor_update == 'rank':
            valid = [self.labels[s['key']] is not None for s in samples]
            info = self._update_rank(xa, samples, rewards, valid, mean, std) if cfg.lr > 0 else {'updated': False}
            info.update(self._rank_diag(xa, samples, rewards, valid, mean, info))
            if cfg.critic_online:
                self._update_critic(batch)
        else:
            info = self._update_anchor(xa, samples, rewards, mean, std) if cfg.lr > 0 else {'updated': False}
            if cfg.critic_online:
                self._update_critic(batch)
        b = self.best()
        if cfg.rotate_k:
            self.stall = 0 if b['label_s'] < best_before else self.stall + 1
        self.log.append({'batch': batch, 'anchor_key': a['key'], 'anchor_s': anchor_lap, 'stall': self.stall, 'n_cand': len(cand), 'n_new': len(new),
                         'n_infeasible': n_infeasible, 'new_labels': [self.labels[s['key']] for s in samples],
                         'critic_p': [float(p[i]) for i, _ in picked], 'critic_gain': [float(g[i]) for i, _ in picked],
                         'critic_score': [float(sc[i]) for i, _ in picked], 'objective': cfg.objective,
                         'mean_clicks': mean.tolist(), 'std_clicks': std.tolist(), 'best_s': b and b['label_s'], **info})
        return self.log[-1]

    def _draw_rewards(self, draws, anchor_lap, feasible_fn):
        """Per raw draw: the actor's reward if the outcome is known (driven now or before, history, or infeasible = crash without
        driving), else the critic's expected reward S (objective 'anchor', the critic as updated on this batch)."""
        cfg = self.cfg
        r, unknown = np.empty(len(draws)), []
        for i, d in enumerate(draws):
            if d['key'] in self.labels:
                r[i] = actor_reward(anchor_lap, self.labels[d['key']], cfg.crash_reward)
            elif not feasible_fn(d['setup']):
                r[i] = cfg.crash_reward
            else:
                unknown.append(i)
        if unknown:
            X = np.array([draws[i]['setup'].to_normalized() for i in unknown])
            r[unknown] = expected_reward(self.critic, X, self.default_label - anchor_lap, cfg.crash_reward)
        return r, len(draws) - len(unknown)

    def _update_onpolicy(self, xa, draws, rewards, mean, std):
        """PPO (same clip, epochs, lr, mean penalty and advantage scaling as _update_anchor) on raw draws that are i.i.d. from the
        old actor, so the likelihood ratio new/old is the right importance weight; no pseudo-sample is added."""
        if not len(draws):
            return {'updated': False}
        cfg = self.cfg
        adv = torch.as_tensor((rewards - rewards.mean()) / max(float(rewards.std()), cfg.adv_scale_min), dtype=torch.float32)
        X = torch.as_tensor(np.array([d['x'] for d in draws]), dtype=torch.float32)
        old = torch.distributions.Normal(torch.as_tensor(mean, dtype=torch.float32), torch.as_tensor(std, dtype=torch.float32))
        old_lp = old.log_prob(X).sum(-1)
        for _ in range(cfg.ppo_epochs):
            lp = self.policy.dist(xa.expand(len(X), -1)).log_prob(X).sum(-1)
            ratio = (lp - old_lp).clamp(max=80.).exp()
            loss = -torch.min(ratio * adv, ratio.clamp(1 - cfg.ppo_clip, 1 + cfg.ppo_clip) * adv).mean()
            loss = loss + cfg.mean_penalty * (self.policy.net(xa) ** 2).mean()
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
            if cfg.std_param == 'project':
                self.policy.project_()
        with torch.no_grad():
            d = self.policy.dist(xa)
            kl = float(torch.distributions.kl_divergence(old, torch.distributions.Normal(d.mean[0], d.stddev[0])).sum())
        return {'updated': True, 'loss': float(loss.detach()), 'reward_mean': float(rewards.mean()), 'reward_max': float(rewards.max()),
                'kl': kl, 'epochs': cfg.ppo_epochs}

    def _update_rank(self, xa, samples, rewards, valid, mean, std):
        """actor_update='rank': the same PPO clipped-ratio surrogate, epochs, clip, lr and mean penalty as _update_anchor, on the
        batch's REAL driven picks only, with the non-negative rank weights of rank_weights (scaled to mean 1 over the picks) as the
        advantages. No pseudo-sample; nothing pushes the actor away from bad picks.

        What it is (2nd review, 23 Dec, point 3; replaces the earlier "AWR-type" wording, which was wrong). With x_a the anchor,
        a_i the raw draws of the n driven picks, w_i >= 0 (sum 1), rho_i = pi(a_i | x_a) / pi_old(a_i | x_a), eps = ppo_clip and
        A_i = n w_i >= 0, the loss is  -(1/n) sum_i min(rho_i A_i, clip(rho_i, 1 - eps, 1 + eps) A_i) + mean_penalty * mean(net(x_a)^2).
        Because A_i >= 0, min(rho A, clip(rho) A) = A min(rho, 1 + eps): the objective is sum_i w_i min(rho_i, 1 + eps), i.e. raise the
        likelihood of the weighted picks, each by at most the factor 1 + eps, while the penalty pulls the mean back toward the anchor.
        Its gradient at theta_old (rho = 1) equals that of the weighted log-likelihood sum_i w_i log pi(a_i | x_a), and with the
        spread fixed (sigma) the gradient w.r.t. the mean is sum_i w_i (a_i - mu) / sigma^2: toward the weighted mean of the picks.
        Later epochs differ from weighted maximum likelihood (factor rho_i; a pick stops contributing once rho_i > 1 + eps). The KL
        cap (max_kl) bounds the change at x_a: with a fixed spread KL(old || new) = |d mu|^2 / (2 sigma^2), so 0.5 nats = 1 click
        (Euclidean, over the 15 knobs) at sigma = 1.
        What it is NOT: AWR (Peng et al. 2019) regresses on exp(A / beta)-weighted log-likelihood; its derivation targets
        pi* ~ mu exp(A_mu / beta) for the distribution mu that generated the data, with advantages of mu. Here the weights are ranks
        truncated to the better half, and the picks are NOT draws from pi_old: they are the critic's top 8 of 256 draws (feasible
        only), so rho_i is not an importance weight for their distribution and the objective is neither PPO's surrogate of the
        return nor AWR's projection. No improvement guarantee of AWR, RWR or PPO carries over: the step can follow the critic's
        selection errors, and it reinforces the best valid picks even when none beats the anchor (instrumented, _rank_diag)."""
        w = rank_weights(rewards, valid) if len(samples) else None
        if w is None:
            return {'updated': False, 'reason': 'no valid pick'}
        cfg = self.cfg
        adv = torch.as_tensor(w * len(w), dtype=torch.float32)
        X = torch.as_tensor(np.array([s['x'] for s in samples]), dtype=torch.float32)
        old = torch.distributions.Normal(torch.as_tensor(mean, dtype=torch.float32), torch.as_tensor(std, dtype=torch.float32))
        old_lp = old.log_prob(X).sum(-1)

        def kl_of():
            with torch.no_grad():
                d = self.policy.dist(xa)
                return float(torch.distributions.kl_divergence(old, torch.distributions.Normal(d.mean[0], d.stddev[0])).sum())
        epochs, backtrack = 0, 0
        for _ in range(cfg.ppo_epochs):
            if cfg.max_kl > 0:
                theta0, opt0 = copy.deepcopy(self.policy.state_dict()), copy.deepcopy(self.opt.state_dict())
            lp = self.policy.dist(xa.expand(len(X), -1)).log_prob(X).sum(-1)
            ratio = (lp - old_lp).clamp(max=80.).exp()
            loss = -torch.min(ratio * adv, ratio.clamp(1 - cfg.ppo_clip, 1 + cfg.ppo_clip) * adv).mean()
            loss = loss + cfg.mean_penalty * (self.policy.net(xa) ** 2).mean()
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
            if cfg.std_param == 'project':
                self.policy.project_()
            epochs += 1
            if cfg.max_kl > 0 and (kl := kl_of()) > cfg.max_kl:      # same back-tracking trust region as _update_anchor
                theta1 = copy.deepcopy(self.policy.state_dict())
                a = 1.
                while kl > cfg.max_kl and backtrack < 30:
                    a, backtrack = a / 2, backtrack + 1
                    self.policy.load_state_dict({k: theta0[k] + a * (theta1[k] - theta0[k]) for k in theta0})
                    kl = kl_of()
                if kl > cfg.max_kl:
                    self.policy.load_state_dict(theta0)
                self.opt.load_state_dict(opt0)
                break
        return {'updated': True, 'loss': float(loss.detach()), 'reward_mean': float(np.mean(rewards)),
                'reward_max': float(np.max(rewards)), 'kl': kl_of(), 'epochs': epochs, 'backtrack': backtrack,
                'weights': w.tolist(), 'n_valid': int(np.sum(valid))}

    @torch.no_grad()
    def _rank_diag(self, xa, samples, rewards, valid, mean, info):
        """Instrumentation of the 'rank' arms (2nd review, 23 Dec, point 7: in 50 of 65 update-eligible dev batches the valid picks
        all failed to beat the anchor, and the rank step still reinforces the best of them). Read-only: no optimiser step and no
        random numbers, so the search is unchanged. Logged for the learning arm and its frozen / random-proposal controls alike.
          n_valid, n_improving  valid picks, and valid picks faster than the anchor (reward = anchor lap - lap > 0)
          no_improvement        some pick valid, none faster than the anchor
          drift_before/after    |mean at x_a - the starting actor's mean at x_a| [clicks], before / after this batch's update
                                (starting actor = after pre-training; 0 for the frozen and random-proposal controls)
          if the actor was updated: dmu_norm = |mean change at x_a|, target_dist = |weighted mean of the picks - old mean|,
          cos_dmu_target (direction check), w_non_improving = weight put on picks that do NOT beat the anchor (1.0 in a
          no-improvement batch), no_improvement_update"""
        rewards, valid = np.asarray(rewards, float), np.asarray(valid, bool)
        improving = valid & (rewards > 0)
        out = {'n_valid': int(valid.sum()), 'n_improving': int(improving.sum()),
               'no_improvement': bool(valid.any() and not improving.any())}
        mean_after = self.policy.dist(xa).mean[0].numpy().astype(float)
        out['mean_after_clicks'] = mean_after.tolist()
        p0 = getattr(self, 'policy0', None)
        if p0 is not None:
            mean0 = p0.dist(xa).mean[0].numpy().astype(float)
            out['drift_before'] = float(np.linalg.norm(mean - mean0))
            out['drift_after'] = float(np.linalg.norm(mean_after - mean0))
        if info.get('updated'):
            w = np.asarray(info['weights'], float)
            dmu = mean_after - mean
            tdir = w @ np.array([s['x'] for s in samples], float) - mean
            nd, nt = float(np.linalg.norm(dmu)), float(np.linalg.norm(tdir))
            out.update(dmu_norm=nd, target_dist=nt, cos_dmu_target=float(dmu @ tdir / (nd * nt)) if nd > 0 and nt > 0 else None,
                       w_non_improving=float(w[~improving].sum()), no_improvement_update=out['no_improvement'])
        return out

    def _rotated_anchor(self, best):
        """The (stall mod K)-th fastest distinct drivable setup known (index 0 = the best): own laps and the preloaded history labels."""
        known = sorted((lab, k) for k, lab in self.labels.items() if lab is not None)[:self.cfg.rotate_k]
        lab, k = known[self.stall % len(known)]
        return {'key': k, 'label_s': lab, 'setup': self.setups[k]}

    def _update_anchor(self, xa, samples, rewards, mean, std):
        """PolicySearch._update with the anchor as the actor's input."""
        if not len(samples):
            return {'updated': False}
        rewards = np.append(rewards, 0.)
        adv = torch.as_tensor((rewards - rewards.mean()) / max(float(rewards.std()), self.cfg.adv_scale_min), dtype=torch.float32)
        X = torch.as_tensor(np.array([s['x'] for s in samples] + [np.zeros_like(mean)]), dtype=torch.float32)
        old = torch.distributions.Normal(torch.as_tensor(mean, dtype=torch.float32), torch.as_tensor(std, dtype=torch.float32))
        old_lp = old.log_prob(X).sum(-1)
        def kl_of():
            with torch.no_grad():
                d = self.policy.dist(xa)
                return float(torch.distributions.kl_divergence(old, torch.distributions.Normal(d.mean[0], d.stddev[0])).sum())
        epochs, kl, backtrack = 0, 0., 0
        for _ in range(self.cfg.ppo_epochs):
            if self.cfg.max_kl > 0:
                theta0, opt0 = copy.deepcopy(self.policy.state_dict()), copy.deepcopy(self.opt.state_dict())
            lp = self.policy.dist(xa.expand(len(X), -1)).log_prob(X).sum(-1)
            ratio = (lp - old_lp).clamp(max=80.).exp()          # exp(>88.7) overflows float32 -> inf -> NaN weights (PC, 14 Dec); identical below
            loss = -torch.min(ratio * adv, ratio.clamp(1 - self.cfg.ppo_clip, 1 + self.cfg.ppo_clip) * adv).mean()
            loss = loss + self.cfg.mean_penalty * (self.policy.net(xa) ** 2).mean()
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
            if self.cfg.std_param == 'project':
                self.policy.project_()
            if self.cfg.max_kl > 0 and (kl := kl_of()) > self.cfg.max_kl:
                # 22 Dec root-cause fix: the unbounded update moved the mean ~25 clicks per batch (median KL 66 nats, test #1 logs).
                # Back-track this epoch's step along its own direction until KL(old || new) <= max_kl, then stop the epochs.
                theta1 = copy.deepcopy(self.policy.state_dict())
                a = 1.
                while kl > self.cfg.max_kl and backtrack < 30:
                    a, backtrack = a / 2, backtrack + 1
                    self.policy.load_state_dict({k: theta0[k] + a * (theta1[k] - theta0[k]) for k in theta0})
                    kl = kl_of()
                if kl > self.cfg.max_kl:
                    self.policy.load_state_dict(theta0)
                    kl = kl_of()
                self.opt.load_state_dict(opt0)
                epochs += 1
                break
            epochs += 1
        return {'updated': True, 'loss': float(loss.detach()), 'reward_mean': float(rewards.mean()), 'reward_max': float(rewards.max()),
                'kl': kl_of(), 'epochs': epochs, 'backtrack': backtrack}

    def save(self, rdir):
        super().save(rdir)
        st = json.loads((rdir / 'state.json').read_text())
        st['critic'] = self.critic_info
        st['pretrain_log'] = self.pretrain_log
        if self.cfg.critic_online:
            st['critic_log'] = self.critic_log
        (rdir / 'state.json').write_text(json.dumps(st, indent=1, default=float))


__all__ = ['VARIANTS', 'CriticConfig', 'CriticSearch', 'AnchorActor', 'train_critic', 'pretrain', 'critic_score']
