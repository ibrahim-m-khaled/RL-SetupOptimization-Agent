"""The A3-fix setup agent 'rlfix_noactor' (rlsetup.a3.rl) on the AC SF70H, driven by a style driver.

Kept from A3 unchanged (imported, not copied): RLAgent's batch logic (trust ball, QSS sweeps around the top-3, diverse far
slots, LCB-1 ranking, radius rule against the critic mean, incumbent re-drive after batches 2 and 4, min distance 0.15 from
driven setups), the residual two-head critic (rlsetup.a2.critic2) as a 5-member ensemble, and search.py's budget, hand-over,
repair, batch assembly and confirmation rules.

Changed for the AC car, each because the A3 piece is specific to the sf70h_f1 car or to Barcelona:
  - no game-q1 input to the critic: q1 is the C3 critic trained on human sf70h_f1 setups at Barcelona (critic2's 'no q1' arm,
    Features(use_q1=False)); `fit_ensemble_noq1` is ensemble.fit_ensemble with that one switch;
  - knob_scale None (isotropic ball): A3-fix's per-knob semi-axes come from a ridge fit of sf70h_f1 labels on sf70h_f1 knobs;
  - p = the 15 AC knobs of rlsetup.ac.knobs (ACSetup.to_normalized / from_normalized, snapped to the click grid);
  - feasibility = inside [-1, 1] and the AC ground-contact gate (rlsetup.ac.car.ground_contact).
No A3 file is edited (the A3-confirm protocol guard compares their configs).

METHOD_ACTOR = A3's full 'rlfix' arm (actor slots on) with the same changes. The actor is A3's ResidualActor: a fresh 15-knob head
on the frozen A1 encoder, trained per anchor against the critic's Q1 (rl.actor_outputs). A3 fed the encoder the Barcelona median
state; here it gets the driver's own state at Monza (load_a1). The state is fixed during a search, so the encoder output is a
constant vector and the head acts as a learned step from the anchor: style changes the step only through that vector.
"""
from dataclasses import replace, asdict
import numpy as np
import torch

from .paths import configure
configure()
from rlsetup.a2 import critic2  # noqa: E402
from rlsetup.a3 import ensemble, rl, search  # noqa: E402

METHOD = 'rlfix_noactor_style'
METHOD_ACTOR = 'rlfix_style'


def noactor_config():
    """rl.variant_config('rlfix_noactor') with an isotropic ball (see the module docstring)."""
    cfg = replace(rl.RLConfig(), **rl.FIX_CHANGES, knob_scale=None, slot_fill='diverse')
    if not cfg.r_bounds[0] > cfg.actor_dedupe:
        raise ValueError('the radius floor must stay above the actor dedupe threshold')
    return cfg


def actor_config():
    """rl.variant_config('rlfix') with an isotropic ball (see the module docstring)."""
    return replace(noactor_config(), slot_fill='actor')


def load_a1(driver, a1_dir=None, seed=0):
    """(A1 encoder, width, state (1, d)) as rl.load_a1 returns, from the A1 delivery's seed<seed>.pt; state = the C3 critic's
    state at Monza with the driver's style (style_critic)."""
    from pathlib import Path
    import os
    from rlsetup.actor.bundle import ActorBundle
    from . import style_critic as sc
    d = Path(a1_dir or os.environ.get(sc.A1_ENV) or sc.A1_DIR)
    b = ActorBundle.load(d / f'seed{seed}.pt')
    state = np.asarray(sc.bundle().state(sc.TRACK, sc.driver_style(driver), None), float).reshape(1, -1)
    return b.actor.net[:-1], b.actor.net[-1].in_features, torch.as_tensor(state, dtype=torch.float32)


def fit_ensemble_noq1(Q, D, cfg=ensemble.EnsembleConfig(), seeds=None):
    """ensemble.fit_ensemble with Features(use_q1=False): inputs p only. Same seeds, bootstrap, residual head and steps."""
    seeds = ensemble.member_seeds(0, cfg.n_members) if seeds is None else list(seeds)
    ccfg = critic2.CriticConfig(hidden=cfg.hidden, lr=cfg.lr, wd_body=cfg.wd_body, wd_g=cfg.wd_g)
    Pq = np.array([r['p'] for r in Q], float)
    yq = np.array([r['y_qss'] for r in Q], float)
    zq = np.zeros(len(Q))
    Pd = np.array([r['p'] for r in D], float).reshape(-1, Pq.shape[1])
    yd = np.array([r['y_drv'] for r in D], float)
    feat = critic2.Features(zq, False)
    keys = np.array([r['setup_key'] for r in D])
    uk = sorted(set(keys))
    models, info = [], []
    for s in seeds:
        if len(uk):
            pick = np.random.default_rng(s).choice(len(uk), len(uk), replace=True)
            idx = np.concatenate([np.flatnonzero(keys == uk[j]) for j in pick])
        else:
            pick, idx = np.zeros(0, int), np.zeros(0, int)
        m, snaps = critic2.fit_mlp(feat.np(Pq, zq), yq, feat.np(Pd[idx], np.zeros(len(idx))) if len(idx) else np.zeros((0, Pq.shape[1])),
                                   yd[idx], 'residual', cfg.w_drv, (cfg.steps,), ccfg, s)
        m.load_state_dict(snaps[cfg.steps])
        if not len(idx):
            with torch.no_grad():
                m.g.weight.zero_()
                m.g.bias.zero_()
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        models.append(m)
        info.append({'seed': s, 'n_drv_rows': int(len(idx)), 'n_drv_setups_unique': int(len(set(pick.tolist())))})
    return ensemble.EnsembleCritic(models, feat, game_q1=None), {'members': info, 'n_qss': len(Q), 'n_drv': len(D),
                                                                 'config': asdict(cfg), 'use_q1': False}


def zero_q1(P):
    return np.zeros(len(np.atleast_2d(P)))


class StyleRLAgent(rl.RLAgent):
    """RLAgent ('rlfix_noactor' preset) with the no-q1 critic. Bind an rl.Runtime(feasible_fn, qss_fn, zero_q1, a1=None,
    qss_ref_s, control_s) before use."""
    name = METHOD
    default_config = staticmethod(noactor_config)

    def __init__(self, repeat, sigma_seed_s, qss_rows, cfg=None, ens_cfg=ensemble.EnsembleConfig()):
        cfg = self.default_config() if cfg is None else cfg
        if cfg.slot_fill != self.default_config().slot_fill:
            raise ValueError(f'{self.name} needs slot_fill {self.default_config().slot_fill}')
        super().__init__(repeat, sigma_seed_s, qss_rows, cfg, ens_cfg)

    def fit(self, evals):
        Q, D = self.training_rows(evals)
        critic, info = fit_ensemble_noq1(Q, D, self.ens_cfg, ensemble.member_seeds(self.repeat))
        return critic, D, info


    def bind(self, runtime):
        if self.cfg.slot_fill == 'actor' and runtime.a1 is None:
            raise ValueError(f'{self.name} needs the A1 encoder in the runtime (load_a1)')
        return super().bind(runtime)


class StyleRLActorAgent(StyleRLAgent):
    """RLAgent ('rlfix' preset, actor slots) with the no-q1 critic. Bind runtime(..., a1=load_a1(driver))."""
    name = METHOD_ACTOR
    default_config = staticmethod(actor_config)


AGENTS = {METHOD: StyleRLAgent, METHOD_ACTOR: StyleRLActorAgent}


def runtime(feasible_fn, qss_fn, qss_ref_s, control_s, a1=None):
    return rl.Runtime(feasible_fn, qss_fn, zero_q1, a1, qss_ref_s, control_s)


__all__ = ['METHOD', 'METHOD_ACTOR', 'AGENTS', 'StyleRLAgent', 'StyleRLActorAgent', 'noactor_config', 'actor_config', 'load_a1',
           'fit_ensemble_noq1', 'runtime', 'search']
