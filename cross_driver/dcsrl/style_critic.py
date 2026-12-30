"""The C3 game critic (RL-SetupOptimization-Agent, critic 1 of C3 T0|E) as the style-aware q1 of the setup agent.

A3 fed `rlfix` a game-q1 input from this critic at Barcelona with the MEDIAN style (rlsetup.a2.critic_link.query, style=None).
Here the critic is queried with the requested driver's own style: state = (the driver's 12 style numbers of style-rl,
`targets_f1/style12.json` of the driver config's `style_targets`, the same 12 numbers the critic was trained on: rlsetup.style
is a port of style-rl's dstyle), track Monza, all games pooled (QUERY_GAME). q1 = -J (% gap to the track median, higher = better).

AC setup -> the critic's 15 OCD knobs (rlsetup.critic.config.KNOB_ORDER), the AC analogue of the game adapter
(rlsetup.critic.sources.f1_game_map.game_to_knobs):
  ride frequencies, roll stiffness K_phi and its front share, front ride height, rake, brake bias, camber, toe per wheel:
      the AC car's own physical values (ACSetup.derived, aero=False);
  aero_level, aero_front_share: the game formulas on the wing menu fraction, AC wing range 0..30 deg instead of the game's 0..50;
  lsd_lock_drive / lsd_lock_coast: constant (the AC SF70H has no diff knob), LSD_DRIVE / LSD_COAST;
  then normalised with the critic's bounds and clipped to [-1, 1] (the share of clipped knobs is reported: off-support).
"""
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from .paths import configure

DEFAULT_BUNDLE = Path.home() / 'Documents/RL-SetupOptimization-Agent/runs/critic_c3/bundles_20261122_final/T0_E_critic1.pt'
BUNDLE_ENV = 'DCSRL_C3_BUNDLE'
TRACK = 'monza'
AC_WING_MAX = 30.                      # AC SF70H wing items 0..30 deg (rlsetup.ac.knobs)
LSD_DRIVE, LSD_COAST = .15, .30        # PLACEHOLDER: the replica's drivetrain.ini locks (rlsetup.ac.data KNOWN REPLICA GAP)
AERO_SHARE_LOW, AERO_SHARE_SPAN = .35, .25     # the game map's values (f1_game_map.F1GameMapConfig)


def bundle_path():
    return Path(os.environ.get(BUNDLE_ENV) or DEFAULT_BUNDLE)


@lru_cache(maxsize=1)
def bundle():
    configure()
    from rlsetup.critic.c3_bundle import C3Bundle
    return C3Bundle.load(bundle_path(), require_td3_q=True)


def driver_style(driver):
    """The driver's 12 raw style numbers in the critic's key order (rlsetup.style.KEYS), from style-rl's style12.json."""
    configure()
    from rlsetup.style import KEYS
    from .jobs import driver_config
    cfg = driver_config(driver)
    target = cfg['env_flags'][cfg['env_flags'].index('--zone') + 1]
    data = json.loads((Path(os.environ['STYLE_RL_DIR']) / cfg['style_targets'] / 'style12.json').read_text())
    if list(data['keys']) != list(KEYS):
        raise ValueError(f"style-rl's style12 keys {data['keys']} differ from the critic's {list(KEYS)}")
    return np.array([data['drivers'][target][k] for k in KEYS], float)


def critic_knobs(setup):
    """Physical critic knobs (15, KNOB_ORDER) of an ACSetup."""
    from rlsetup.critic.config import KNOB_ORDER
    d = setup.derived(aero=False)
    fw, rw = setup.wing_front_deg, setup.wing_rear_deg
    s = (fw + 1) / (fw + rw + 2)
    s_min, s_span = 1 / (AC_WING_MAX + 2), AC_WING_MAX / (AC_WING_MAX + 2)
    v = dict(ride_freq_front_hz=d['ride_freq_hz']['front'], ride_freq_rear_hz=d['ride_freq_hz']['rear'],
             roll_stiffness_Nm_per_rad=d['K_phi_Nm_per_rad'], roll_stiffness_front_share=d['chi_front_share'],
             ride_height_front_m=d['ride_height_m']['front'], rake_m=d['rake_m'],
             aero_level=(fw + rw) / (2 * AC_WING_MAX), aero_front_share=AERO_SHARE_LOW + AERO_SHARE_SPAN * (s - s_min) / s_span,
             brake_bias_front=d['brake_bias_front'], camber_front_deg=d['camber_deg']['front'], camber_rear_deg=d['camber_deg']['rear'],
             toe_front_deg=d['toe_per_wheel_deg']['front'], toe_rear_deg=d['toe_per_wheel_deg']['rear'],
             lsd_lock_drive=LSD_DRIVE, lsd_lock_coast=LSD_COAST)
    return np.array([v[k] for k in KNOB_ORDER], float)


class StyleQ1:
    """q1 of the C3 critic for one driver at Monza: numpy `q1_fn(P_ac)` and torch `__call__` (A3's game_q1 interface;
    not differentiable through the AC -> critic map, which the no-actor agent does not need). Cached per setup digest."""

    def __init__(self, driver):
        self.driver = driver
        self.style = driver_style(driver)
        self._cache, self.n_clipped, self.n_knobs = {}, 0, 0

    def __getstate__(self):                       # pickled with the agent: keep only what rebuilds it
        return {'driver': self.driver}

    def __setstate__(self, st):
        self.__init__(st['driver'])

    @property
    def _crit(self):
        b = bundle()
        if not hasattr(self, '_c'):
            self._c = b.critic(TRACK, None)
            for p in self._c.parameters():
                p.requires_grad_(False)
            self._st = b.state(TRACK, self.style, None)
        return self._c, self._st

    def critic_p(self, P_ac):
        """Normalised, clipped critic p (n, 15) of AC p's (n, 15)."""
        from rlsetup.critic.knobs import normalise
        from . import problem
        out = []
        for p in np.atleast_2d(np.asarray(P_ac, float)):
            x = normalise(critic_knobs(problem.setup_of(p)))
            self.n_clipped += int(np.sum(np.abs(x) > 1.))
            self.n_knobs += x.size
            out.append(np.clip(x, -1., 1.))
        return np.array(out)

    def q1_fn(self, P_ac):
        import torch
        from . import problem
        P_ac = np.atleast_2d(np.asarray(P_ac, float))
        keys = [problem.key_of(p) for p in P_ac]
        todo = [i for i, k in enumerate(keys) if k not in self._cache]
        if todo:
            crit, st = self._crit
            x = torch.as_tensor(self.critic_p(P_ac[todo]), dtype=torch.float32)
            with torch.no_grad():
                q = crit.Q1(st.expand(len(x), st.shape[-1]), x).reshape(-1).numpy().astype(float)
            for i, v in zip(todo, q):
                self._cache[keys[i]] = float(v)
        return np.array([self._cache[k] for k in keys])

    def __call__(self, P):
        import torch
        return torch.as_tensor(self.q1_fn(P.detach().cpu().numpy()), dtype=P.dtype)

    def clipped_share(self):
        return self.n_clipped / self.n_knobs if self.n_knobs else 0.


A1_DIR = Path.home() / 'Documents/RL-SetupOptimization-Agent/runs/actor_a1/deliver_20261123_120856Z'
A1_ENV = 'DCSRL_A1_DIR'
NO_AC_KNOB = ('lsd_lock_drive', 'lsd_lock_coast')          # critic knobs the AC car cannot set


def actor_p(style=None, track=TRACK, seeds=range(5)):
    """Mean over the delivered A1 actor seeds of the normalised critic setup at (track, style); style None = median."""
    configure()
    from rlsetup.actor.bundle import ActorBundle
    d = Path(os.environ.get(A1_ENV) or A1_DIR)
    st = bundle().state(track, style, None).numpy()[None]
    return np.mean([ActorBundle.load(d / f'seed{s}.pt').act(st)[0] for s in seeds], 0)


def ac_setup_for(target_p, sweeps=6, grid=81, skip=('heave_spring_front_kNpm', 'heave_spring_rear_kNpm')):
    """The ACSetup (click grid, inside the AC bounds, ground-contact feasible) whose critic p is closest to `target_p`
    (normalised critic knobs; the LSD knobs ignored): coordinate search over the AC knobs from the AC default."""
    from rlsetup.critic.config import KNOB_ORDER
    from rlsetup.critic.knobs import normalise
    from rlsetup.ac.knobs import KNOBS
    from . import problem
    w = np.array([0. if k in NO_AC_KNOB else 1. for k in KNOB_ORDER])
    tgt = np.clip(np.asarray(target_p, float), -1., 1.)

    def err(p):
        x = np.clip(normalise(critic_knobs(problem.setup_of(p))), -1., 1.)
        return float(np.sum(w * (x - tgt) ** 2))
    p = np.array(problem.p_of(problem.default_setup()))
    best = err(p)
    for _ in range(sweeps):
        moved = False
        for i, k in enumerate(KNOBS):
            if k.name in skip:
                continue
            for v in np.linspace(-1., 1., grid):
                q = p.copy()
                q[i] = v
                q = np.array(problem.p_of(problem.setup_of(q)))
                e = err(q)
                if e < best - 1e-12 and problem.feasible(q):
                    p, best, moved = q, e, True
        if not moved:
            break
    return problem.setup_of(p), best
