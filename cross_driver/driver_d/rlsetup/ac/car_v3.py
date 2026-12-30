"""Car v3 (driver-conditioned-setup-rl, branch car-v3, FINAL commit V3_COMMIT) as the backend of this repo's driving env (Ibrahim, 10 Dec 2026:
R6b on car v3 on Jad's rules).

Car v3 = rlsetup.ac's AcSetupBackend (replica v2 chassis, tyres, setup translation, brakes; this repo's rlsetup.ac, identical to the copy pinned
in driver-conditioned-setup-rl apart from provenance paths) with AC's powertrain (ERS mode 1), aero, tyre force / wheel law, Monza's road,
steering, roll centres and diff lock (dcsrl/car_v3, docs/CAR_V3.md there). The backend is built exactly as driver-conditioned-setup-rl's
dcsrl.backend.make_knob_backend builds it for Jad's drivers: make_class(backend_class(cfg.turbo))(cfg=active_config(), extra_overrides={},
v3=configs/car_v3.json powertrain_v3), then v3_set_track(<the track's centre-line csv>).

The code is taken from a fixed copy of V3_COMMIT (RLSETUP_CAR_V3_DIR, default car_v3_e75ea260/ next to rlsetup/; public release: the
files of that commit, checked by sha256 in `check()` instead of the original detached git worktree, which refused another commit or local
changes).

One adaptation: this env steps the backend one 2 ms physics step per call (CONTROL_STEPS x action_repeat calls per decision), Jad's env once
per 40 ms decision with steps=20. v3's shift rule (paddles 'rule') decides once per step() call and holds the press for that call, as the game's
25 Hz commands do; here the decision is taken on the first call of each decision and held for the decision's other calls
(`steps_per_decision`), so the gears change as in Jad's env and the game.
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

V3_COMMIT = 'e75ea2608fec6bb7054d8dd49d1158699465e366'
V3_DIR_DEFAULT = Path(__file__).resolve().parents[2] / 'car_v3_e75ea260'
V3_FILES = ('configs/car_v3.json', 'configs/car_v3_tyre_mf.json', 'configs/road_monza_v3.npz', 'configs/road_barcelona_v3.npz')
V3_SHA256 = {
    "configs/car_v3.json": "d2d2b0b602f78d5028fc0cc68004451b07224eeb1a5efc6c2e7b6a2eeee2597f",
    "configs/car_v3_tyre_mf.json": "7ff9856aaba1a47cc0f58564a54b5e3230e3a8492848dddd1aba71fbafd726d4",
    "configs/road_monza_v3.npz": "c856ef14a9df9f48e0efa2a8015c506d2f3e90a54c6aa952177ec999cc440d63",
    "configs/road_barcelona_v3.npz": "e0f95a6f4c9dbd44baf0c8bee42ca40fe94c3a2a79e8a0d9e130a4f3db23e32f",
    "dcsrl/__init__.py": "a3945e72c1a672d73ab04333804eed3bc96199107ad4c94b93b9e1b27405c136",
    "dcsrl/car_v3/__init__.py": "85f164d6bbcc1782fba2904157a1213299c9c7abbbcd097e572a5d149286a2bb",
    "dcsrl/car_v3/ac_aero.py": "3a41bd1c72b2371e8e6649542225373e43e7dd0437d9e006edf3336c7251f5d3",
    "dcsrl/car_v3/ac_powertrain.py": "eb74da2ed0059dbbad976d27d056a2220134a06d49a0dbb8c86fb7a401cb0327",
    "dcsrl/car_v3/ac_sctm.py": "8fb9eff090815a3f511295552805362a85c45206747176098b02a1bb1c03867b",
    "dcsrl/car_v3/ac_tyre.py": "0668a3af721251685ec462b907fd756ff82e43015fd4a5f154a9a4ace9fc2971",
    "dcsrl/car_v3/ac_tyre_force.py": "eabe0a8af4fd81fc28c2fc09b312453f11f3f20a0241a5252a1814167c811429",
    "dcsrl/car_v3/backend.py": "344b5590f2506683788dc3a4c829a296b28b90a6a0a047d7bf543599bab6d531",
    "dcsrl/car_v3/mf52.py": "3b3634491e1c95812063bd7f5d144c8757d280831878dfeb5b2b858f5138efc5",
    "dcsrl/car_v3/road.py": "b8591a561fac1024926afd27e12d464a48a022decddae766456003673ee35603"
}
_CHECKED = {}


def v3_dir():
    return Path(os.environ.get('RLSETUP_CAR_V3_DIR', V3_DIR_DEFAULT))


def check():
    """The fixed copy of V3_COMMIT: every file has the sha256 of that commit (once per process). Returns its provenance."""
    d = v3_dir()
    if str(d) in _CHECKED:
        return _CHECKED[str(d)]
    bad = [f for f, h in V3_SHA256.items() if not (d / f).is_file() or hashlib.sha256((d / f).read_bytes()).hexdigest() != h]
    if bad:
        raise RuntimeError(f'car v3 copy {d} differs from commit {V3_COMMIT} in: {bad}')
    prov = {'dir': str(d), 'commit': V3_COMMIT,
            'files_sha256': {f: hashlib.sha256((d / f).read_bytes()).hexdigest() for f in V3_FILES}}
    _CHECKED[str(d)] = prov
    return prov


def powertrain_options():
    return dict(json.loads((v3_dir() / 'configs' / 'car_v3.json').read_text())['powertrain_v3'])


def track_csv(track_name):
    """The centre-line csv v3's road is matched on (x_center, y_center columns): only the custom tracks of rlsetup/tracks.py qualify."""
    from .. import tracks
    if track_name not in tracks.CUSTOM:
        raise ValueError(f'car v3 needs a track whose road file it has (Monza_AC = Jad\'s AC-derived Monza); got {track_name!r}')
    return str(tracks.REPO_ROOT / tracks.CUSTOM[track_name]['csv'])


def make_v3_backend(track_name, steps_per_decision, max_brake_torque_Nm=None):
    check()
    d = str(v3_dir())
    if d not in sys.path:
        sys.path.append(d)                         # appended: this repo's rlsetup stays the one imported
    from dcsrl.car_v3.backend import make_class
    from . import car as ac_car
    ac_car.register(strict=True)
    cfg = ac_car.active_config()
    if max_brake_torque_Nm is not None and abs(max_brake_torque_Nm - cfg.brake_torque_total_Nm) > 1e-6:
        raise ValueError(f'car v3 uses the AC car config brake torque {cfg.brake_torque_total_Nm} N m, the env asks {max_brake_torque_Nm}')
    V3 = make_class(ac_car.backend_class(cfg.turbo))

    class RlsetupCarV3(V3):
        """v3's backend with its shift decision held for each env decision (module docstring)."""

        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.v3_steps_per_decision = int(steps_per_decision)
            self._v3_calls, self._v3_held = 0, (False, False)

        def reset(self, setup, start_pose):
            self._v3_calls, self._v3_held = 0, (False, False)
            return super().reset(setup, start_pose)

        def _paddles(self):
            if self._v3_calls % self.v3_steps_per_decision == 0:
                self._v3_held = super()._paddles()
            self._v3_calls += 1
            return self._v3_held

    b = RlsetupCarV3(cfg=cfg, extra_overrides={}, v3=powertrain_options())
    b.v3_set_track(track_csv(track_name))
    if b.v3_track_road is None:
        raise RuntimeError(f'car v3: no road file matches {track_name}')
    return b


def provenance():
    p = dict(check())
    p['powertrain_v3'] = powertrain_options()
    return p
