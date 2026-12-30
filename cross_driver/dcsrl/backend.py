"""style-rl's `OcdLapBackend` on the AC car of `rlsetup.ac` (see the package docstring).

Why: style-rl's car preset `ac_sf70h` builds the car with `accar.ocdlap_glue.build`, which passes the whole replica as OCD
`overrides`; ocd_lap applies those AFTER its setup translation, so 23 of the 26 ocd_lap knobs have no effect there (only brake
bias, final drive and toe do). Here the OCD backend of style-rl's wrapper is replaced by rlsetup.ac's `AcSetupBackend` (replica
v2, the 15 AC knobs on their click grid, brake torque and turbo law of `AcCarConfig`), with the setup chosen per process.
style-rl's steering, pedal clipping, state dict and control step are kept. Nothing in style-rl is edited: `install()` replaces
`style_rl.drive.backend.make_backend` in this process so that the name BACKEND_NAME returns the swapped wrapper. The setup comes
from the environment variable SETUP_ENV (JSON of `ACSetup.to_dict()`; unset = the AC default setup).
"""
import json
import os
from pathlib import Path

from . import BACKEND_NAME, SETUP_ENV
from .paths import configure


def style_rl_dir():
    configure()
    return Path(os.environ['STYLE_RL_DIR'])


def _paths():
    configure()


def setup_from_env():
    """The ACSetup named by SETUP_ENV (JSON of ACSetup.to_dict()), or the AC default setup."""
    from rlsetup.ac.knobs import ACSetup
    s = os.environ.get(SETUP_ENV)
    return ACSetup.from_dict(json.loads(s)) if s else ACSetup()


def setup_env_value(setup):
    """The SETUP_ENV value for `setup` (an ACSetup)."""
    return json.dumps(setup.to_dict(), sort_keys=True)


def make_knob_backend(track_csv, steer_lock_rad=0.30, dt=0.04, setup=None, options=None):
    """style-rl's OcdLapBackend wrapper (its steering, pedal clipping, state dict and control step are kept) with the OCD backend
    replaced by rlsetup.ac's AcSetupBackend and the setup by `setup` (default: setup_from_env())."""
    _paths()
    install_car_physics()
    from rlsetup.ac import car as ac_car
    from style_rl.drive.backend import OcdLapBackend
    ac_car.register(strict=True)
    cfg = ac_car.active_config()
    w = OcdLapBackend(track_csv, steer_lock_rad, dt, car='ac_sf70h', options=dict(options or {}))   # builds Jad's car first (cheap); then swapped
    car = car_preset_config()
    cls = ac_car.backend_class(cfg.turbo)
    kw = {}
    if car.get('powertrain_v3') is not None:                     # car v3: AC's powertrain on the same chassis (dcsrl.car_v3)
        from .car_v3.backend import make_class
        cls, kw = make_class(cls), {'v3': dict(car['powertrain_v3'])}
    w.backend = cls(cfg=cfg, extra_overrides=v1_overrides(car.get('ocd_from_v1', [])), **kw)
    if kw:
        w.backend.v3_set_track(track_csv)                            # car v3: its road model is the one of this track
    w.spec = ac_car.spec()
    w.setup = setup if setup is not None else setup_from_env()
    w.setup_name = 'ac_knobs:' + w.setup.digest()
    w.car = 'ac_sf70h_knobs'
    if steer_lock_rad > w.spec.steer_max_rad + 1e-9:
        raise ValueError(f'steering lock {steer_lock_rad} rad is above the car actuator limit {w.spec.steer_max_rad} rad')
    boost = (options or {}).get('boost', 'lag')
    if boost == 'steady' and kw:
        raise ValueError("option boost=steady acts on the v2 powertrain; car v3 has AC's turbo (no steady variant)")
    if boost == 'steady':
        steady_boost(w.backend)
    elif boost != 'lag':
        raise ValueError(f"option boost must be 'lag' or 'steady', got {boost!r}")
    return w


def steady_boost(backend):
    """Turbo without lag on `backend` (an AcSetupBackend): after every reset the powertrain's boost follows its own target (the
    ctrl_turbo0 law when installed) at once. For measuring the car's limits only (Jad measured his envelope with turbo=steady:
    with the lag a cold full-pedal start reads about 30 % low)."""
    reset = backend.reset

    def reset_steady(setup, start_pose):
        state = reset(setup, start_pose)
        pt = backend.powertrain
        if pt is not None:
            pt._advance_boost = lambda rpm, dt_s: setattr(pt, 'boost', pt._boost_target(rpm))
        return state

    backend.reset = reset_steady
    return backend


CAR_ENV = 'DCSRL_CAR'
DEFAULT_CAR = 'configs/car_v2.json'
V1_GROUPS = {'aero': '.aerodynamics.', 'toe': '.suspension.toe_out_rad.', 'tyre': '.tire_model.'}


def car_config_path():
    """The car config of this process: DCSRL_CAR (a path, relative to the repo root or absolute), default configs/car_v2.json."""
    from .paths import ROOT
    p = Path(os.environ.get(CAR_ENV) or DEFAULT_CAR)
    return p if p.is_absolute() else ROOT / p


def car_preset_config():
    """The car config (configs/car_*.json): preset name, envelope, EnvConfig fields (the driver-side numbers of the car), and optionally
    the physics: `ac_config` (AcCarConfig fields: brake torque, turbo law) and `ocd_from_v1` (OCD parameter groups taken from v1,
    Jad's replica: 'aero', 'toe', 'tyre'), for the control runs on Jad's car through this pipeline."""
    return json.loads(car_config_path().read_text())


def apply_car_physics_env():
    """Put the car config's `ac_config` into RLSETUP_AC_CONFIG (read by rlsetup.ac at register(); inherited by workers). A value
    already set by the caller must agree."""
    ac = car_preset_config().get('ac_config')
    if not ac:
        return
    cur = os.environ.get('RLSETUP_AC_CONFIG')
    if cur and json.loads(cur) != ac:
        raise RuntimeError(f'RLSETUP_AC_CONFIG {cur} disagrees with the car config {car_config_path().name}: {ac}')
    os.environ['RLSETUP_AC_CONFIG'] = json.dumps(ac, sort_keys=True)


def car_preset_name():
    return car_preset_config()['preset']


def car_config_digest():
    """sha256 of the active car config (part of every job's identity: a label belongs to one car)."""
    import hashlib
    return hashlib.sha256(json.dumps(car_preset_config(), sort_keys=True).encode()).hexdigest()


def install_car_physics():
    """The car config's physics in this process: `ac_config` (brake torque, turbo law; RLSETUP_AC_CONFIG) and, with `jad_base`, the
    Jad-based knob translator (jad_base_translator). Used by the driving backend and by QSS (dcsrl.problem), so both see one car."""
    apply_car_physics_env()
    groups = tuple(car_preset_config().get('jad_base', ()))
    from rlsetup.ac import translate, car as ac_car
    current = getattr(translate.ac_overrides, '_jad_base', ())
    if current == groups:
        return
    if current:
        raise RuntimeError(f'this process already runs the Jad-based translator for {current}, not {groups}')
    wrapped = jad_base_translator(translate.ac_overrides, groups)
    translate.ac_overrides = wrapped          # merged_overrides (QSS) looks it up here
    ac_car.ac_overrides = wrapped             # AcSetupBackend.reset imported it by name


def jad_base_translator(original, groups):
    """ac_overrides on Jad's car: for every OCD key of the groups (V1_GROUPS: aero, toe, tyre), the value is Jad's (style-rl
    data/ac_sf70h/replica.json; toe absent there = OCD's 0) plus what OUR translator changes for the setup against the AC default setup:
        value(setup) = jad[k] + ours(setup)[k] - ours(AC default)[k]       (keys the knobs own)
        value        = jad[k]                                                (keys the knobs do not own, e.g. the tyres)
    At the AC default setup the car is Jad's car exactly; every knob moves it as the AC data says (all 15 stay live). The polynomial aero
    coefficients enter OCD linearly, so the aero delta is the change of our downforce and drag maps. Keys outside the groups are ours."""
    if not groups:
        return original
    bad = set(groups) - set(V1_GROUPS)
    if bad:
        raise ValueError(f'unknown jad_base groups {sorted(bad)}; known {sorted(V1_GROUPS)}')
    from rlsetup.ac.knobs import ACSetup
    from rlsetup.ac.translate import load_car
    jad = json.loads((style_rl_dir() / 'data' / 'ac_sf70h' / 'replica.json').read_text())['ocd']
    pats = [V1_GROUPS[g] for g in groups]
    default = ACSetup()

    def ac_overrides(setup, car=None, cfg=None):
        car = load_car() if car is None else car
        owned, warnings = original(setup, car, cfg)
        base, _ = original(default, car, cfg)
        out = dict(owned)
        for k in set(jad) | set(car.fixed_ocd) | set(owned):
            if not any(p in k for p in pats):
                continue
            if k in owned:
                out[k] = jad.get(k, 0.0) + owned[k] - base[k]
            elif k in jad:
                out[k] = jad[k]
        return out, warnings

    ac_overrides._jad_base = tuple(groups)
    return ac_overrides


def v1_overrides(groups):
    """OCD parameters of Jad's v1 car (style-rl data/ac_sf70h/replica.json) for the groups named (V1_GROUPS); toe = 0 (v1 sets none:
    OCD's default). Applied after the knob translation (AcSetupBackend extra_overrides)."""
    if not groups:
        return {}
    bad = set(groups) - set(V1_GROUPS)
    if bad:
        raise ValueError(f'unknown v1 groups {sorted(bad)}; known {sorted(V1_GROUPS)}')
    v1 = json.loads((style_rl_dir() / 'data' / 'ac_sf70h' / 'replica.json').read_text())['ocd']
    out = {k: v for k, v in v1.items() if any(V1_GROUPS[g] in k for g in groups if g != 'toe')}
    if 'toe' in groups:
        P = 'vehicle_dynamics_double_track.suspension.toe_out_rad.'
        out.update({P + w: 0.0 for w in ('front_left', 'front_right', 'rear_left', 'rear_right')})
    return out


def register_car_preset():
    """Add the car preset of the car config (car_preset_config) to style_rl.drive.cars.PRESETS (backend BACKEND_NAME, its envelope, its EnvConfig
    numbers on top of the base preset's). Idempotent. Returns the preset."""
    from dataclasses import replace
    from .paths import ROOT
    import style_rl.drive.cars as sc
    c = car_preset_config()
    base = sc.PRESETS[c['base_preset']]
    env = {**base.env, **{k: (tuple(v) if isinstance(v, list) else v) for k, v in c['env'].items()}}
    preset = replace(base, name=c['preset'], backend=BACKEND_NAME, envelope=str((ROOT / c['envelope']).resolve()), env=env,
                     note=c['description'])
    sc.PRESETS[c['preset']] = preset
    return preset


def install():
    """Make style-rl's `make_backend` understand BACKEND_NAME and its `--car` know the car config's preset, in this process (idempotent)."""
    _paths()
    install_car_physics()
    register_car_preset()
    import style_rl.drive.backend as sb
    if getattr(sb.make_backend, '_knobs', False):
        return
    orig = sb.make_backend

    def make_backend(name, track_csv, steer_lock_rad=0.30, dt=0.04):
        head, _, query = name.partition('?')
        if head != BACKEND_NAME:
            return orig(name, track_csv, steer_lock_rad, dt)
        options = dict(kv.split('=', 1) for kv in query.split('&') if '=' in kv)
        return make_knob_backend(track_csv, steer_lock_rad, dt, options=options)

    make_backend._knobs = True
    sb.make_backend = make_backend
