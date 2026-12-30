"""The search problem on the AC car at Monza: setup <-> p, feasibility, QSS laps, the start batch.

p = the 15 AC knobs normalised to [-1, 1] (rlsetup.ac.knobs.ACSetup.to_normalized; springs linear in ride frequency, the rest in AC
units). A p is turned into a setup with ACSetup.from_normalized(p, snap=True): the click grid of the game, so two p closer than
one click are the same setup (the key is the setup digest).
Feasible: inside [-1, 1] and the ground-contact gate of rlsetup.ac (dynamic ride heights >= 0 at 85 m/s).
QSS: rlsetup.ac.qss.lap_time on ocd_lap's Monza (Track.path), the car-limit lap of the critic's QSS head.
Start batch (A3 used the top 8 game setups by the C3 critic at Barcelona, which do not exist for this car): the AC default setup
+ the N_START - 1 fastest by QSS among N_SOBOL scrambled Sobol points of the box that pass the gate, distinct after snapping.
"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from .paths import configure

N_SOBOL = 256
SOBOL_SEED = 2026
N_START = 8
TRACK = 'Monza'
_TRACK = {}


def _init():
    configure()
    from .backend import install_car_physics
    install_car_physics()                               # the car config's brakes, turbo and (jad_base) translator: QSS = the driven car
    from rlsetup.ac import car
    car.register(strict=True)


def setup_of(p):
    _init()
    from rlsetup.ac.knobs import ACSetup
    return ACSetup.from_normalized(np.clip(np.asarray(p, float), -1., 1.), snap=True)


def p_of(setup):
    return [float(x) for x in setup.to_normalized()]


def default_setup():
    _init()
    from rlsetup.ac.knobs import ACSetup
    return ACSetup()


def key_of(p):
    return setup_of(p).digest()


def feasible(p):
    p = np.asarray(p, float)
    if not (np.all(np.isfinite(p)) and np.all(np.abs(p) <= 1. + 1e-9)):
        return False
    from rlsetup.ac import car
    return bool(car.ground_contact(setup_of(p))['ok'])


def qss_one(p):
    """QSS lap [s] at Monza, or None when it fails."""
    _init()
    from rlsetup.ac import qss
    if TRACK not in _TRACK:
        from ocd_lap.track import Track
        _TRACK[TRACK] = Track(TRACK)
    try:
        lap = float(qss.lap_time(setup_of(p), _TRACK[TRACK])['lap_time_s'])
    except Exception:                                    # noqa: BLE001  a QSS failure is a missing row, as in A3
        return None
    return lap if np.isfinite(lap) else None


def qss_many(ps, procs=8):
    ps = [list(map(float, p)) for p in ps]
    if procs <= 1 or len(ps) < 4:
        return [qss_one(p) for p in ps]
    with ProcessPoolExecutor(procs, initializer=_init) as ex:
        return list(ex.map(qss_one, ps, chunksize=4))


def sobol_points(n=N_SOBOL, seed=SOBOL_SEED):
    from scipy.stats import qmc
    return 2. * qmc.Sobol(15, scramble=True, seed=seed).random(n) - 1.


def prepare(procs=8, n=N_SOBOL, n_start=N_START):
    """{'qss_ref_s', 'rows' [{'p', 'qss_s', 'setup_key', 'part'}], 'start' [{'p', 'setup_key', 'source', 'qss_s'}], 'n_feasible'}."""
    d = p_of(default_setup())
    pts = [list(map(float, x)) for x in sobol_points(n)]
    pts = [p_of(setup_of(p)) for p in pts]                                   # snapped onto the click grid
    feas = [p for p in pts if feasible(p)]
    laps = qss_many([d] + feas, procs)
    qss_ref = laps[0]
    if qss_ref is None:
        raise RuntimeError('QSS of the default setup failed')
    rows = [{'p': d, 'qss_s': qss_ref, 'setup_key': key_of(d), 'part': 'default'}]
    rows += [{'p': p, 'qss_s': q, 'setup_key': key_of(p), 'part': 'sobol'} for p, q in zip(feas, laps[1:])]
    start, seen = [{'p': d, 'setup_key': key_of(d), 'source': 'AC default', 'qss_s': qss_ref}], {key_of(d)}
    for r in sorted((r for r in rows[1:] if r['qss_s'] is not None), key=lambda r: r['qss_s']):
        if len(start) == n_start:
            break
        if r['setup_key'] not in seen:
            seen.add(r['setup_key'])
            start.append({'p': r['p'], 'setup_key': r['setup_key'], 'source': f"QSS rank {len(start)}", 'qss_s': r['qss_s']})
    return {'qss_ref_s': qss_ref, 'rows': rows, 'start': start, 'n_points': n, 'n_feasible': len(feas), 'track': TRACK,
            'sobol_seed': SOBOL_SEED}
