"""Tracks from outside ocd_lap's racetrack database (Ibrahim, 9 Dec 2026: R6b fine-tuned on Jad's rules).

'Monza_AC': the Assetto Corsa-derived Monza of style-rl (Jad's drivers' track), data/tracks/monza_ac_geometry.csv, copied byte-identically
from style-rl data/tracks/monza_geometry.csv at ab249ac (sha256 below). Columns s_geom, x/y of the centre line and both edges, width_left,
width_right (~1.55 m spacing, 5753 m, mean width 10.29 m; ocd_lap's racetrack-database Monza: 5776 m, 9.37 m).

ocd_lap builds tracks only from its vendored database (ocd_lap.track.Track(name), also inside ocd_lap.env.OCDEnv), and ocd_first_lap is not
edited (a rule of this project). So `register()` replaces the module attribute `Track` of ocd_lap.track and ocd_lap.env at import time (as rlsetup.ac.car
registers the AC car in ocd_lap.cars.CARS) with `DispatchTrack`, a Track subclass that builds a name of CUSTOM from its CSV and every other
name exactly as before (super().__init__). A CUSTOM track is built through the same steps as ocd_lap's Track.__init__ (TUM centre-line
convention x, y, w_right, w_left for the optimiser; edges = the file's own edge points; the safe line Track.path = opt_min_curv with ocd_lap's PLANNING; the
vel profile), from the centre line resampled every RESAMPLE_EVERY-th row (~4.7 m, the database's ~5 m), with the caches under this repo's
results/tracks/<name>/ (never in ocd_first_lap). Track.reference (the TUM raceline, used only in tum_mode) = Track.path here.
"""
import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
CUSTOM = {'Monza_AC': {'csv': 'data/tracks/monza_ac_geometry.csv',
                       'sha256': 'd3313c26f948be7e6913bef69b48bd4654972085915c268a501be489447ae236',
                       'source': 'style-rl data/tracks/monza_geometry.csv @ ab249ac (Assetto Corsa-derived Monza of Jad\'s drivers)'}}
RESAMPLE_EVERY = 3
_STATE = {'registered': False}


def center_of(name):
    """(n, 4) x, y, w_right, w_left of a CUSTOM track (TUM racetrack-database convention), resampled; sha256 checked."""
    return _rows(name)[0]


def edges_of(name):
    """(left (n, 2), right (n, 2)): the file's own edge points at the same resampled rows (the off-track polygon: the file's edges, not
    edges rebuilt from spline normals, which differ by up to 0.42 m)."""
    return _rows(name)[1:]


def _rows(name):
    import csv
    import hashlib
    c = CUSTOM[name]
    path = REPO_ROOT / c['csv']
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha != c['sha256']:
        raise ValueError(f'{path}: sha256 {sha} != {c["sha256"]}')
    rows = list(csv.DictReader(open(path)))
    a = np.array([[float(r[k]) for k in ('x_center', 'y_center', 'width_right', 'width_left', 'x_left', 'y_left', 'x_right', 'y_right')]
                  for r in rows])
    if np.allclose(a[0, :2], a[-1, :2]):
        a = a[:-1]
    a = a[::RESAMPLE_EVERY]
    return a[:, :4].copy(), a[:, 4:6].copy(), a[:, 6:8].copy()


def _dispatch_class():
    import importlib.metadata
    import trajectory_planning_helpers as tph
    from shapely.geometry import Polygon
    from shapely.prepared import prep
    from ocd_lap import track as ot

    base = ot.Track if not getattr(ot.Track, '_rlsetup_dispatch', False) else ot.Track.__mro__[1]

    class DispatchTrack(base):
        _rlsetup_dispatch = True

        def __init__(self, name, vmax=12., *, results_root=None, tum_mode=False):
            if name not in CUSTOM:
                return super().__init__(name, vmax, results_root=results_root, tum_mode=tum_mode)
            if tum_mode:
                raise ValueError(f'{name}: tum_mode needs a TUM raceline, which a custom track does not have')
            if not np.isfinite(vmax) or not 0 < vmax <= 20:
                raise ValueError('Maximum speed must be finite and in (0, 20] m/s for this demo')
            self.tum_mode, self.name, self.vmax = False, name, vmax
            center = center_of(name)
            self.center_raw = center
            self.center = ot.closed_path(center[:, :2])
            self.left, self.right = edges_of(name)
            outer, inner = sorted((self.right, self.left), key=lambda p: Polygon(p).area, reverse=True)
            self.polygon = Polygon(outer, [inner])
            if not self.polygon.is_valid:
                raise ValueError(f'{name}: invalid track boundary polygon')
            self.safe = prep(self.polygon)
            root = Path(results_root) if results_root is not None else REPO_ROOT / 'results' / 'tracks'
            cache = self.cache = root / name / 'safe_line.csv'
            metadata = cache.with_suffix('.meta.json')
            inputs = {'schema': 1, 'track_sha256': CUSTOM[name]['sha256'], 'resample_every': RESAMPLE_EVERY,
                      'helpers_version': importlib.metadata.version('trajectory-planning-helpers'), 'planning': ot.PLANNING}
            if ot.cache_matches(cache, metadata, inputs):
                safe_line = np.loadtxt(cache, delimiter=',')
            else:
                _, _, A, normals = tph.calc_splines.calc_splines(self.center[:, 1:])
                alpha, _ = tph.opt_min_curv.opt_min_curv(center, normals, A, kappa_bound=ot.PLANNING['kappa_bound'],
                                                         w_veh=ot.PLANNING['width_allowance_m'])
                safe_line = tph.create_raceline.create_raceline(center[:, :2], normals, alpha,
                                                                stepsize_interp=ot.PLANNING['spacing_m'])[0]
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.savetxt(cache, safe_line, delimiter=',', header='x_m,y_m')
                metadata.write_text(json.dumps({'inputs': inputs, 'line_sha256': ot.file_hash(cache)}, indent=2))
            if safe_line.ndim != 2 or safe_line.shape[1] != 2 or len(safe_line) < 3 or not np.isfinite(safe_line).all():
                raise ValueError('Invalid safe-line geometry')
            self.path = ot.closed_path(safe_line)
            self.reference = self.path
            self.length = self.path[-1, 0]
            psi, curvature = tph.calc_head_curv_num.calc_head_curv_num(self.path[:-1, 1:], np.diff(self.path[:, 0]), True)
            self.yaw0 = float(psi[0] + np.pi / 2)
            self.curvature = curvature
            self.speed = tph.calc_vel_profile.calc_vel_profile(
                ax_max_machines=np.array([[0., .8], [50., .8]]), kappa=curvature, el_lengths=np.diff(self.path[:, 0]), closed=True,
                drag_coeff=0., m_veh=800., ggv=np.array([[0., 1., 2.], [50., 1., 2.]]), v_max=vmax)

    DispatchTrack.__name__ = DispatchTrack.__qualname__ = 'Track'
    return DispatchTrack


def register():
    """Make ocd_lap.track.Track and ocd_lap.env.Track build CUSTOM names too (idempotent). Modules that bound `Track` before this call keep
    the original class: import rlsetup (rlsetup.driving registers) before `from ocd_lap.track import Track`."""
    if _STATE['registered']:
        return
    from ocd_lap import track as ot, env as oe
    cls = _dispatch_class()
    ot.Track = cls
    oe.Track = cls
    _STATE['registered'] = True


def is_custom(name):
    return name in CUSTOM
