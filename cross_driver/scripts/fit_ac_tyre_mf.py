"""Car v3 tyre: OCD's MF5.2 made to reproduce Assetto Corsa's own tyre (SCTM, tyres.ini of F1MODELL) -- matched to AC's tyre equations
(dcsrl.car_v3.ac_sctm, a port of rustyAC's sctm.rs), never to game traces.

Split of the work:
  live, per wheel and step (dcsrl.car_v3.ac_tyre_force, exact AC formulas at the wheel's load, sliding speed and slip direction):
     LMUY = AC's lateral peak friction, LMUX = longitudinal (x BRAKE_DX_MOD while braking), both / (1 + SPEED_SENSITIVITY x sliding speed)
     LKY, LKX = AC's slope at zero slip (3 / peak slip x peak force) / MF's stiffness with the fixed coefficients below
  fixed (this fit, weight 1 up to 0.2 rad / slip ratio 0.3 and 0.3 beyond, braking out to a locked wheel): MF's normalised curve shape against AC's (1 - (1 - s/peak)^3 up to the peak, then the fall to FALLOFF_LEVEL):
     PCY1, PEY1, PEY2, KY_FACTOR (lateral), PCX1, PEX1, PEX2, PEX4, KX_FACTOR (longitudinal, traction and braking), and the combined-slip weights RBX1, RBX2,
     RCX1, RBY1, RBY2, RCY1
  fixed by construction: PDY1 = PDX1 = 1, PDY2 = PDX2 = 0, PKY1 = -1, PKY2 = 2, PKY4 = 2, PKX1 = 1, PKX2 = PKX3 = 0; offsets, the
     slip-ratio side force and the camber terms 0 (AC's tyre has none at camber 0)
Writes configs/car_v3_tyre_mf.json and prints the fit errors (in units of friction coefficient, force / load).

    PYTHONPATH=. python scripts/fit_ac_tyre_mf.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dcsrl.car_v3 import ac_tyre_force as atf  # noqa: E402
from dcsrl.car_v3 import mf52  # noqa: E402
from dcsrl.car_v3.ac_sctm import Sctm  # noqa: E402
from dcsrl.paths import SETUP_REPO  # noqa: E402

F1MODELL = SETUP_REPO / 'data/F1MODELL'
LOADS = np.array([500., 1000., 1500., 2000., 3000., 4000., 5000., 6000., 7000., 8000.])


def mf_with_live_scales(p, t, fz, alpha, kappa):
    """MF forces with the per-step scale factors AC's formulas give at (fz, alpha, kappa), no speed sensitivity (the fit's AC is at zero
    sliding speed too)."""
    q = dict(p, **atf.scales(t, p, fz, kappa, slide_speed=0.0))
    return mf52.combined(q, fz, alpha, kappa)


def fit_axle(t):
    base = atf.fixed_coefficients(t.fz0)
    al = np.linspace(0.0, 0.35, 141)[1:]
    FZ, AL = np.meshgrid(LOADS, al, indexing='ij')
    _, fy_ac = t.forces(FZ, AL, 0 * AL, speed=0.0)
    zero = 0 * AL
    w_lat = np.where(AL <= 0.2, 1.0, 0.3)                                   # driving range first; beyond 0.2 rad the car is spinning

    def p_lat(x):
        return dict(base, PCY1=x[0], PEY1=x[1], PEY2=x[2], KY_FACTOR=x[3])

    def r_lat(x):
        q = dict(p_lat(x), **atf.scales(t, p_lat(x), FZ, zero, 0.0))
        return (w_lat * (np.abs(mf52.fy0(q, FZ, AL)) - fy_ac) / FZ).ravel()
    lat = least_squares(r_lat, [1.4, -0.5, 0.0, 0.8], bounds=([1.0, -10, -5, 0.3], [2.5, 1.0, 5, 1.5]))
    p = p_lat(lat.x)
    KA = np.r_[-np.linspace(0.0, 1.0, 201)[:0:-1], np.linspace(0.0, 0.6, 121)[1:]]   # braking to a locked wheel, traction to 0.6
    FX, KX = np.meshgrid(LOADS, KA, indexing='ij')
    fx_ac, _ = t.forces(FX, 0 * KX, KX, speed=0.0)
    w_lon = np.where(np.abs(KX) <= 0.3, 1.0, 0.3)

    def p_lon(x):
        return dict(p, PCX1=x[0], PEX1=x[1], PEX2=x[2], PEX4=x[3], KX_FACTOR=x[4])

    def r_lon(x):
        q = p_lon(x)
        q = dict(q, **atf.scales(t, q, FX, KX, 0.0))
        return (w_lon * (np.abs(mf52.fx0(q, FX, KX)) - np.abs(fx_ac)) / FX).ravel()
    lon = least_squares(r_lon, [1.4, -0.5, 0.0, 0.0, 0.8], bounds=([1.0, -10, -5, -0.99, 0.3], [2.5, 1.0, 5, 0.99, 1.5]))
    p = p_lon(lon.x)
    alc = np.linspace(0.0, 0.25, 26)[1:]
    kac = np.r_[-np.linspace(0.0, 0.3, 13)[:0:-1], np.linspace(0.0, 0.3, 13)]
    LC, AC_, KC = np.meshgrid(np.array([1500., 3000., 5000., 7000.]), alc, kac, indexing='ij')
    fxc, fyc = t.forces(LC, AC_, KC, speed=0.0)

    def p_comb(x):
        return dict(p, RBX1=x[0], RBX2=x[1], RCX1=x[2], RBY1=x[3], RBY2=x[4], RCY1=x[5])

    def r_comb(x):
        fx, fy = mf_with_live_scales(p_comb(x), t, LC, AC_, KC)
        return np.r_[((np.abs(fx) - np.abs(fxc)) / LC).ravel(), ((np.abs(fy) - np.abs(fyc)) / LC).ravel()]
    best = None
    for x0 in ([12.0, 10.0, 1.0, 10.0, 10.0, 1.0], [30.0, 0.0, 1.0, 30.0, 0.0, 1.0], [5.0, 20.0, 1.2, 5.0, 20.0, 1.2]):
        r = least_squares(r_comb, x0, bounds=([0.1, 0.0, 0.5, 0.1, 0.0, 0.5], [200, 200, 2.0, 200, 200, 2.0]))
        if best is None or r.cost < best.cost:
            best = r
    p = p_comb(best.x)
    rms = lambda r: float(np.sqrt(np.mean(r ** 2)))
    err = {'lateral_rms_mu': rms(r_lat(lat.x)), 'lateral_max_mu': float(np.max(np.abs(r_lat(lat.x)))),
           'longitudinal_rms_mu': rms(r_lon(lon.x)), 'longitudinal_max_mu': float(np.max(np.abs(r_lon(lon.x)))),
           'combined_rms_mu': rms(r_comb(best.x)), 'combined_max_mu': float(np.max(np.abs(r_comb(best.x))))}
    return p, err


def main():
    out = {'source': 'scripts/fit_ac_tyre_mf.py: MF5.2 shape matched to AC SCTM (tyres.ini compound COMPOUND_DEFAULT); peak and stiffness '
                     'set live from AC formulas (dcsrl/car_v3/ac_tyre_force.py)', 'axles': {}}
    for axle in ('front', 'rear'):
        t = Sctm(F1MODELL, axle)
        p, err = fit_axle(t)
        out['axles'][axle] = {'mf': p, 'fit_error': err}
        print(axle, ' '.join(f'{k} {v:.4f}' for k, v in err.items()), flush=True)
        for fz in (1500., 3500., 5500., 7500.):
            al = np.linspace(0, 0.35, 3501)
            _, fa = t.forces(fz, al, 0 * al, speed=0.0)
            _, fm = mf_with_live_scales(p, t, fz, al, 0 * al)
            fm = np.abs(fm)
            ka = np.linspace(-0.6, 0.6, 2401)
            xa, _ = t.forces(fz, 0 * ka, ka, speed=0.0)
            xm, _ = mf_with_live_scales(p, t, fz, 0 * ka, ka)
            xa, xm = np.abs(xa), np.abs(xm)
            print(f'   Fz {fz:.0f}: lateral peak AC {fa.max() / fz:.3f} at {np.degrees(al[fa.argmax()]):.2f} deg, MF {fm.max() / fz:.3f} at '
                  f'{np.degrees(al[fm.argmax()]):.2f} deg; at 0.35 rad {fa[-1] / fz:.3f} / {fm[-1] / fz:.3f} | long. traction peak '
                  f'{xa[ka > 0].max() / fz:.3f} / {xm[ka > 0].max() / fz:.3f}, braking {xa[ka < 0].max() / fz:.3f} / {xm[ka < 0].max() / fz:.3f}, '
                  f'locked {xa[0] / fz:.3f} / {xm[0] / fz:.3f}')
    (ROOT / 'configs/car_v3_tyre_mf.json').write_text(json.dumps(out, indent=1) + '\n')


if __name__ == '__main__':
    main()
