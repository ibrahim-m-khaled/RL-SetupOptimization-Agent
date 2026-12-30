"""The driver-side numbers of car v3 (what configs/car_v3.json's env block and envelope still carried over from v2), measured on v3 at the
default setup with the methods of the v2 tools, each manoeuvre started the way v3 needs (reached through the gears; v3's start is in neutral
and a low gear engaged at speed brakes the car, see scripts/qss_v3_breakdown.py):

  envelope        style-rl scripts/measure_ocd_envelope.py's quantities at 10..85 m/s: full-pedal net acceleration (drag in) over 0.4 s,
                  braking = best of pedal 0.5 / 0.7 / 0.85 / 1.0 (drag in), cornering = steady steer 0.4 / 0.7 / 1.0 of the lock with the
                  speed held by the pedals, lateral g over the last 0.4 s if side slip < 0.15 and the speed within 20 %, coasting -> kd
                  (v^2 fit), v_cap = first speed with acceleration <= 0.2 m/s2. Written in the same JSON format.
  brake_grip      tools/brake_grip.py: per speed the smallest constant pedal reaching 98 % of the best deceleration over 0.4 s; fit p0 + p1 v
  demo_brake_cap  the grip pedal at 15 m/s (v2's rule)
  tc_start/span   v2's scripted traction control scaled by the tyre: v2's numbers x (v3's peak-traction slip ratio / v2's), both from the
                  tyre curves at a rear load of 4 kN (v3: AC's SCTM through MF with the live scales; v2: its MF5.2)
  demo_throttle_boost  v3's full-pedal turbo boost, mean over 7000-11500 rpm in gears 4-8 (v2's definition), turbo built up
The road is off for the manoeuvres (open flat ground, as the v2 tools ran). Writes a JSON report and the envelope file.

    PYTHONPATH=. OCD_FIRST_LAP_DIR=... DCSRL_CAR=configs/car_v3.json python scripts/measure_v3_driver_numbers.py \
        --envelope data/envelopes/ac_sf70h_v3_default.json --report runs/ac/v3_driver_numbers.json
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT))
import qss_v3_breakdown as q  # noqa: E402
from rlsetup.ac import car as ac_car  # noqa: E402
from rlsetup.ac.knobs import ACSetup  # noqa: E402

G = 9.81
DT = q.DT_CTRL                         # 0.02 s per backend call (10 OCD steps)
SPEEDS = np.arange(10.0, 86.0, 5.0)
V_GRID = np.arange(0.0, 101.0, 1.0)


def reach(car, v):
    """In gear at v: start at 60 % of v (at most 30 m/s, at least 6), full pedal to v - 0.5, then 0.6 s held (as a driver arrives)."""
    st, integ = car.reset(min(max(0.6 * v, 6.0), 30.0)), 0.0
    for _ in range(int(60.0 / DT)):
        if st['vx'] >= v - 0.5:
            break
        st = car.step(0.0, 1.0, 0.0)
    for _ in range(int(0.6 / DT)):
        e = v - st['vx']
        integ = float(np.clip(integ + e * DT, -5., 5.))
        st = car.step(0.0, *q.pedals(e, integ))
    return st


def accel(car, v):
    st = reach(car, v)
    vs = [st['vx']]
    for _ in range(int(0.6 / DT)):
        st = car.step(0.0, 1.0, 0.0)
        vs.append(st['vx'])
    n = int(0.4 / DT)
    return (vs[-1] - vs[-1 - n]) / (n * DT)


def braking(car, v):
    best = 0.0
    for level in (0.5, 0.7, 0.85, 1.0):
        st = reach(car, v)
        vs = [st['vx']]
        for _ in range(int(0.6 / DT)):
            st = car.step(0.0, 0.0, level)
            vs.append(st['vx'])
        n = int(0.4 / DT)
        best = max(best, (vs[5] - vs[5 + n]) / (n * DT))
    return best / G


def coast(car, v):
    st = reach(car, v)
    vs = [st['vx']]
    for _ in range(int(0.6 / DT)):
        st = car.step(0.0, 0.0, 0.0)
        vs.append(st['vx'])
    n = int(0.4 / DT)
    return (vs[5] - vs[5 + n]) / (n * DT)


def corner(car, v, lock):
    best = None
    for frac in (0.4, 0.7, 1.0):
        st, integ = reach(car, v), 0.0
        tail = []
        for k in range(int(3.0 / DT)):
            e = v - st['vx']
            integ = float(np.clip(integ + e * DT, -5., 5.))
            st = car.step(frac * lock, *q.pedals(e, integ))
            tail.append(st)
        tail = tail[-int(0.4 / DT):]
        spd = [math.hypot(s['vx'], s['vy']) for s in tail]
        sp = np.mean(spd)
        slip = max(abs(s['vy']) / max(s['vx'], 1.0) for s in tail)
        ay = np.mean([abs(s['yaw_rate']) * u for s, u in zip(tail, spd)]) / G
        if abs(sp - v) < 0.2 * v and slip < 0.15:
            best = ay if best is None else max(best, ay)
    return best


def brake_grip(car):
    pedals = np.round(np.arange(0.2, 1.0001, 0.05), 3)
    rows = []
    for v in (15, 25, 35, 45, 55, 65, 75, 85):
        dec = []
        for p in pedals:
            st = reach(car, float(v))
            vs = [st['vx']]
            for _ in range(int(0.4 / 0.04)):
                st = car.step(0.0, 0.0, float(p), n=20)
                vs.append(st['vx'])
            dec.append((vs[4] - vs[-1]) / (0.04 * (len(vs) - 1 - 4)) / G)
        dec = np.array(dec)
        pg = float(pedals[np.argmax(dec >= 0.98 * dec.max())])
        rows.append((v, pg, float(dec.max()), float(dec[-1])))
        print(f'brake grip v {v} m/s: pedal {pg:.2f}, best {dec.max():.2f} g, full pedal {dec[-1]:.2f} g', flush=True)
    V = np.array([r[0] for r in rows], float); P = np.array([r[1] for r in rows])
    m = P < 0.999
    fit = np.polyfit(V[m], P[m], 1) if m.sum() >= 2 else None
    return rows, None if fit is None else (float(fit[1]), float(fit[0]))


def peak_traction_slip():
    """Slip ratio of peak traction at 4 kN: v3 (AC SCTM through MF with the live scales) and v2 (its MF5.2 coefficients)."""
    from dcsrl.car_v3 import ac_tyre_force as atf, mf52
    from dcsrl.car_v3.ac_sctm import Sctm
    from dcsrl import backend as sdb, problem
    from dcsrl.paths import SETUP_REPO
    import os
    ka = np.linspace(0.001, 0.4, 4000)
    fit = json.loads((ROOT / 'configs/car_v3_tyre_mf.json').read_text())['axles']['rear']['mf']
    t = Sctm(SETUP_REPO / 'data/F1MODELL', 'rear')
    p3 = dict(fit, **atf.scales(t, fit, 4000.0, ka, 0.0))
    k3 = float(ka[np.argmax(np.abs(mf52.fx0(p3, 4000.0, ka)))])
    w = sdb.make_knob_backend(q.TRACK_CSV, 0.2994, 0.04, setup=problem.default_setup())
    w.backend.v3_options['tyre_force'] = 'ocd'
    w.backend.v3_roads = []                                         # open flat ground
    w.reset(0, 0, 0, 30.0)
    pre = 'vehicle_dynamics_double_track.z.tire_model.rear_left.'
    p2 = {k[len(pre):]: v for k, v in w.backend.params.items() if k.startswith(pre)}
    k2 = float(ka[np.argmax(np.abs(mf52.fx0(p2, 4000.0, ka)))])
    return k3, k2


def boost(car):
    car.reset(12.0)
    b = []
    for _ in range(int(40.0 / DT)):
        st = car.step(0.0, 1.0, 0.0)
        s = car.b.v3_status()
        if 4 <= s['gear_ac'] - 1 <= 8 and 7000 <= s['engine_rpm'] <= 11500 and not s['shifting']:
            b.append(s['turbo_boost'])
        if st['vx'] > 85:
            break
    return float(np.mean(b)), len(b)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--envelope', required=True)
    ap.add_argument('--report', required=True)
    a = ap.parse_args()
    car = q.Car(ACSetup())
    car.warm_up()
    lock = ac_car.spec().steer_max_rad
    acc = np.array([accel(car, v) for v in SPEEDS])
    brk = np.array([braking(car, v) for v in SPEEDS])
    dec = np.array([coast(car, v) for v in SPEEDS])
    lat = np.array([corner(car, v, lock) or np.nan for v in SPEEDS], float)
    ok = np.isfinite(lat)
    lat = np.interp(SPEEDS, SPEEDS[ok], lat[ok])
    kd = float(np.sum(dec * SPEEDS ** 2) / np.sum(SPEEDS ** 4))
    below = np.where(acc <= 0.2)[0]
    v_cap = float(SPEEDS[below[0]]) if len(below) else 90.0
    acc_grid = np.interp(V_GRID, SPEEDS, acc)
    acc_grid[V_GRID >= v_cap] = 0.0
    env = {'v_grid': V_GRID.tolist(), 'lat_g': np.interp(V_GRID, SPEEDS, lat).round(4).tolist(),
           'brk_g': np.interp(V_GRID, SPEEDS, brk).round(4).tolist(), 'acc_ms2': acc_grid.round(3).tolist(), 'kd': kd, 'v_cap': v_cap,
           'measured_speeds': SPEEDS.tolist(),
           'measured': {'acc_ms2': acc.round(2).tolist(), 'brk_g': brk.round(3).tolist(), 'lat_g': lat.round(3).tolist(), 'coast_ms2': dec.round(2).tolist()},
           'source': 'scripts/measure_v3_driver_numbers.py on car v3 (configs/car_v3.json), default setup'}
    Path(a.envelope).parent.mkdir(parents=True, exist_ok=True)
    Path(a.envelope).write_text(json.dumps(env))
    print('speed | acc m/s2 | brk g | lat g | coast m/s2')
    for i, v in enumerate(SPEEDS):
        print(f'{v:5.0f} | {acc[i]:6.2f} | {brk[i]:5.2f} | {lat[i]:5.2f} | {dec[i]:6.2f}', flush=True)
    print(f'kd {kd:.6f}, v_cap {v_cap:.0f}', flush=True)
    rows, fit = brake_grip(car)
    k3, k2 = peak_traction_slip()
    bst, nb = boost(car)
    rep = {'envelope': a.envelope, 'kd': kd, 'v_cap': v_cap, 'brake_grip_rows': rows, 'brake_grip_fit_p0_p1': fit,
           'demo_brake_cap': rows[0][1], 'peak_traction_slip_v3': k3, 'peak_traction_slip_v2': k2,
           'tc_start': round(0.07 * k3 / k2, 4), 'tc_span': round(0.04 * k3 / k2, 4), 'demo_throttle_boost': round(bst, 3), 'boost_samples': nb}
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != 'brake_grip_rows'}, indent=1))


if __name__ == '__main__':
    main()
