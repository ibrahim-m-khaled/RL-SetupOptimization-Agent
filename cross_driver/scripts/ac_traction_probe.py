"""Traction probe: the same full-throttle runs on Monza's main straight in the AC game and in OCD (fake_ac serves OCD physics over the AC Gym
protocol), to compare the car's traction and acceleration and correct the OCD replica where they differ.

    set OCD_FIRST_LAP_DIR=...; set DCSRL_CAR=configs/car_v2.json; PYTHONPATH=external/RL-SetupOptimization-Agent;external/style-rl
    python scripts/ac_traction_probe.py --label ac_ers1 --calibration runs/ac/pc/calibration/dcsrl_00_default.json \
        --heights runs/ac/pc/heights_real_a_v2.npz --teleport-dir <rl_teleport folder> --out runs/ac/pc/traction [--speeds 15 25 35] [--throttle 1.0]

Per run: teleport onto the reference line at --start-s with speed v0 (wheel straight), one gear-up pulse if the gearbox is in neutral (AC's
automatic gearbox stays in N after a teleport), then the scripted driver's steering only (it holds the line) with the throttle pedal fixed
at --throttle, until --end-s (before the first chicane) or --v-max; then full brake to --v-safe. No learning, no style driver, no setup change.
Every decision logs speed, longitudinal / lateral acceleration, gear, rpm, the four slip ratios, wheel speeds and loads, tyre core
temperatures and pressures, yaw rate and the commands. Output: <out>/<label>_v<v0>.json (trace + summary) and <out>/<label>_summary.json.
Summary: mean longitudinal acceleration per 10 m/s speed band, peak and mean rear slip per band, time to gain 20 m/s, tyre core
temperatures at the start and the end.
Car v3 options (all off by default; without them the run and its trace are unchanged):
  --gearbox ocd      shift with the paddles by OCD's rule (runner.OcdGearbox, the rule the drivers use in the game), in every phase; needs
                     the game's auto-shifter assist off (checked before driving). Default ac: the game's automatic gearbox, as before.
  --coast            after --v-max, pedal 0 and no brake (phase 'coast') until --end-s, then full brake: drag + engine braking + ERS coast vs
                     speed, and the axle loads at small longitudinal acceleration (downforce and its front / rear split)
  --dump-keys PATH   write every key and value of the first packet after the first teleport to PATH (which channels the game offers)
  --extra-keys       also log EXTRA_FIELDS every decision (loaded tyre radii, dynamic pressures, CoG height, pitch, roll, suspension travel,
                     local velocities, body rates, tyre loads, nd slip, slip angles, camber): the ride heights and the tyre torque arm (request 003)
  --hold-speed       cornering ladder (request 004): each --speeds value is a target speed; the car is teleported at
                     min(target, --teleport-max) at --start-s, accelerates on full pedal to the target (phase 'reach'), holds it with a
                     PI on the pedals (phase 'cruise', as ocd_lap's _speed_pedals) through the corner until --end-s, then brakes. Every
                     decision also logs the offset from the reference line (e_ref_m). A run fails when |e_ref| > --fail-offset-m or two
                     tyres are out inside --corner-s A B; after a failed run the higher speeds are skipped (the summary says which held)
  --hold-s S         when the brake phase reaches --v-safe, keep full brake and keep logging for S more seconds (phase 'hold'): the
                     standstill ride heights and loaded radii, without aero
  --demo-drive F     request 006: from the teleport to --end-s the scripted driver drives with its pedals too (phase 'demo': style-rl's
                     DemoDriver at F x the course's QSS speed, its own traction control and brake cap), then full brake to --v-safe
  --log-actions      also log the three action numbers sent every decision ('action'): what --replay plays back
  --replay FILE      request 006, fixed inputs: teleport at the file's start_s and v0, then play its actions open-loop, the action of game
                     time t - t0 being actions[int((t - t0) / dt)] (phase 'replay'; the gear rule of --gearbox stays on), then full brake
                     to --v-safe. FILE: {"start_s", "v0", "dt", "actions": [[steer, throttle, brake], ...]} (scripts/ac_replay_file.py
                     makes it from a --log-actions trace). --speeds is ignored. With "lead_fraction" and "switch_s" in FILE (request 007):
                     first the scripted driver drives as --demo-drive at lead_fraction (phase 'lead', closed loop, so the teleport's
                     start transient is gone and both simulators arrive alike), and the actions start when the car has travelled from
                     start_s to switch_s (t0 = that decision's game time)
When the packets carry wheel loads the summary also has `axle_load_bands` (added key): per 5 m/s band and phase, the mean front / rear axle
load and acceleration.
Keys starting with ocd_ (fake_ac --telemetry only: ride heights, aero forces, ERS energy) are logged too.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dcsrl.paths import configure  # noqa: E402

configure()
from dcsrl.ac import runner  # noqa: E402
from dcsrl.ac.frame import state_of_packet  # noqa: E402

FIELDS = ('timestamp_ac', 'speed', 'accelX', 'accelY', 'actualGear', 'RPM', 'tyre_slip_ratio_fl', 'tyre_slip_ratio_fr', 'tyre_slip_ratio_rl',
          'tyre_slip_ratio_rr', 'wheel_speed_fl', 'wheel_speed_fr', 'wheel_speed_rl', 'wheel_speed_rr', 'fl_wheel_load', 'fr_wheel_load',
          'rl_wheel_load', 'rr_wheel_load', 'fl_tire_temperature_core', 'fr_tire_temperature_core', 'rl_tire_temperature_core',
          'rr_tire_temperature_core', 'fl_tire_pressure', 'fr_tire_pressure', 'rl_tire_pressure', 'rr_tire_pressure', 'angular_velocity_y',
          'numberOfTyresOut', 'world_position_x', 'world_position_y', 'world_position_z', 'yaw')
EXTRA_FIELDS = ('tyre_loaded_radius', 'dynamic_pressure', 'tyres_load', 'cgHeight', 'pitch', 'roll', 'SuspensionTravel', 'local_velocity_x',
                'local_velocity_y', 'local_velocity_z', 'angular_velocity_x', 'angular_velocity_z', 'NdSlip',
                'SlipAngle_fl', 'SlipAngle_fr', 'SlipAngle_rl', 'SlipAngle_rr', 'CamberRad',
                'ride_height_front', 'ride_height_rear')                 # the last two: AC Gym with request 004's one-line addition
TEMPS = ('fl_tire_temperature_core', 'fr_tire_temperature_core', 'rl_tire_temperature_core', 'rr_tire_temperature_core')


def pedal_action(pedal, cfg):
    """Action for a pedal position (inverse of style_rl pedal_from_action)."""
    pedal = float(np.clip(pedal, 0.0, 1.0))
    if not cfg.pedal_deadzone:
        return 2.0 * pedal - 1.0
    return -1.0 if pedal <= 0.0 else pedal * (cfg.pedal_full_at + 0.5) - 0.5


def summary(rows, v0):
    t = np.array([r['timestamp_ac'] for r in rows], float)
    v = np.array([r['speed'] for r in rows], float)
    phase = [r['phase'] for r in rows]
    m = np.array([p == 'throttle' for p in phase])
    rs = np.array([max(abs(r.get('tyre_slip_ratio_rl') or 0.0), abs(r.get('tyre_slip_ratio_rr') or 0.0)) for r in rows], float)
    out = {'v0_mps': v0, 'n_throttle_decisions': int(m.sum()), 'bands': []}
    if m.sum() > 5:
        tt, vv, ss = t[m], v[m], rs[m]
        acc = np.gradient(vv, tt)
        for lo in range(0, 100, 10):
            k = (vv >= lo) & (vv < lo + 10)
            if k.sum() >= 3:
                out['bands'].append({'speed_mps': [lo, lo + 10], 'n': int(k.sum()), 'accel_mps2_mean': float(acc[k].mean()),
                                     'rear_slip_mean': float(ss[k].mean()), 'rear_slip_max': float(ss[k].max())})
        hit = np.where(vv >= vv[0] + 20.0)[0]
        out['time_to_gain_20mps_s'] = float(tt[hit[0]] - tt[0]) if len(hit) else None
        out['v_end_mps'] = float(vv[-1])
        out['rear_slip_max'] = float(ss.max())
        out['gears'] = sorted({int(r['actualGear']) for r, k in zip(rows, m) if k and r.get('actualGear') is not None})
    out['tyre_core_C_start'] = {k[:2]: rows[0].get(k) for k in TEMPS}
    out['tyre_core_C_end'] = {k[:2]: rows[-1].get(k) for k in TEMPS}
    out['off_track'] = any((r.get('numberOfTyresOut') or 0) >= 1 for r in rows)
    return out


def corner_summary(rows, a):
    """--hold-speed: inside --corner-s A B, the speed held, the largest |offset from the reference line|, tyres out, the peak lateral
    acceleration (speed x yaw rate, m/s2) and whether the run held the line."""
    lo, hi = a.corner_s
    k = [r for r in rows if r.get('station_m') is not None and (lo <= r['station_m'] <= hi if lo <= hi else (r['station_m'] >= lo or r['station_m'] <= hi))]
    if not k:
        return {'corner_samples': 0, 'held': False}
    e = max(abs(r['e_ref_m']) for r in k)
    out_ = max((r.get('numberOfTyresOut') or 0) for r in k)
    v = [r['speed'] for r in k]
    ay = [abs(r['speed'] * r['angular_velocity_y']) for r in k if r.get('angular_velocity_y') is not None]
    return {'corner_samples': len(k), 'corner_v_min_mps': float(min(v)), 'corner_v_mean_mps': float(np.mean(v)),
            'phases_in_corner': sorted({r['phase'] for r in k}), 'max_abs_e_ref_m': float(e), 'max_tyres_out': int(out_),
            'peak_vx_yaw_mps2': float(max(ay)) if ay else None, 'held': bool(e <= a.fail_offset_m and out_ < 2)}


def load_bands(rows):
    """Per phase (throttle, coast) and 5 m/s band: mean front / rear axle load [N] and dv/dt [m/s^2]; [] without wheel loads."""
    out = []
    for ph in ('throttle', 'coast'):
        rr = [r for r in rows if r['phase'] == ph and all(r.get(k) is not None for k in ('fl_wheel_load', 'fr_wheel_load', 'rl_wheel_load', 'rr_wheel_load'))]
        if len(rr) < 6:
            continue
        t = np.array([r['timestamp_ac'] for r in rr], float)
        v = np.array([r['speed'] for r in rr], float)
        acc = np.gradient(v, t)
        f = np.array([r['fl_wheel_load'] + r['fr_wheel_load'] for r in rr], float)
        b = np.array([r['rl_wheel_load'] + r['rr_wheel_load'] for r in rr], float)
        for lo in range(0, 100, 5):
            k = (v >= lo) & (v < lo + 5)
            if k.sum() >= 3:
                out.append({'phase': ph, 'speed_mps': [lo, lo + 5], 'n': int(k.sum()), 'accel_mps2_mean': float(acc[k].mean()),
                            'front_axle_N': float(f[k].mean()), 'rear_axle_N': float(b[k].mean())})
    return out


def one_run(inp, s, demo, a, v0, gearbox=None):
    v_target = v0
    if a.hold_speed:
        v0 = min(v0, a.teleport_max)
    c = inp.bundle.course
    s0 = a.start_s % c.L
    z = inp.heights.at(s0, c.ds)
    if z is None:
        raise SystemExit(f'no road height at station {s0:.0f} m (run the survey first)')
    target = inp.frame.to_ac(c.ref_point(s0))
    h = inp.frame.heading_to_ac(float(c.ref_heading_at(s0)))
    rid = f'traction-{int(time.time() * 1000)}'
    s.last = None
    t_req = time.monotonic()
    inp.teleport.request(rid, target, z, (math.cos(h), math.sin(h)), v0)
    deadline = time.monotonic() + a.max_wall_s
    t_ack = time.monotonic() + 3.0
    p = s.receive(deadline)
    acked = False
    while True:
        if not acked:
            ack = inp.teleport.ack(rid)
            if ack is not None:
                if not ack[0]:
                    raise SystemExit(f'teleport refused: {ack[1]}')
                acked = True
        # arrived: within 3 m of the target plus the distance driven since the request (the ack is read up to a few packets late)
        if acked and math.dist((p['world_position_x'], p['world_position_y']), target) <= 3.0 + v0 * (time.monotonic() - t_req):
            break
        if time.monotonic() > t_ack + (2.0 if acked else 0.0):
            raise SystemExit('the car did not arrive at the teleport target' if acked else 'no teleport acknowledgement (is rl_teleport open?)')
        s.send(runner.HOLD)
        s.last = None
        p = s.receive(deadline)
    if a.dump_keys and not getattr(a, '_dumped', False):
        Path(a.dump_keys).parent.mkdir(parents=True, exist_ok=True)
        Path(a.dump_keys).write_text(json.dumps({'keys': sorted(p), 'packet': p}, indent=1, default=str))
        a._dumped = True
    demo.reset()
    rows, n, travelled, prev = [], 0, 0.0, None
    lead = bool(a.replay and a._replay.get('switch_s') is not None)
    phase = 'reach' if a.hold_speed else ('demo' if a.demo_drive else (('lead' if lead else 'replay') if a.replay else 'throttle'))
    switch_dist = (float(a._replay['switch_s']) - s0) % c.L if lead else 0.0
    hold_until = None
    t0 = float(p['timestamp_ac'])
    integ = 0.0
    end_dist = (a.end_s - s0) % c.L
    while True:
        po, _ = runner._ocd(inp, p)
        st = state_of_packet(po)
        q = c.match_centre(st['x'], st['y'])
        if prev is not None:
            travelled += (q['progress_m'] - prev + c.L / 2) % c.L - c.L / 2
        prev = q['progress_m']
        v = float(p.get('speed', 0.0))
        if phase == 'reach' and v >= v_target - 0.3:
            phase = 'cruise'
        if phase in ('reach', 'cruise') and travelled >= end_dist:
            phase = 'brake'
        if phase == 'throttle' and (travelled >= end_dist or v >= a.v_max):
            phase = 'coast' if a.coast and travelled < end_dist else 'brake'
        if phase == 'coast' and travelled >= end_dist:
            phase = 'brake'
        if phase == 'demo' and travelled >= end_dist:
            phase = 'brake'
        if phase == 'lead' and travelled >= switch_dist:
            phase, t0 = 'replay', float(p['timestamp_ac'])
        k_replay = int((float(p['timestamp_ac']) - t0) / a._replay['dt'] + 1e-9) if a.replay else 0
        if phase == 'replay' and k_replay >= len(a._replay['actions']):
            phase = 'brake'
        if phase == 'brake' and v <= a.v_safe:
            if a.hold_s <= 0.0:
                break
            phase, hold_until = 'hold', float(p['timestamp_ac']) + a.hold_s   # game time (fake_ac runs faster than the wall clock)
        if phase == 'hold' and float(p['timestamp_ac']) >= hold_until:
            break
        if phase in ('demo', 'lead'):
            frac = a.demo_drive if phase == 'demo' else float(a._replay['lead_fraction'])
            act = [float(x) for x in demo.act(st, q['progress_m'], demo.lap_target(q['progress_m'], frac, v))]
            steer = act[0]
        elif phase == 'replay':
            act = [float(x) for x in a._replay['actions'][k_replay]]
            steer = act[0]
        else:
            steer = float(demo.act(st, q['progress_m'], v)[0])
        if phase in ('demo', 'lead', 'replay'):
            pass
        elif phase == 'reach':
            act = [steer, pedal_action(1.0, inp.cfg), -1.0]
        elif phase == 'cruise':                                          # PI on speed (ocd_lap.manoeuvres._speed_pedals)
            err = v_target - v
            integ = float(np.clip(integ + err * 0.04, -5., 5.))
            u = .4 * err + .2 * integ
            th, br = min(1., max(0., u)), min(1., max(0., -u))
            act = [steer, pedal_action(th, inp.cfg) if th > 0 else -1.0, pedal_action(br, inp.cfg) if br > 0 else -1.0]
        elif phase == 'throttle':
            act = [steer, pedal_action(a.throttle, inp.cfg), -1.0]
        elif phase == 'coast':
            act = [steer, pedal_action(0.0, inp.cfg), -1.0]           # pedal 0, brake released
        else:
            act = [steer, -1.0, pedal_action(1.0, inp.cfg)]
        cmd = s.command(act)
        shift = None
        if gearbox is not None:                                         # OCD's rule with the paddles (as the runner's StyleSession.send)
            shift = gearbox.decide(p)
            if shift:
                cmd.update(enable_gear_shift=True, shift_up=shift == 'up', shift_down=shift == 'down')
        elif phase in ('throttle', 'reach') and (p.get('actualGear') or 2) < 2 and n < 75 and n % 25 in (0, 1, 2):
            cmd.update(enable_gear_shift=True, shift_up=True)          # AC's automatic gearbox stays in N after a teleport
        s.sock.send(json.dumps(cmd, allow_nan=False).encode())
        row = {k: p.get(k) for k in FIELDS + (EXTRA_FIELDS if a.extra_keys else ())}
        row.update({k: v for k, v in p.items() if k.startswith('ocd_')})
        if a.hold_speed:
            row.update(e_ref_m=float(c.match_ref(st['x'], st['y'])[1]), lateral_m=q['lateral_m'], target_mps=v_target)
        if gearbox is not None:
            row['shift'] = shift
        if a.log_actions or a.replay:
            row['action'] = [float(x) for x in act]
        row.update(phase=phase, station_m=q['progress_m'], travelled_m=travelled, steer_action=steer, throttle_pedal=a.throttle if phase == 'throttle' else 0.0,
                   brake_pedal=1.0 if phase in ('brake', 'hold') else 0.0)
        rows.append(row)
        p = s.receive(deadline)
        n += 1
        if n > 25 * 120:
            raise SystemExit('probe run too long')
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--label', required=True, help='e.g. ac_ers1_cold, ac_ers0_warm, ocd')
    ap.add_argument('--bundle', default='runs/ac/bundles/real_a_v2/bundle', help='only its course, frame contract and scripted steering are used')
    ap.add_argument('--frame', default='runs/ac/pc/align/frame.json')
    ap.add_argument('--calibration', required=True)
    ap.add_argument('--heights', required=True)
    ap.add_argument('--teleport-dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--setup-id', default='dcsrl_00_default')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=2345)
    ap.add_argument('--management-port', type=int, default=2347)
    ap.add_argument('--speeds', type=float, nargs='+', default=[15.0, 25.0, 35.0])
    ap.add_argument('--throttle', type=float, default=1.0)
    ap.add_argument('--start-s', type=float, default=5550.0, help='station on the main straight (after Parabolica)')
    ap.add_argument('--end-s', type=float, default=650.0, help='stop accelerating here (the first chicane brakes at about 800 m)')
    ap.add_argument('--v-max', type=float, default=85.0)
    ap.add_argument('--v-safe', type=float, default=20.0)
    ap.add_argument('--max-wall-s', type=float, default=120.0)
    ap.add_argument('--max-dt', type=float, default=0.08)
    ap.add_argument('--gearbox', choices=('ac', 'ocd'), default='ac',
                    help="ac: the game's automatic gearbox (as before); ocd: OCD's shift rule with the paddles (auto-shifter assist off)")
    ap.add_argument('--coast', action='store_true', help='car v3: after --v-max coast (pedal 0, no brake) until --end-s, then brake')
    ap.add_argument('--dump-keys', default=None, help='car v3: write all keys and values of the first packet after the first teleport here')
    ap.add_argument('--extra-keys', action='store_true', help='car v3: also log EXTRA_FIELDS (ride heights, loaded tyre radii) every decision')
    ap.add_argument('--hold-speed', action='store_true', help='car v3, request 004: cornering ladder (see the module docstring)')
    ap.add_argument('--teleport-max', type=float, default=30.0, help='--hold-speed: teleport at min(target, this) m/s')
    ap.add_argument('--corner-s', type=float, nargs=2, default=None, help='--hold-speed: station range of the corner (m)')
    ap.add_argument('--fail-offset-m', type=float, default=3.0, help='--hold-speed: |offset from the reference line| that fails a run')
    ap.add_argument('--demo-drive', type=float, default=None, help='request 006: the scripted driver drives with pedals at this x QSS speed')
    ap.add_argument('--log-actions', action='store_true', help='request 006: log the three action numbers sent every decision')
    ap.add_argument('--replay', default=None, help='request 006: play this action file open-loop from its start (see the module docstring)')
    ap.add_argument('--hold-s', type=float, default=0.0, help='car v3: after the brake phase reaches --v-safe, hold the brake and log S s more')
    a = ap.parse_args()
    if a.hold_speed and (a.corner_s is None or a.coast):
        raise SystemExit('--hold-speed needs --corner-s and no --coast')
    if not 0.0 <= a.hold_s <= 30.0:
        raise SystemExit('--hold-s must be in [0, 30]')
    if sum(bool(x) for x in (a.hold_speed, a.coast, a.demo_drive, a.replay)) > 1:
        raise SystemExit('--hold-speed, --coast, --demo-drive and --replay exclude each other')
    a._replay = None
    if a.replay:
        a._replay = json.loads(Path(a.replay).read_text())
        if not (a._replay['dt'] > 0 and len(a._replay['actions']) > 0):
            raise SystemExit(f'{a.replay}: no actions')
        a.start_s, a.speeds = float(a._replay['start_s']), [float(a._replay['v0'])]
    if a.demo_drive is not None and not 0.3 <= a.demo_drive <= 1.0:
        raise SystemExit('--demo-drive must be in [0.3, 1]')
    inp = runner.Inputs(a, need_teleport=True)
    Session = runner.make_session_class(inp.driving)
    demo = inp.bundle.demo()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.gearbox == 'ocd':
        _, pre = runner.preflight(a.host, a.management_port, gearbox='ocd', expect_track=inp.bundle.info['course']['name'])
        if not pre['checks']['auto_shifter']['ok']:
            raise SystemExit(f"--gearbox ocd needs the game's auto-shifter assist off (autoShifterOn = {pre['checks']['auto_shifter']['value']})")
    allsum = {'label': a.label, 'setup_id': a.setup_id, 'throttle': a.throttle, 'start_s': a.start_s, 'end_s': a.end_s, 'runs': []}
    if a.coast:
        allsum.update(coast=True, v_max=a.v_max)
    if a.gearbox != 'ac':
        allsum['gearbox'] = a.gearbox
    if a.hold_speed:
        allsum.update(hold_speed=True, corner_s=a.corner_s, fail_offset_m=a.fail_offset_m, teleport_max=a.teleport_max)
    if a.demo_drive or a.replay:
        allsum.update(demo_drive=a.demo_drive, replay=a.replay, replay_source=(a._replay or {}).get('source'))
    if a.extra_keys or a.hold_s:
        allsum.update(extra_keys=a.extra_keys, hold_s=a.hold_s)
    with Session(inp.collect_config(a), inp.steering, inp.cfg) as s:
        for v0 in a.speeds:
            rows = one_run(inp, s, demo, a, v0, gearbox=runner.OcdGearbox() if a.gearbox == 'ocd' else None)
            sm = summary(rows, v0)
            lb = load_bands(rows)
            if lb:
                sm['axle_load_bands'] = lb
            if a.coast:
                sm['coast_decisions'] = sum(r['phase'] == 'coast' for r in rows)
            if a.hold_speed:
                sm['target_mps'] = v0
                sm.update(corner_summary(rows, a))
            (out / f'{a.label}_v{v0:g}.json').write_text(json.dumps({'summary': sm, 'trace': rows}, default=float))
            allsum['runs'].append(sm)
            print(json.dumps(sm, default=float), flush=True)
            if a.hold_speed and not sm['held']:
                allsum['ladder_stopped_after_mps'] = v0                 # higher speeds would only leave the track harder
                break
    (out / f'{a.label}_summary.json').write_text(json.dumps(allsum, indent=1, default=float))


if __name__ == '__main__':
    main()
