"""An Assetto Corsa stand-in for testing runner.py end to end on the Mac: AC Gym's protocol on top of OCD physics (the v2 car with live knobs).

    UDP ego server (default 2345)   'connect' -> 'identified', then one telemetry packet (JSON) per control received: the control is applied for
                                    one decision (0.04 s) and the next packet is sent (lockstep); after 0.2 s without a control the last one is held
                                    and a packet is sent anyway (the game keeps running). 'disconnect' ends the client.
    TCP management (default 2347)   get_config (Python literal) / get_static_info / get_track_info (JSON), as AC Gym answers.
    teleport folder                 request.txt '<id> X Y Z dX dY dZ speed' (AC world, Y up) -> the car is placed there at that speed, ack.txt '<id> ok'.

The 'game world' is the OCD frame moved by an arbitrary rigid transform (test_frame), so the runner's frame mapping is exercised too.
Steering: vJoy command c -> road-wheel angle c x lock_rad (the synthetic calibration written by write_calibration says exactly that).
Off track: numberOfTyresOut = 1 when a wheel is outside the course edges (DrivingEnv's rule). Gear always 3, road height 0.
With telemetry=True (--telemetry; car v3 comparison with the traction probe) each packet also carries what the probe logs in the game: the four
wheel loads (OCD vertical tyre force, N), the front slip ratios (OCD's state kappa_tire_FL / FR: the binding exposes the output slip of the rear
wheels only; on the rear wheels kappa is within 2.5e-4 of that output under steady throttle and 5.1e-4 at pedal changes, 7 Dec), the real gear in AC's numbering
(actualGear 2 = 1st), the engine rpm, the rear wheel speeds (OCD's rear-axle speed, rad/s), plus OCD-only keys prefixed ocd_ (ride heights,
aero forces, pitch, ERS energy). Before the first physics step after a reset or teleport OCD's signals are not computed yet: those keys are None then (never zeros). Default off: packets unchanged.
--setup-json runs an ACSetup (JSON of ACSetup.to_dict()) instead of the default setup.
"""
import json
import math
import socket
import socketserver
import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .frame import WHEELS, Frame, packet_of_state, wrap

TEST_FRAME = Frame(theta_rad=0.7, tx_m=153.0, ty_m=-41.0)      # AC -> OCD of the stand-in world
CAR, TRACK, LAYOUT = 'ks_ferrari_sf70h', 'monza', ''


def packet_to_ac(frame, p):
    """Inverse of Frame.packet_to_ocd."""
    out = dict(p)
    xy = frame.to_ac([p['world_position_x'], p['world_position_y']])
    out['world_position_x'], out['world_position_y'] = float(xy[0]), float(xy[1])
    c, s = math.cos(-frame.theta_rad), math.sin(-frame.theta_rad)
    vz, vx = p['velocity_z'], p['velocity_x']
    out['velocity_z'], out['velocity_x'] = c * vz - s * vx, s * vz + c * vx
    out['yaw'] = wrap(p['yaw'] - frame.theta_rad)
    for w in WHEELS:
        a = math.atan2(p[f'tyreContactHeading_{w}_x'], p[f'tyreContactHeading_{w}_z']) - frame.theta_rad
        out[f'tyreContactHeading_{w}_x'], out[f'tyreContactHeading_{w}_z'] = math.sin(a), math.cos(a)
    return out


def write_calibration(path, setup_id, lock_rad=0.40, n=41):
    a = np.linspace(-lock_rad, lock_rad, n)
    Path(path).write_text(json.dumps({'schema_version': 1, 'validated': True, 'angle_rad': a.tolist(), 'command': (a / lock_rad).tolist(),
                                      'baseline_angle_rad': 0.0, 'car_name': CAR, 'track_name': TRACK, 'track_configuration': LAYOUT,
                                      'setup_id': setup_id, 'sampling_hz': 25, 'note': 'synthetic (fake_ac)'}))


class FakeAC:
    def __init__(self, bundle_path, teleport_dir, setup=None, frame=TEST_FRAME, ego_port=2345, mgmt_port=2347, lock_rad=0.40,
                 start_station=100.0, start_speed=20.0, idle_s=0.2, telemetry=False, auto_shifter=1):
        from ..paths import configure
        configure()
        from .. import backend as sdb, problem
        from .runtime import Bundle
        from style_rl.drive import randomize
        sdb.install()
        self.b = Bundle(bundle_path)
        cfg = self.b.cfg
        self.cfg, self.frame, self.lock, self.idle_s = cfg, frame, float(lock_rad), float(idle_s)
        self.telemetry = bool(telemetry)
        self.auto_shifter = int(auto_shifter)     # what get_static_info reports (the fake ignores the harness's paddles)
        self.stepped = False                     # a physics step since the last reset / teleport (OCD's signals are valid only then)
        self.tdir = Path(teleport_dir)
        self.w = sdb.make_knob_backend(str(self.b.course.track_csv), cfg.steer_lock_rad, cfg.dt_s, setup=setup or problem.default_setup())
        # car v3 shifts with the harness's rule (runner.OcdGearbox) on its own simulation clock ('rule'), not with the harness's paddles:
        # the harness times its 0.1 s minimum between shifts with the wall clock, right in the game (25 Hz real time) but not here, where
        # the fake runs many times faster than real time (7 Dec: about 1.6 s of simulated time between shifts, the car on the limiter)
        self.v3 = hasattr(self.w.backend, 'set_paddles')
        self.w.set_randomization(randomize.sample(replace(cfg.randomize, enabled=False), np.random.default_rng(0)))
        c = self.b.course
        x, y = c.ref_point(start_station)
        self.state = self.w.reset(float(x), float(y), float(c.ref_heading_at(start_station)), float(start_speed))
        self.clock, self.steps, self.last_cmd = 0.0, 0, (0.0, 0.0, 0.0)
        self.last_teleport = None
        self.ego_port, self.mgmt_port = ego_port, mgmt_port
        self.stop = threading.Event()
        self.log = []

    # --- world ---------------------------------------------------------------------------------------
    def packet(self):
        c, cfg, st = self.b.course, self.cfg, self.state
        inside = c.wheels_inside(st['x'], st['y'], st['yaw'], cfg.wheel_half_base_m, cfg.wheel_half_track_m, 0.0)
        p = packet_of_state({**st, 'time_s': self.clock}, steps=self.steps, tyres_out=0 if inside else 1)
        p = packet_to_ac(self.frame, p)
        p['actualGear'] = 3
        p['packetId'] = self.steps
        if self.telemetry:
            p.update(self.telemetry_fields())
        return p

    def telemetry_fields(self):
        """The game-side keys the traction probe logs (AC Gym names, AC units: N, rpm) from OCD's own signals, plus ocd_* extras."""
        bk = self.w.backend
        keys = [f'{w.lower()}_wheel_load' for w in WHEELS] + ['tyre_slip_ratio_fl', 'tyre_slip_ratio_fr', 'RPM', 'ocd_ride_height_front_m',
                'ocd_ride_height_rear_m', 'ocd_aero_Fz_N', 'ocd_aero_Fx_N', 'ocd_pitch_rad', 'ocd_ers_energy_J']
        if not self.stepped:
            return {**dict.fromkeys(keys + ['wheel_speed_rl', 'wheel_speed_rr']), 'actualGear': int(bk.gear) + 1}
        t = bk.get_telemetry()
        out = {f'{w.lower()}_wheel_load': float(t[f'Fz_{w}_N']) for w in WHEELS}
        out['tyre_slip_ratio_fl'], out['tyre_slip_ratio_fr'] = float(t['kappa_FL']), float(t['kappa_FR'])
        out['actualGear'] = int(bk.gear) + 1           # AC numbering: 0 = R, 1 = N, 2 = 1st (OCD's gear: 1 = 1st)
        out['wheel_speed_rl'] = out['wheel_speed_rr'] = float(t['omega_rear_axle_radps'])   # rad/s as AC; OCD's rear-axle speed for both
        out['RPM'] = float(bk.engine_rpm()) if self.v3 else float(bk.powertrain.rpm(float(t['omega_rear_axle_radps'])))
        if self.v3:
            out.update({f'ocd_v3_{k}': v for k, v in bk.v3_status().items()})
            d = float(bk.car.signals(['drivetrain/x_vec/omega_diff_rear_radps'])[0])     # OCD: rear left = axle + diff, right = axle - diff
            out['wheel_speed_rl'], out['wheel_speed_rr'] = out['wheel_speed_rl'] + d, out['wheel_speed_rr'] - d
            x = 'vehicle_dynamics/x_vec/'                                # OCD's own body velocities and tyre slip angles (comparison only)
            sig = bk.car.signals([x + 'v_x_mps', x + 'v_y_mps', x + 'psi_dot_radps'] + [x + 'alpha_tire_' + w for w in WHEELS])
            out.update(ocd_vx_mps=float(sig[0]), ocd_vy_mps=float(sig[1]), ocd_yaw_rate_radps=float(sig[2]),
                       ocd_alpha_rad=[float(a) for a in sig[3:7]])
        out.update(ocd_ride_height_front_m=float(t['ride_height_front_m']), ocd_ride_height_rear_m=float(t['ride_height_rear_m']),
                   ocd_aero_Fz_N=float(t['aero_Fz_N']), ocd_aero_Fx_N=float(t['aero_Fx_N']), ocd_pitch_rad=float(t['pitch_rad']),
                   ocd_ers_energy_J=None if bk.ers_energy_J is None else float(bk.ers_energy_J))
        return out

    def teleport_request(self):
        try:
            text = (self.tdir / 'request.txt').read_text().strip()
        except OSError:
            return None
        parts = text.split()
        if len(parts) != 8 or parts[0] == self.last_teleport:
            return None
        return parts

    def step(self, control):
        req = self.teleport_request() if control is not None else None    # a teleport only in answer to a command: keeps the test lockstep exact
        if req is not None:
            rid, X, Y, Z, dX, dY, dZ, v = req[0], *map(float, req[1:])
            xy = self.frame.to_ocd([Z, X])                                    # planar (x, y) = (AC Z, AC X)
            h = wrap(math.atan2(dX, dZ) + self.frame.theta_rad)
            self.state = self.w.reset(float(xy[0]), float(xy[1]), float(h), float(v))
            self.stepped = False
            self.last_teleport = rid
            (self.tdir / 'ack.txt').write_text(f'{rid} ok teleported')
            self.log.append(('teleport', rid, self.steps))
        else:
            if self.v3 and self.w.backend.v3_options['paddles'] == 'external':
                c = control or {}
                on = bool(c.get('enable_gear_shift'))
                self.w.backend.set_paddles(on and bool(c.get('shift_up')), on and bool(c.get('shift_down')))
            if control is not None:
                steer = float(control['steer']) * self.lock / self.cfg.steer_lock_rad
                self.last_cmd = (steer, (float(control['acc']) + 1) / 2, (float(control['brake']) + 1) / 2)
            self.state = self.w.step(*self.last_cmd)
            self.stepped = True
        self.clock += self.cfg.dt_s
        self.steps += 1

    # --- servers ----------------------------------------------------------------------------------------
    def _ego(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind(('127.0.0.1', self.ego_port))
        sock.settimeout(self.idle_s)
        client = None
        while not self.stop.is_set():
            try:
                data, addr = sock.recvfrom(65536)
            except socket.timeout:
                if client is not None:
                    self.step(None)
                    sock.sendto(json.dumps(self.packet()).encode(), client)
                continue
            if data == b'connect':
                client = addr
                sock.sendto(b'identified', addr)
                sock.sendto(json.dumps(self.packet()).encode(), addr)
            elif data == b'disconnect':
                client = None
            elif client is not None:
                self.step(json.loads(data))
                sock.sendto(json.dumps(self.packet()).encode(), client)
        sock.close()

    def _mgmt(self):
        fake = self
        b = self.b

        class H(socketserver.BaseRequestHandler):
            def handle(self):
                cmd = self.request.recv(64).decode()
                if cmd == 'get_config':
                    d = {'sampling_freq': 25, 'ego_sampling_freq': 25, 'vjoy_executed_by_server': True, 'ego_server_host_name': '127.0.0.1',
                         'ego_server_port': fake.ego_port, 'simulation_management_server_host_name': '127.0.0.1',
                         'simulation_management_server_port': fake.mgmt_port, 'screen_capture_enable': False, 'enable_alternative_python_interpreter': False}
                elif cmd == 'get_static_info':
                    d = {'CarName': CAR, 'TrackName': b.info['course']['name'], 'TrackConfiguration': LAYOUT, 'TrackLength': float(b.course.L), 'autoShifterOn': fake.auto_shifter,
                         'penaltiesEnabled': 1}
                elif cmd == 'get_track_info':
                    left, right = fake.frame.to_ac(b.course.left_xy[::5]), fake.frame.to_ac(b.course.right_xy[::5])
                    d = {'left_lane': left.tolist(), 'right_lane': right.tolist(), 'fast_lane': fake.frame.to_ac(b.course.ref_xy[::5]).tolist()}
                else:
                    d = {'error': 'unknown'}
                self.request.sendall((repr(d) if cmd == 'get_config' else json.dumps(d)).encode())   # AC Gym: get_config is a Python literal, the rest JSON

        socketserver.TCPServer.allow_reuse_address = True
        self.mgmt = socketserver.TCPServer(('127.0.0.1', self.mgmt_port), H)
        self.mgmt.timeout = 0.2
        while not self.stop.is_set():
            self.mgmt.handle_request()
        self.mgmt.server_close()

    def start(self):
        self.threads = [threading.Thread(target=self._ego, daemon=True), threading.Thread(target=self._mgmt, daemon=True)]
        for t in self.threads:
            t.start()
        time.sleep(0.3)
        return self

    def close(self):
        self.stop.set()
        for t in self.threads:
            t.join(timeout=2)



def main(argv=None):
    """Run the stand-in game in its own process (as the real game is): python -m dcsrl.ac.fake_ac --bundle B --teleport-dir T [--ego-port --mgmt-port]."""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--bundle', required=True)
    ap.add_argument('--teleport-dir', required=True)
    ap.add_argument('--ego-port', type=int, default=2345)
    ap.add_argument('--mgmt-port', type=int, default=2347)
    ap.add_argument('--setup-json', default=None, help='JSON of ACSetup.to_dict() (default: the default setup)')
    ap.add_argument('--auto-shifter-off', action='store_true', help="report autoShifterOn 0 (to test the paddle path; the fake does not shift)")
    ap.add_argument('--telemetry', action='store_true', help='also send wheel loads, front slip ratios, gear, rpm and ocd_* keys (traction probe)')
    a = ap.parse_args(argv)
    setup = None
    if a.setup_json:
        from ..paths import configure
        configure()
        from rlsetup.ac.knobs import ACSetup
        setup = ACSetup.from_dict(json.loads(Path(a.setup_json).read_text()))
    srv = FakeAC(a.bundle, a.teleport_dir, setup=setup, ego_port=a.ego_port, mgmt_port=a.mgmt_port, telemetry=a.telemetry,
                 auto_shifter=0 if a.auto_shifter_off else 1).start()
    print('fake_ac ready', flush=True)
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        srv.close()


if __name__ == '__main__':
    main()
