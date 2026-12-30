"""OCD -> AC knob mapping fitted on the car's behaviour (Ibrahim, 16 Dec 2026, option B).

The same driver (real_a_v3) drives single-knob setups (the default with one knob moved) in OCD (fake_ac on the Mac) and in AC (PC), from the
same starts. In each fast corner zone we measure the car's response: balance (steer angle minus the kinematic angle L r / v), body slip angle
(rear sliding) and the minimum speed. Per knob and side of the default, the AC response to the tested tick is scaled to match the OCD response
(weighted least squares, weights 1 / pass-to-pass variance): c = <d_ac, d_ocd>_W / <d_ac, d_ac>_W. The mapping is then
    AC value = default + c (OCD value - default)       (per side, snapped to the AC grid, clipped to the knob box = inside setup.ini)
so the default stays the default, more ticks in OCD never mean fewer in AC (c >= 0), and AC values stay inside setup.ini.
The mapping is fitted on single-knob drives only, never on the setups it is then used for.

    python scripts/knob_map.py setups --out runs/ac/knob_map/setups.json                      # the single-knob setups (manifest for the PC)
    python scripts/knob_map.py ocd --setups runs/ac/knob_map/setups.json --out DIR [--jobs 4]  # drive them in OCD (fake_ac), the same starts as the PC
    python scripts/knob_map.py fit --ocd DIR --ac DIR [--ac-default DIR] --out runs/ac/knob_map/fit.json
    python scripts/knob_map.py apply --fit runs/ac/knob_map/fit.json --manifest M --out M2     # mapped AC setups of a manifest
"""
import argparse
import gzip
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DRIVER = 'real_a_v3'
BUNDLE = ROOT / 'runs/ac/bundles/real_a_v3/bundle'
N_STARTS = 8
ALT = (0, 1, 3, 5)                       # standard + these alternates of the 8-start set, in both games
# (ACSetup field, tested AC values): the rear knobs the failing setups push, and camber (Ibrahim's OK, 16 Dec)
TESTS = (('rod_rear_u', (-300., 300.)), ('wing_rear_deg', (7., 25.)), ('toe_rear_u', (-90., 90.)),
         ('arb_rear_Npm', (5000., 29000.)), ('camber_front_u', (-20.,)), ('camber_rear_u', (-20.,)))
FIRST = 40                               # file numbers dcsrl_40.. (rounds 1-2 used 00-24)
# round 2 of the knob map (Ibrahim, 19 Dec: option 2, run beside the frozen v1 write-up): the 4 front knobs the mapped setups move
# (front springs, front ARB, front rod, front heave), fitted the same way on single-knob drives only. Files dcsrl_53.. (50-52 = mapped v1).
TESTS_FRONT = (('spring_front_kNpm', (80.,)), ('arb_front_Npm', (48000., 80000.)), ('rod_front_u', (150., 400.)),
               ('heave_spring_front_kNpm', (80., 180.)))
FIRST_FRONT = 53
ROUNDS = {'rear': (TESTS, FIRST), 'front': (TESTS_FRONT, FIRST_FRONT)}


def _knobs():
    from dcsrl.paths import configure
    configure()
    from rlsetup.ac.knobs import ACSetup, KNOB_BY_FIELD
    return ACSetup, KNOB_BY_FIELD


def stem_of(n, field, v):
    return f'dcsrl_{n:02d}_km_{field}_{"m" if v < 0 else ""}{abs(v):g}'


def cmd_setups(a):
    ACSetup, KB = _knobs()
    from dataclasses import replace
    d = ACSetup()
    files = [{'file': 'dcsrl_00_default.ini', 'setup_id': 'dcsrl_00_default', 'found_by': 'default', 'run': 'default', 'own_label_s': None,
              'digest': d.digest(), 'setup': d.to_dict(), 'saved_values': d.saved_values()}]
    tests, n = ROUNDS[a.round]
    for field, vals in tests:
        k = KB[field]
        for v in vals:
            s = replace(d, **{field: v}).snapped()
            if getattr(s, field) != v or not k.low <= v <= k.high:
                raise SystemExit(f'{field}={v} is off the grid or outside the knob box [{k.low}, {k.high}]')
            stem = stem_of(n, field, v)
            files.append({'file': stem + '.ini', 'setup_id': stem, 'found_by': 'knob_map', 'run': f'{field}={v:g}', 'own_label_s': None,
                          'digest': s.digest(), 'setup': s.to_dict(), 'saved_values': s.saved_values(), 'knob': field, 'value': v,
                          'default': getattr(d, field)})
            n += 1
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'car': 'ks_ferrari_sf70h', 'driver': DRIVER, 'starts': N_STARTS, 'alt_indices': list(ALT),
                               'note': f'knob mapping (option B, 16 Dec), {a.round} knobs: single-knob setups of the default, Real A drives each in OCD and AC',
                               'files': files}, indent=1, default=float))
    for f in files:
        print(f['setup_id'])


def _ocd_one(setup_json, out, port):
    env = dict(os.environ)
    return subprocess.run([sys.executable, str(ROOT / 'scripts/knob_map.py'), '_ocd1', '--setup-json', str(setup_json), '--out', str(out),
                           '--port', str(port)], cwd=ROOT, env=env, stdout=open(str(out) + '.log', 'w'), stderr=subprocess.STDOUT)


def cmd_ocd1(a):
    """One OCD drive through fake_ac and the real runner (as scripts/ac_fake_e2e.py), standard + ALT starts."""
    from dcsrl.paths import configure
    configure()
    import time
    from dcsrl.ac import fake_ac, runner
    out = Path(a.out).resolve()
    tdir = out / 'rl_teleport'
    tdir.mkdir(parents=True)
    (tdir / 'rl_teleport.lua').write_text('-- stand-in folder for fake_ac\n')
    cal, frame, heights = out / 'steering.json', out / 'frame.json', out / 'heights.npz'
    fake_ac.write_calibration(cal, 'fake_default')
    fake_ac.TEST_FRAME.save(frame, note='fake_ac test frame (known, not fitted)')
    ego, mgmt = a.port, a.port + 1
    srv = subprocess.Popen([sys.executable, '-m', 'dcsrl.ac.fake_ac', '--bundle', str(BUNDLE), '--teleport-dir', str(tdir), '--ego-port', str(ego),
                            '--mgmt-port', str(mgmt), '--setup-json', str(Path(a.setup_json).resolve())], cwd=ROOT, stdout=subprocess.PIPE,
                           stderr=open(out / 'fake_ac.log', 'w'), text=True, env=os.environ)
    if srv.stdout.readline().strip() != 'fake_ac ready':
        raise SystemExit(f'fake_ac did not start; see {out / "fake_ac.log"}')
    time.sleep(0.5)
    common = ['--bundle', str(BUNDLE), '--frame', str(frame), '--calibration', str(cal), '--heights', str(heights), '--host', '127.0.0.1',
              '--port', str(ego), '--management-port', str(mgmt), '--setup-id', 'fake_default', '--max-dt', '0.5']
    try:
        runner.main(['survey', *common, '--execute', '--fraction', '0.4'])
        runner.main(['drive', *common, '--teleport-dir', str(tdir), '--out', str(out / 'drive'), '--execute', '--starts', str(N_STARTS),
                     '--alt-indices', *map(str, ALT)])
    finally:
        srv.terminate()
        srv.wait(timeout=10)


def cmd_ocd(a):
    import concurrent.futures as cf
    files = json.loads(Path(a.setups).read_text())['files']
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = []
    for i, f in enumerate(files):
        d = out / f['setup_id']
        if (d / 'done').exists():
            continue
        if d.exists():
            raise SystemExit(f'{d} exists but is not done: remove it by hand first')
        sj = out / (f['setup_id'] + '.setup.json')
        sj.write_text(json.dumps(f['setup']))
        todo.append((sj, d, 24600 + 10 * i))
    def run(t):
        r = _ocd_one(*t)
        if r.returncode == 0:
            (t[1] / 'done').write_text('ok\n')
        return t[1].name, r.returncode
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        for name, rc in ex.map(run, todo):
            print(name, 'ok' if rc == 0 else f'FAILED rc={rc}', flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------- response
def _wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def load_drive(d):
    """[(tag, clean, trace dict incl. beta)] of a drive folder: the last try of each start."""
    d = Path(d)
    out = []
    tags = sorted({p.name.split('_try')[0] for p in d.glob('*_try*.json')})
    for tag in tags:
        tries = sorted(d.glob(f'{tag}_try*.json'), key=lambda p: int(p.stem.split('_try')[1]))
        rec = json.loads(tries[-1].read_text())
        tp = d / f'{tries[-1].stem}_trace.npz'
        if not tp.exists():
            continue
        z = {k: np.asarray(v) for k, v in np.load(tp).items()}
        n = len(z['speed'])
        pk = [r for r in (json.loads(l) for l in gzip.open(d / f'{tries[-1].stem}_packets.jsonl.gz', 'rt')) if 'speed' in r]
        P = pk[len(pk) - n:]
        vx = np.array([p['velocity_x'] for p in P], float)
        vz = np.array([p['velocity_z'] for p in P], float)
        yaw = np.array([p['yaw'] for p in P], float)
        z['beta'] = _wrap(np.arctan2(vx, vz) - yaw)
        res = rec.get('result') or {}
        out.append((tag, bool(res.get('clean')), z))
    return out


def zones_from(traces, L, kappa_min=1 / 450., gap_m=40., min_len_m=60.):
    """Corner zones [(s0, s1)] from the default drive: stations where the path curvature |r| / v exceeds kappa_min (radius < 450 m)."""
    edges = np.arange(0., L + 5., 5.)
    acc, cnt = np.zeros(len(edges) - 1), np.zeros(len(edges) - 1)
    for _, _, z in traces:
        k = np.abs(z['yaw_rate']) / np.maximum(z['speed'], 5.)
        i = np.clip(np.digitize(z['station_m'] % L, edges) - 1, 0, len(acc) - 1)
        np.add.at(acc, i, k)
        np.add.at(cnt, i, 1)
    kap = np.where(cnt > 0, acc / np.maximum(cnt, 1), 0.)
    on = kap > kappa_min
    zones, s0 = [], None
    for j, f in enumerate(on):
        if f and s0 is None:
            s0 = edges[j]
        if not f and s0 is not None:
            zones.append([s0, edges[j]])
            s0 = None
    if s0 is not None:
        zones.append([s0, edges[-1]])
    merged = []
    for z in zones:
        if merged and z[0] - merged[-1][1] <= gap_m:
            merged[-1][1] = z[1]
        else:
            merged.append(z)
    return [z for z in merged if z[1] - z[0] >= min_len_m]


def passes(traces, zones, L, wheelbase, lock):
    """{zone index: [(u, beta, vmin)]}: one row per complete pass through a zone. u = balance [rad] = (steer angle - L r / v) x sign(r)
    (positive = understeer); beta = body slip x sign(r); vmin [m/s]."""
    out = {i: [] for i in range(len(zones))}
    for _, _, z in traces:
        s = z['station_m'] % L
        for i, (a, b) in enumerate(zones):
            inside = (s >= a) & (s < b)
            idx = np.flatnonzero(inside)
            if len(idx) == 0:
                continue
            runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
            for r in runs:
                if len(r) < 10 or s[r[0]] > a + 10. or s[r[-1]] < b - 10.:
                    continue                                       # partial pass (start inside the zone, or the lap ended)
                sg = np.sign(np.sum(z['yaw_rate'][r])) or 1.
                v = np.maximum(z['speed'][r], 5.)
                u = (z['steer'][r] * lock - wheelbase * z['yaw_rate'][r] / v) * sg
                out[i].append((float(np.mean(u)), float(np.mean(z['beta'][r] * sg)), float(np.min(z['speed'][r]))))
    return out


METRICS = ('u_rad', 'beta_rad', 'vmin_mps')
SD_FLOOR = (0.001, 0.001, 0.2)             # rad, rad, m/s


def summary(ps):
    """{zone: (mean[3], sem[3], n, sd[3])}"""
    out = {}
    for i, rows in ps.items():
        if not rows:
            continue
        x = np.asarray(rows, float)
        sd = x.std(axis=0, ddof=1) if len(x) > 1 else np.full(3, np.nan)
        out[i] = (x.mean(axis=0), sd / math.sqrt(len(x)), len(x), sd)
    return out


def cmd_fit(a):
    from dcsrl.paths import configure
    configure()
    from dcsrl.ac.runtime import Bundle
    ACSetup, KB = _knobs()
    b = Bundle(str(BUNDLE))
    L, wb, lock = float(b.course.L), float(b.cfg.wheelbase_m), float(b.cfg.steer_lock_rad)
    man = []
    for sp in a.setups:                                  # several manifests (rear + front rounds): one default, then every test
        for f in json.loads(Path(sp).read_text())['files']:
            if f['setup_id'] != 'dcsrl_00_default' or not man:
                man.append(f)
    keep = {'standard', *(f'alt{i}' for i in ALT)}
    def get(root, sid):
        d = Path(root) / sid
        d = d / 'drive' if (d / 'drive').is_dir() else d
        if not d.is_dir():
            return None
        return [t for t in load_drive(d) if t[0] in keep]
    ac_def = get(a.ac_default or a.ac, 'dcsrl_00_default')
    ocd_def = get(a.ocd, 'dcsrl_00_default')
    if not ac_def or not ocd_def:
        raise SystemExit('need the default drive in both games')
    zones = zones_from([t for t in ac_def if t[1]], L)
    base = {g: summary(passes([t for t in tr if t[1]], zones, L, wb, lock)) for g, tr in (('ac', ac_def), ('ocd', ocd_def))}
    # weights: 1 / pooled pass-to-pass variance of the default in both games, per zone and metric
    # (floored at SD_FLOOR: OCD is deterministic per start, so some pass-to-pass spreads are ~0)
    W = {i: 1. / (np.nan_to_num(base['ac'][i][3] ** 2) + np.nan_to_num(base['ocd'][i][3] ** 2) + np.asarray(SD_FLOOR) ** 2)
         for i in base['ac'] if i in base['ocd']}
    rep = {'driver': DRIVER, 'zones_m': zones, 'metrics': METRICS, 'wheelbase_m': wb, 'steer_lock_rad': lock, 'knobs': {}, 'tests': []}
    rng = np.random.default_rng(0)
    for f in man[1:]:
        field, v, dflt = f['knob'], float(f['value']), float(f['default'])
        row = {'setup_id': f['setup_id'], 'knob': field, 'value': v, 'default': dflt}
        resp = {}
        for g, root, bs in (('ac', a.ac, base['ac']), ('ocd', a.ocd, base['ocd'])):
            tr = get(root, f['setup_id'])
            if tr is None:
                row[g] = 'not driven'
                continue
            n_clean = sum(t[1] for t in tr)
            ps = passes(tr, zones, L, wb, lock)          # every complete pass, clean start or not (a crash ends the trace)
            sm = summary(ps)
            row[g] = {'starts': len(tr), 'clean': n_clean, 'zones': {str(i): {'delta': (sm[i][0] - bs[i][0]).tolist(), 'n': sm[i][2]}
                                                                       for i in sm if i in bs}}
            resp[g] = (ps, sm)
        rep['tests'].append(row)
        if len(resp) < 2:
            continue
        def coef(sm_ac, sm_ocd):
            num = den = 0.
            for i in W:
                if i in sm_ac and i in sm_ocd:
                    da, do = sm_ac[i][0] - base['ac'][i][0], sm_ocd[i][0] - base['ocd'][i][0]
                    num += float(np.sum(W[i] * da * do))
                    den += float(np.sum(W[i] * da * da))
            return num / den if den > 0 else float('nan'), den
        c, den = coef(resp['ac'][1], resp['ocd'][1])
        boots = []
        for _ in range(500):
            sms = []
            for g in ('ac', 'ocd'):
                ps = resp[g][0]
                sms.append(summary({i: [rows[j] for j in rng.integers(0, len(rows), len(rows))] for i, rows in ps.items() if rows}))
            boots.append(coef(*sms)[0])
        boots = np.asarray([x for x in boots if np.isfinite(x)])
        side = 'low' if v < dflt else 'high'
        row['c'] = c
        row['c_ci90'] = [float(np.percentile(boots, 5)), float(np.percentile(boots, 95))] if len(boots) else None
        row['signal_ac'] = den                          # sum of W d_ac^2: how far the AC response is above the noise
        rep['knobs'].setdefault(field, {'default': dflt})[side] = {'test_value': v, 'c': c, 'c_ci90': row['c_ci90'],
                                                                    'scale_used': max(0., c) if np.isfinite(c) else 1.}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1, default=float))
    print(f'{len(zones)} zones: ' + ', '.join(f'{z0:.0f}-{z1:.0f}' for z0, z1 in zones))
    for t in rep['tests']:
        ac, oc = t.get('ac'), t.get('ocd')
        cl = lambda r: f"{r['clean']}/{r['starts']}" if isinstance(r, dict) else str(r)
        print(f"{t['knob']:16s} {t['value']:>8g}  AC clean {cl(ac):>9s}  OCD clean {cl(oc):>9s}  c {t.get('c', float('nan')):6.2f}  ci90 {t.get('c_ci90')}")


def mapped(setup_dict, fit):
    """AC setup of an OCD setup under the fitted mapping (only the fitted knobs move; the rest stay as found)."""
    ACSetup, KB = _knobs()
    d = dict(setup_dict)
    for field, kf in fit['knobs'].items():
        k, dflt, v = KB[field], kf['default'], float(setup_dict[field])
        side = kf.get('low' if v < dflt else 'high')
        if side is None:
            continue
        d[field] = float(np.clip(dflt + side['scale_used'] * (v - dflt), k.low, k.high))
    return ACSetup(**d).snapped()


def cmd_apply(a):
    fit = json.loads(Path(a.fit).read_text())
    m = json.loads(Path(a.manifest).read_text())
    import re
    files, n = [], a.first
    for f in m['files']:
        if f['setup_id'] == 'dcsrl_00_default':
            files.append(f)
            continue
        src, base = f.get('ocd_setup', f['setup']), f.get('unmapped_setup_id') or f['setup_id'].removesuffix('_mapped')   # a mapped manifest: start from the OCD setup again
        s = mapped(src, fit)
        stem = (re.sub(r'^dcsrl_\d+', f'dcsrl_{n:02d}', base) if n is not None else base) + a.suffix
        n = None if n is None else n + 1
        files.append({**f, 'file': stem + '.ini', 'setup_id': stem, 'digest': s.digest(), 'setup': s.to_dict(), 'saved_values': s.saved_values(),
                      'ocd_setup': src, 'unmapped_setup_id': base, 'mapping': str(a.fit)})
    out = {**m, 'files': files, 'note': (m.get('note', '') + ' | knob mapping applied: ' + str(a.fit)).strip(' |')}
    Path(a.out).write_text(json.dumps(out, indent=1, default=float))
    for f in files:
        print(f['setup_id'])


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('setups'); p.add_argument('--out', required=True); p.add_argument('--round', choices=ROUNDS, default='rear')
    p = sp.add_parser('ocd'); p.add_argument('--setups', required=True); p.add_argument('--out', required=True); p.add_argument('--jobs', type=int, default=4)
    p = sp.add_parser('_ocd1'); p.add_argument('--setup-json', required=True); p.add_argument('--out', required=True); p.add_argument('--port', type=int, required=True)
    p = sp.add_parser('fit'); p.add_argument('--setups', nargs='+', required=True); p.add_argument('--ocd', required=True); p.add_argument('--ac', required=True)
    p.add_argument('--ac-default', default=None); p.add_argument('--out', required=True)
    p = sp.add_parser('apply'); p.add_argument('--fit', required=True); p.add_argument('--manifest', required=True); p.add_argument('--out', required=True)
    p.add_argument('--first', type=int, default=None, help='renumber the setups dcsrl_<first>.. (default: keep the numbers)')
    p.add_argument('--suffix', default='_mapped')
    a = ap.parse_args()
    {'setups': cmd_setups, 'ocd': cmd_ocd, '_ocd1': cmd_ocd1, 'fit': cmd_fit, 'apply': cmd_apply}[a.cmd](a)


if __name__ == '__main__':
    main()
