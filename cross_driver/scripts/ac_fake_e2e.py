"""End-to-end test of the AC runner against fake_ac (AC Gym's protocol on OCD physics), on the Mac. No game involved.

    OCD_FIRST_LAP_DIR=<build copy> DCSRL_CAR=configs/car_v2.json python scripts/ac_fake_e2e.py --bundle runs/ac/bundles/attacker_v2/bundle --out runs/ac/fake_e2e/attacker_v2

Runs the real runner code (preflight, survey, drive: teleports, settle, frozen laps, scoring) over UDP / TCP / the teleport file channel.
On OCD physics the label must equal the bundle's own OCD label job (same car, same starts): that checks the whole chain except the game.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dcsrl.paths import configure  # noqa: E402

configure()
from dcsrl.ac import fake_ac, runner  # noqa: E402
from dcsrl.ac.frame import Frame      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bundle', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--starts', type=int, default=None)
    ap.add_argument('--ego-port', type=int, default=23450)
    ap.add_argument('--mgmt-port', type=int, default=23470)
    ap.add_argument('--setup-json', default=None, help='JSON of ACSetup.to_dict(): drive this setup instead of the default (fake_ac --setup-json)')
    ap.add_argument('--telemetry', action='store_true', help='fake_ac --telemetry (wheel loads, slips, ocd_* keys in the trace)')
    a = ap.parse_args()
    out = Path(a.out).resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} is not empty')
    tdir = out / 'rl_teleport'
    tdir.mkdir(parents=True)
    (tdir / 'rl_teleport.lua').write_text('-- stand-in folder for fake_ac\n')
    setup_id = 'fake_default'
    cal, frame, heights = out / 'steering.json', out / 'frame.json', out / 'heights.npz'
    fake_ac.write_calibration(cal, setup_id)
    fake_ac.TEST_FRAME.save(frame, note='fake_ac test frame (known, not fitted)')
    srv = subprocess.Popen([sys.executable, '-m', 'dcsrl.ac.fake_ac', '--bundle', a.bundle, '--teleport-dir', str(tdir), '--ego-port', str(a.ego_port),
                            '--mgmt-port', str(a.mgmt_port),
                            *(['--setup-json', str(Path(a.setup_json).resolve())] if a.setup_json else []), *(['--telemetry'] if a.telemetry else [])], cwd=ROOT, stdout=subprocess.PIPE, stderr=open(out / 'fake_ac.log', 'w'), text=True, env=os.environ)
    if srv.stdout.readline().strip() != 'fake_ac ready':
        raise SystemExit(f'fake_ac did not start; see {out / "fake_ac.log"}')
    time.sleep(0.5)
    common = ['--bundle', a.bundle, '--frame', str(frame), '--calibration', str(cal), '--heights', str(heights), '--host', '127.0.0.1',
              '--port', str(a.ego_port), '--management-port', str(a.mgmt_port), '--setup-id', setup_id, '--max-dt', '0.5']
    try:
        ok, rep = runner.preflight('127.0.0.1', a.mgmt_port)
        print('preflight', ok, {k: v['ok'] for k, v in rep['checks'].items()})
        runner.main(['survey', *common, '--execute', '--fraction', '0.4'])
        runner.main(['drive', *common, '--teleport-dir', str(tdir), '--out', str(out / 'drive'), '--execute',
                     *(['--starts', str(a.starts)] if a.starts else [])])
    finally:
        srv.terminate()
        srv.wait(timeout=10)
    lab = json.loads((out / 'drive' / 'label.json').read_text())
    ref = json.loads((Path(a.bundle) / 'driver.json').read_text())['label_job']
    tries = sorted((out / 'drive').glob('standard_try*.json'))
    std = json.loads(tries[-1].read_text())['result'] or {}
    rep = {'fake_ac_label_s': lab['label_s'], 'fake_ac_reason': lab['reason'], 'ocd_label_s': ref['label_s'], 'ocd_reason': ref['reason'],
           'label_diff_s': (lab['label_s'] - ref['label_s']) if lab['label_s'] and ref['label_s'] else None,
           'standard_lap2_s': std.get('lap2_s'), 'standard_tries': len(tries), 'standard_zone_inside': (lab.get('zone') or {}).get('inside_paper'),
           'alternates': [(s['index'], s.get('end'), s.get('lap2_s')) for s in lab['starts']]}
    (out / 'e2e.json').write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps(rep, indent=1, default=float))


if __name__ == '__main__':
    main()
