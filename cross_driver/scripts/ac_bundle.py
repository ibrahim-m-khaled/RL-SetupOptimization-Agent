"""Export an AC driver bundle and run the AC contract lap, inside a normal label job (dcsrl/ac/bundle.py).

    OCD_FIRST_LAP_DIR=<build copy> DCSRL_CAR=configs/car_v2.json \
    python scripts/ac_bundle.py --driver attacker_v2 --base external/style-rl/agents/attacker_monza_v2/attacker_v2_250k.zip --out runs/ac/bundles/attacker_v2

The job is the label job of the default setup (jobs.command: the frozen driver, jad-v2-accept, 8 alternate starts), so its result.json
must reproduce the driver's known default label; the bundle is exported from that job's evaluation environment. Prints the contract.
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dcsrl.paths import configure  # noqa: E402

configure()
from dcsrl import jobs, problem    # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--driver', required=True)
    ap.add_argument('--base', required=True, help='the driver checkpoint (SB3 zip)')
    ap.add_argument('--out', required=True, help='new folder for the bundle')
    ap.add_argument('--device', default='cpu')
    a = ap.parse_args()
    out = Path(a.out).resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} is not empty')
    base = Path(a.base).resolve()
    setup = problem.default_setup()
    ident = jobs.driver_identity(a.driver, base)
    os.environ.update(DCSRL_AC_BUNDLE=str(out / 'bundle'), DCSRL_AC_DRIVER=a.driver, DCSRL_AC_BASE_SHA256=ident['base_sha256'],
                      DCSRL_AC_SETUP_DIGEST=setup.digest())
    res = jobs.run(a.driver, base, setup, 30000, out / 'job', device=a.device)
    print(f"label job: {res['label_s']} ({res['reason']})")
    c = out / 'bundle' / 'contract.json'
    if not c.is_file():
        raise SystemExit(f'no contract written; see {out / "job" / "job.log"}')
    rep = json.loads(c.read_text())
    show = {k: v for k, v in rep.items() if not k.startswith('zone_') or k in ('zone_numbers_max_abs_diff', 'zone_D_diff', 'zone_same_verdict')}
    print(json.dumps(show, indent=1))
    info = json.loads((out / 'bundle' / 'driver.json').read_text())
    info['label_job'] = {'label_s': res['label_s'], 'reason': res['reason'], 'job_identity': res['job_identity']}
    info['style_contract'] = res['style_contract']          # the label rule's profile (jobs.label), used to score the game laps
    info['n_starts'] = jobs.N_STARTS
    (out / 'bundle' / 'driver.json').write_text(json.dumps(info, indent=1, default=list))


if __name__ == '__main__':
    main()
