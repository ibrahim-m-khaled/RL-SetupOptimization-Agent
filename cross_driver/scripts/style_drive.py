"""Run a style-rl script (default scripts/drive_train.py: test, or fine-tune with --init-from) on the AC car with live setup knobs.

    OCD_FIRST_LAP_DIR=<build copy> python scripts/style_drive.py [--setup-json FILE | --setup-p P1,...,P15] [--script S] -- <script arguments>

The script arguments are passed through unchanged, except that `--backend ocdlap:ac_sf70h_knobs` is added to drive_train when no
--backend is given (use `--car ac_sf70h` for the car's preset numbers). The setup: --setup-json (ACSetup.to_dict() JSON),
--setup-p (the normalised 15-vector, snapped to the click grid), or STYLE_AC_SETUP, or the AC default. The script runs from
external/style-rl (relative paths in its arguments are read from there); give --out as an absolute path. --n-envs > 1 works:
the workers install the knob backend through the .pth hook of dcsrl/autoinstall.py (scripts/bootstrap.py writes it). drive_train's replay-buffer dump (about 650 MB) is skipped unless
--keep-buffer.
"""
import argparse
import json
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dcsrl import BACKEND_NAME, SETUP_ENV          # noqa: E402
from dcsrl import backend as sdb                    # noqa: E402
from dcsrl.paths import configure                   # noqa: E402


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    own, rest = (argv[:argv.index('--')], argv[argv.index('--') + 1:]) if '--' in argv else ([], argv)
    ap = argparse.ArgumentParser()
    ap.add_argument('--setup-json')
    ap.add_argument('--setup-p')
    ap.add_argument('--keep-buffer', action='store_true', help='let drive_train save replay_buffer.pkl (about 650 MB per run)')
    ap.add_argument('--script', default='scripts/drive_train.py', help='style-rl script (relative to external/style-rl)')
    ap.add_argument('--car-config', help='car config (default configs/car_v2.json); the --car of drive_train is set to its preset')
    ap.add_argument('--setup-style-audit', action='store_true', help="record Jad's style report at every alternate lap start")
    a = ap.parse_args(own)
    if a.car_config:
        os.environ[sdb.CAR_ENV] = str(Path(a.car_config).resolve())
    configure()
    from rlsetup.ac.knobs import ACSetup
    if a.setup_json:
        os.environ[SETUP_ENV] = sdb.setup_env_value(ACSetup.from_dict(json.loads(Path(a.setup_json).read_text())))
    elif a.setup_p:
        os.environ[SETUP_ENV] = sdb.setup_env_value(ACSetup.from_normalized([float(x) for x in a.setup_p.split(',')]))
    is_train = a.script.replace('\\', '/').endswith('drive_train.py')
    if a.setup_style_audit and not is_train:
        ap.error('--setup-style-audit requires drive_train.py')
    if is_train and '--backend' not in rest:
        rest += ['--backend', BACKEND_NAME]
    car = sdb.car_preset_config()
    if is_train and (a.car_config or os.environ.get(sdb.CAR_ENV)) and '--car' in rest:      # the driver config's --car is the default car's preset
        rest[rest.index('--car') + 1] = car['preset']
    if is_train and '--car' in rest and rest[rest.index('--car') + 1] == car['preset']:
        if '--brake-grip' in rest:
            raise SystemExit(f"style_drive.py: --brake-grip belongs to the car: it comes from configs/car_v2.json for --car {car['preset']}")
        rest += ['--brake-grip', ','.join(str(x) for x in car['env']['brake_grip'])]     # the preset sets it too; the flag also makes drive_train's log say so
    os.environ['DCSRL_INSTALL'] = '1'          # style-rl's subprocess workers install the knob backend too (dcsrl/autoinstall.py)
    srl = sdb.style_rl_dir()
    os.chdir(srl)
    sdb.install()
    if is_train:
        from dcsrl import warm_start
        warm_start.install()
    if a.setup_style_audit:
        from dcsrl.style_audit import install
        install()
    if os.environ.get('DCSRL_AC_BUNDLE'):             # scripts/ac_bundle.py: export the AC driver bundle and run the contract lap (after the audit hook)
        if not is_train:
            ap.error('DCSRL_AC_BUNDLE requires drive_train.py')
        from dcsrl.ac.bundle import install as install_ac_bundle
        install_ac_bundle(os.environ['DCSRL_AC_BUNDLE'])
    if not a.keep_buffer:
        import style_rl.drive.train as st
        st.save_buffer_atomic = lambda model, path: None
    setup = sdb.setup_from_env()
    print(f"[style_drive] car config {sdb.car_config_path().name} (preset {car['preset']}), AC config {os.environ.get('RLSETUP_AC_CONFIG', 'default')}", flush=True)
    print(f'[style_drive] backend {BACKEND_NAME}, setup {setup.digest()} {json.dumps(setup.to_dict(), sort_keys=True)}', flush=True)
    sys.argv = [str(srl / a.script)] + rest
    runpy.run_path(sys.argv[0], run_name='__main__')


if __name__ == '__main__':
    main()
