"""Check this machine and build the generated car file (run once after cloning, and after moving a submodule pin).

    OCD_FIRST_LAP_DIR=<build copy> python scripts/bootstrap.py

1. the submodules are checked out at their pinned commits (git submodule update --init; ocd_first_lap's own vendor
   submodules are not needed here: the simulator comes from the build copy);
2. OCD_FIRST_LAP_DIR holds ocd_lap with the AC CarSpec fields and the built ocd_native module;
3. builds ../data/ac/replica_f1modell_v2.json with the setup repo's own script (from the game
   data folder data/F1MODELL of the setup repo and accar at b51f7b4); the file is generated, never committed;
4. registers the AC car once and prints the default setup's digest.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dcsrl import paths  # noqa: E402


def main():
    env = paths.configure()
    for k, v in env.items():
        print(f'{k} = {v}')
    for sub in (paths.STYLE_RL, paths.OCD_REPO):
        if not (sub / '.git').exists():
            raise SystemExit(f'{sub} is not checked out: git submodule update --init')
    import ocd_native  # noqa: F401  (raises if the build copy has no native module)
    from rlsetup.ac import sources
    try:
        sources.ensure_accar()
    except sources.AcUnavailable as e:
        raise SystemExit(f'{e}\nOn Windows this is usually CRLF line endings in the fresh submodule; fix with\n'
                         '  git -C external/ocd_first_lap config core.autocrlf false && git -C external/ocd_first_lap rm -q --cached -r . '
                         '&& git -C external/ocd_first_lap reset -q --hard\n(the same for the other submodule)')
    if not sources.ocd_lap_supports_ac():
        raise SystemExit('the ocd_lap of OCD_FIRST_LAP_DIR has no AC CarSpec fields (steer_max_rad / brake_torque_Nm / setup_cls)')
    from rlsetup.ac.data import REPLICA_V2_PATH
    if not REPLICA_V2_PATH.exists():
        import os
        child = dict(os.environ, PYTHONPATH=os.pathsep.join([env['OCD_FIRST_LAP_DIR'], str(paths.SETUP_REPO)]))
        subprocess.run([sys.executable, str(paths.SETUP_REPO / 'scripts' / 'ac_build_replica_v2.py')], check=True, cwd=paths.SETUP_REPO, env=child)
    print(f'replica v2: {REPLICA_V2_PATH}')
    from rlsetup.ac import car
    from rlsetup.ac.knobs import ACSetup
    car.register(strict=True)
    print(f'AC car registered; default setup {ACSetup().digest()}; config {car.active_config()}')
    from dcsrl import autoinstall
    print(f'worker hook: {autoinstall.write_pth(ROOT)}')


if __name__ == '__main__':
    main()
