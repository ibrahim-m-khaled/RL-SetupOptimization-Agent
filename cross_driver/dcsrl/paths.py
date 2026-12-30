"""Paths relative to cross_driver/. The setup agent lives in the repository root alongside cross_driver/.

    external/style-rl                     Jad's style drivers (branch smooth-controls)
    ../rlsetup                            Ibrahim's setup agent (A3) and the AC car with live knobs (rlsetup.ac)
    external/ocd_first_lap                the OCD repository at the commit that holds Jad's AC car converter (ac_sf70h_car/accar)

The simulator itself (ocd_lap + the built ocd_native module) is NOT taken from the submodule: it needs a native build. It is
the build copy named by OCD_FIRST_LAP_DIR (scripts/env.sh sets it to cross_driver/external/ocd_first_lap).

`configure()` sets the environment variables the two projects read (only those not already set) and puts the setup repo and
style-rl on sys.path. Call it before importing rlsetup or style_rl. Environment variables reach spawn workers.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = ROOT / 'external'
STYLE_RL = EXTERNAL / 'style-rl'
SETUP_REPO = ROOT.parent
OCD_REPO = EXTERNAL / 'ocd_first_lap'
ACCAR_DIR = OCD_REPO / 'ac_sf70h_car'
RUNS = ROOT / 'runs'
DATA = ROOT / 'data'


def configure():
    """Idempotent. Raises if OCD_FIRST_LAP_DIR is unset or does not hold ocd_lap/."""
    os.environ.setdefault('STYLE_RL_DIR', str(STYLE_RL))
    os.environ.setdefault('RLSETUP_ACCAR_DIR', str(ACCAR_DIR))
    os.environ.setdefault('STYLE_TARGETS', 'targets_f1')        # the SF70H style targets of style-rl (relative to STYLE_RL_DIR)
    ocd = os.environ.get('OCD_FIRST_LAP_DIR')
    if not ocd or not (Path(ocd) / 'ocd_lap').is_dir():
        raise RuntimeError('set OCD_FIRST_LAP_DIR to the BUILD copy of ocd_first_lap (ocd_lap/ and the built ocd_native module)')
    for p in (str(SETUP_REPO), str(STYLE_RL), ocd):
        if p not in sys.path:
            sys.path.insert(0, p)
    return {k: os.environ[k] for k in ('STYLE_RL_DIR', 'RLSETUP_ACCAR_DIR', 'STYLE_TARGETS', 'OCD_FIRST_LAP_DIR')}
