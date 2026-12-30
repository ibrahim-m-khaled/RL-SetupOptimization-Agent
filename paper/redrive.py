"""Drive saved setups again in the simulator and compare the new labels with the recorded ones (reproduction level 3).

    source scripts/env.sh
    python paper/redrive.py attacker_v3                 # Driver A, default setup (about 7 minutes)
    python paper/redrive.py attacker_v3 KEY [KEY ...]   # any setups from the driver's history

Drivers A-C (attacker_v3, real_a_v3, wide_v3) were labelled with the clean-lap rule from runs/v3/relabel_clean7. Labels are
deterministic on one machine. Driver A's table comes from an Apple-silicon Mac and Drivers B and C's from a Windows PC, so on
other hardware a label can differ by tens of milliseconds (paper, Sec. VI-H). Driver D: runs/r6b_frozen_critic_29dec/scripts/repro_check.py.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

CROSS = Path(__file__).resolve().parents[1] / 'cross_driver'
sys.path.insert(0, str(CROSS))
os.chdir(CROSS)
os.environ.setdefault('DCSRL_LABEL_RULE', 'clean7')
os.environ.setdefault('DCSRL_CAR', 'configs/car_v3.json')
from dcsrl.paths import RUNS, configure  # noqa: E402

configure()
from dcsrl import jobs, problem  # noqa: E402
from rlsetup.ac.knobs import ACSetup  # noqa: E402

driver, keys = sys.argv[1], sys.argv[2:]
table = json.loads((RUNS / 'v3' / 'relabel_clean7' / f'{driver}.json').read_text())
ckpt = Path(os.environ['STYLE_RL_DIR']) / jobs.driver_config(driver)['source_agent']
setups = {problem.default_setup().digest(): problem.default_setup()}
if keys:
    setups = {}
    for state in (RUNS / 'search' / driver / 'ac_sf70h_v3' / 'jad-v2-accept').glob('*_r?/state.json'):
        for e in json.loads(state.read_text())['evals']:
            if e['key'] in keys and 'p' in e:
                setups[e['key']] = problem.setup_of(e['p'])
    missing = set(keys) - set(setups)
    if missing:
        raise SystemExit(f'no stored setup for {sorted(missing)} (policy searches store setups in search.pkl; use a TuRBO run key)')
identity = jobs.driver_identity(driver, ckpt)
want = {k: table['identity'][k] for k in ('base_sha256', 'car_config_sha256', 'driver_config_sha256')}
print('identity', 'EQUAL' if all(identity[k] == v for k, v in want.items()) else f'DIFFERENT {identity} vs {want}')
bad = 0
with tempfile.TemporaryDirectory(prefix='redrive_') as tmp:
    for key, setup in setups.items():
        res = jobs.run(driver, ckpt, setup, 0, Path(tmp) / key)
        new, _ = jobs.label_style_free(res)
        old = table['labels'][key][0]
        same = new == old
        bad += not same
        print(f'{driver} {key}: recorded {old}  today {new}  {"SAME" if same else "DIFFERENT"}')
print('REDRIVE', 'PASS' if not bad else 'FAIL')
sys.exit(bool(bad))
