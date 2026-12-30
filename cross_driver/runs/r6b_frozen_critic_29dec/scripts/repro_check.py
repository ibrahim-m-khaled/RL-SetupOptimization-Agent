"""Does today's simulator still give the labels saved on 23-24 December? Two saved Driver D setups of the original V4 r0 are driven
again (one valid, one invalid) into this experiment's own folder; the whole result is compared, not only the label."""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]                            # cross_driver/ (public release)
HOME = ROOT / 'runs/r6b_frozen_critic_29dec'
os.chdir(ROOT)
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import r6b_rl as R                                                    # noqa: E402  (original runner, imported unchanged)
from dcsrl import jobs, r6b_job                                      # noqa: E402
from rlsetup.ac.knobs import ACSetup                                  # noqa: E402

SKIP = {'wall_s', 'job_identity', 'seed'}                             # time and the job's own number; everything else must be equal
src = R.run_dir(0) / 'jobs'
picks = [d for d in sorted(src.iterdir()) if d.name.startswith(('j013_', 'j018_'))]
out = {'started': time.strftime('%F %T'), 'identity_today': jobs.driver_identity(R.DRIVER, R.CKPT), 'jobs': []}


def one(d):
    old = json.loads((d / 'result.json').read_text())
    s = ACSetup.from_dict(old['setup'])
    new = r6b_job.run(R.CKPT, s, old['seed'], HOME / 'verify' / 'repro' / d.name)
    diff = [k for k in sorted(set(old) | set(new)) if k not in SKIP and old.get(k) != new.get(k)]
    return {'job': d.name, 'label_saved': old['label_s'], 'label_today': new['label_s'], 'different_fields': diff,
            'identity_equal': {k: v for k, v in old['job_identity'].items() if k != 'seed'} == {k: v for k, v in new['job_identity'].items() if k != 'seed'},
            'wall_s_saved': old['wall_s'], 'wall_s_today': new['wall_s']}


with ThreadPoolExecutor(2) as ex:
    out['jobs'] = list(ex.map(one, picks))
out['ended'] = time.strftime('%F %T')
out['verdict'] = 'PASS' if len(out['jobs']) == 2 and all(not j['different_fields'] and j['identity_equal'] for j in out['jobs']) else 'FAIL'
(HOME / 'verify' / 'repro_check.json').write_text(json.dumps(out, indent=1))
print(json.dumps(out['jobs'], indent=1)); print('REPRO', out['verdict'])
