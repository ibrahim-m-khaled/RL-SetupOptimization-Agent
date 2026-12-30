"""freeze.py write | check: sha256 of everything that fixes the experiment before launch (code, plan, request, starting states, originals)."""
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import fc_core as C                                                   # noqa: E402

FILE = C.HOME / 'FREEZE_29dec.json'


def files():
    h, R = C.HOME, C.R
    own = [h / 'REQUEST_29dec.md', h / 'PLAN_29dec.md', h / 'replay/context.pkl', *sorted((h / 'verify').glob('*.json')),
           *[C.SCRIPTS / f for f in ('fc_search.py', 'fc_core.py', 'fc_campaign.py', 'fc_analyse.py', 'freeze.py')]]
    code = [C.ROOT / 'scripts/r6b_rl.py', C.ROOT / 'scripts/policy_search.py', C.ROOT / 'scripts/stage2_complete.py',
            *sorted((C.ROOT / 'dcsrl').glob('*.py')), C.ROOT / 'configs/car_v3.json', R.RL_REPO / 'scripts/eval_setup.py', R.CKPT, R.PREP]
    arms = [d / f for d in [*R.baseline_dirs(), *sorted(R.OUT_DIR.glob('*_r*'))] for f in ('state.json',) if (d / f).exists()]
    return [p for p in own + code + arms if p.exists()]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def changed():
    """Names of frozen files that differ or are gone; the sandbox has no freeze file."""
    if not FILE.exists():
        return [] if C.HOME != C.REAL_HOME else ['FREEZE_29dec.json is missing']
    return [k for k, v in json.loads(FILE.read_text())['sha256'].items() if not Path(k).exists() or sha(k) != v]


if __name__ == '__main__':
    if sys.argv[1] == 'write':
        if FILE.exists():
            raise SystemExit('already frozen; a change needs a dated addendum')
        d = {str(p): sha(p) for p in files()}
        FILE.write_text(json.dumps({'written': time.strftime('%F %T'), 'files': len(d), 'sha256': d}, indent=1))
        print('frozen', len(d), 'files,', sha(FILE)[:16])
    else:
        bad = changed()
        print('PASS, no frozen file changed' if not bad else f'CHANGED: {bad}')
        sys.exit(bool(bad))
