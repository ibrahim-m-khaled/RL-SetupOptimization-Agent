"""Style-free relabel tables of the earlier runs (Ibrahim, 22 Dec 2026: style is irrelevant; dcsrl.jobs LABEL_RULE 'clean7').

Every run before 23 Dec lives in the history folder (jobs.HISTORY_PROTOCOL) and was labelled with Jad's style rule. Their raw
results (result.json: the standard lap and all 8 alternate starts) are kept, so the style-free label of every setup they drove can be
recomputed without driving: jobs.label_style_free. A driver's raw results exist only on the machine that drove it (Attacker: Mac;
Real A and Wide: PC), and labels are machine-specific, so each table is built on its driver's machine and shared through git as
runs/v3/relabel_clean7/<driver>.json; the other machine reads the table (e.g. the other drivers' rows of a critic).

Only results whose job identity (driver config, weights, car, k, starts, warm-up, lr, envelope, device; not seed, setup or python
path) equals the identity of the driver's default-setup sigma jobs are used: labels of other weights or devices are left out and
counted. Determinism check: every setup driven more than once under that identity must get the same style-free label.

    python scripts/relabel_clean7.py --driver attacker_v3 --machine mac
"""
import datetime
import hashlib
import json

from . import jobs
from .paths import RUNS

MACHINE_OF = {'attacker_v3': 'mac', 'real_a_v3': 'pc', 'wide_v3': 'pc'}   # where each v3 driver's labels were driven
SKIP_PREFIXES = ('h48m_', 'rule_change')        # h48m_: Real A sessions driven again on the Mac; rule_change: not a search
TABLE_DIR = RUNS / 'v3' / 'relabel_clean7'
TOL_S = 1e-6


def history_root(driver):
    from . import backend as sdb
    return RUNS / 'search' / driver / sdb.car_preset_name() / jobs.HISTORY_PROTOCOL


def identity_key(identity):
    """The parts of a job identity that must match for labels to be comparable (seed, setup and interpreter path excluded)."""
    return {k: v for k, v in identity.items() if k not in ('seed', 'setup_digest', 'python')}


def id_hash(identity):
    return hashlib.sha256(json.dumps(identity_key(identity), sort_keys=True).encode()).hexdigest()[:16]


def build(driver, machine):
    if MACHINE_OF.get(driver) != machine:
        raise SystemExit(f'{driver} was driven on the {MACHINE_OF.get(driver)}; build its table there, not on the {machine}')
    root = history_root(driver)
    sig = sorted((root / 'sigma').glob('s*/result.json'))
    if not sig:
        raise SystemExit(f'no sigma jobs under {root}')
    sig_res = [json.loads(p.read_text()) for p in sig]
    ref = {id_hash(r['job_identity']) for r in sig_res}
    if len(ref) != 1:
        raise SystemExit(f'sigma jobs of {driver} have {len(ref)} identities')
    ref = ref.pop()
    defaults = [jobs.label_style_free(r)[0] for r in sig_res]
    if any(d is None for d in defaults) or max(defaults) - min(defaults) > TOL_S:
        raise SystemExit(f'style-free default labels of {driver} are not one drivable value: {defaults}')
    labels, other_ids, conflicts, n, cats = {}, {}, [], 0, {}
    for p in sorted(root.glob('*/jobs/*/result.json')):
        run = p.parents[2].name
        if run.startswith(SKIP_PREFIXES):
            continue
        r = json.loads(p.read_text())
        n += 1
        h = id_hash(r['job_identity'])
        if h != ref:
            other_ids[h] = other_ids.get(h, 0) + 1
            continue
        lab, reason = jobs.label_style_free(r)
        cat = jobs.failure_category(r)
        k = r['setup_digest']
        if k in labels:
            a = labels[k][0]
            if (a is None) != (lab is None) or (a is not None and abs(a - lab) > TOL_S):
                conflicts.append({'key': k, 'first': labels[k], 'again': [lab, cat, reason], 'path': str(p.relative_to(root))})
            continue
        labels[k] = [lab, cat, reason]
        cats[cat] = cats.get(cat, 0) + 1
    ident = identity_key(sig_res[0]['job_identity'])
    return {'driver': driver, 'machine': machine, 'rule': 'clean7', 'history_protocol': jobs.HISTORY_PROTOCOL,
            'identity': ident, 'id_hash': ref, 'default_s': sum(defaults) / len(defaults),
            'default_s_jad': json.loads((root / 'sigma.json').read_text())['mean_s'],
            'n_results_scanned': n, 'n_setups': len(labels), 'categories': cats, 'n_other_identity': other_ids,
            'n_conflicts': len(conflicts), 'conflicts': conflicts[:50],
            'created': datetime.datetime.now().isoformat(timespec='seconds'), 'labels': labels}


_CACHE = {}


def table(driver):
    """The driver's style-free table (built on its machine, read on any)."""
    if driver not in _CACHE:
        p = TABLE_DIR / f'{driver}.json'
        if not p.exists():
            raise SystemExit(f'{p} missing: build it on the {MACHINE_OF.get(driver)} (scripts/relabel_clean7.py) and pull')
        t = json.loads(p.read_text())
        if t.get('rule') != 'clean7' or t.get('n_conflicts'):
            raise SystemExit(f'{p}: rule {t.get("rule")}, {t.get("n_conflicts")} determinism conflicts; not usable')
        _CACHE[driver] = t
    return _CACHE[driver]


def label_of(driver, key):
    """Style-free label of a setup the driver drove before 23 Dec (None = not drivable). KeyError if it was never driven under the
    reference identity on its machine."""
    labels = table(driver)['labels']
    if key not in labels:
        raise KeyError(f'{driver}: setup {key} has no style-free label (not driven under the reference identity on the '
                       f'{MACHINE_OF.get(driver)})')
    return labels[key][0]


def default_label(driver):
    return float(table(driver)['default_s'])
