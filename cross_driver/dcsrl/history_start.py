"""Fair "driver with history" test (Ibrahim, 20 Dec 2026).

Why: critic_ppo_history used the driver's ~600 earlier learning-off laps (policy_random_r*), yet the best setup already in
those laps beat what it found in 48 new setups, for every driver. Comparing it with TuRBO / CMA-ES started from nothing is
therefore not fair. Here every arm starts where an engineer with that history would: from the best earlier setup H*, whose
label is known (it costs no lap), and gets 48 NEW setups. The score is how much faster than H* it gets.

Settings fixed before any run:
  * H* = the fastest drivable setup in the driver's policy_random_r* runs (the same laps critic_ppo_history learns from).
  * Batch 1 = H* alone, entered with its known label (not driven). Budget 49 = H* + 48 new setups, batches of 8.
  * Every arm knows every history label: a proposal already in the history is never driven again and does not count.
  * Arms: hb_critic_ppo_history (critic fine-tuned on the history, as before), hb_policy_random (learning off: random
    clicks around the anchor), hb_turbo (TuRBO-1 whose GP also holds every drivable history lap), hb_cma (CMA-ES with its
    mean at H* and a per-knob spread from the best 10 % of the drivable history setups, after WS-CMA-ES, Nomura et al. 2021;
    floor 0.5 click).
  * Run folders start with PREFIX, so they never enter a critic's data (ocd_critic.TRAIN_PREFIXES) or the history.

Small-history test #1 (Ibrahim, 21 Dec 2026): the 600-lap history left almost nothing to find, so the history is ONE earlier
session of SESSION_LAPS laps instead (env DCSRL_HISTORY_SESSION=s, set by the scripts' --session s). Session s = evals
[48 * (s // 3), 48 * (s // 3) + 48) of policy_random_r{s % 3}, i.e. s 0-2 the first 48 laps of each learning-off run, s 3-4 the
next 48 of r0 and r1. Everything above holds with "history" = that session only: H = its best drivable setup, only its labels are
known, the critic is fine-tuned on it, CMA's spread and TuRBO's first GP come from it. Run folders start with SESSION_PREFIX.

Local history (Ibrahim, 21 Dec 2026, PC offline: run Real A's #1 on the Mac): env DCSRL_HISTORY_LOCAL=1 (the scripts' --local).
A driver's labels belong to one machine (Real A default: Mac 87.557, PC 87.459), so the session and the default setup are first
driven again on THIS machine (scripts/relabel_history.py -> RELABEL_DIR/<driver>_s<s>.json) and only those labels are used:
history, H, the critic's gains (against this machine's default), CMA's spread, TuRBO's GP and label reuse. Folders: LOCAL_PREFIX.
"""
import json
import os

import numpy as np

from . import ocd_critic as oc
from .critic_search import HISTORY_PREFIX

SESSION_LAPS = 48
SESSION_PREFIX = 'h48_'
_SESSION = os.environ.get('DCSRL_HISTORY_SESSION')
SESSION = None if _SESSION in (None, '') else int(_SESSION)
LOCAL = os.environ.get('DCSRL_HISTORY_LOCAL') == '1'
LOCAL_PREFIX = 'h48m_'
if LOCAL and SESSION is None:
    raise RuntimeError('DCSRL_HISTORY_LOCAL needs a session (DCSRL_HISTORY_SESSION)')
if LOCAL and os.environ.get('DCSRL_LABEL_RULE') == 'clean7':
    raise RuntimeError('local relabel files hold style-rule labels only; clean7 runs a driver on its own machine (no --local)')
PREFIX = 'hb_' if SESSION is None else (LOCAL_PREFIX if LOCAL else SESSION_PREFIX)
BUDGET = 49


def relabel_path(driver, session=None):
    from .paths import RUNS
    return RUNS / 'v3' / 'h48_relabel' / f'{driver}_s{SESSION if session is None else session}.json'


def _relabel(driver):
    p = relabel_path(driver)
    if not p.exists():
        raise SystemExit(f'{p} missing: run scripts/relabel_history.py --driver {driver} --session {SESSION} on this machine first')
    return json.loads(p.read_text())


def history_default(driver):
    """The driver's default-setup label the history's gains are measured against (this machine's when LOCAL)."""
    return float(_relabel(driver)['default_s']) if LOCAL else oc.default_label(driver)
TOP_SHARE = 0.10          # WS-CMA-ES gamma
MIN_STD_CLICKS = 0.5


def session_keys(driver, session=None):
    """Setup keys of history session s (see the module doc), in driving order; None when no session is set (whole history)."""
    s = SESSION if session is None else session
    if s is None:
        return None
    run = f'{HISTORY_PREFIX}{s % 3}'
    lo = SESSION_LAPS * (s // 3)
    ev = json.loads((oc._root(driver) / run / 'state.json').read_text())['evals']
    ev = sorted(ev, key=lambda e: e['j'])[lo:lo + SESSION_LAPS]
    if len(ev) < SESSION_LAPS:
        raise ValueError(f'{run} has fewer than {lo + SESSION_LAPS} laps')
    return list(dict.fromkeys(e['key'] for e in ev))


def history_rows(driver):
    """Every distinct setup of the driver's history: {key, x, label_s, run, setup}. The learning-off runs, or one session of them."""
    rows = [r for r in oc.driver_rows(driver) if r['run'].startswith(HISTORY_PREFIX)]
    keys = session_keys(driver)
    if keys is None:
        return rows
    by = {r['key']: r for r in oc.driver_rows(driver)}
    rows = [dict(by[k]) for k in keys]
    if LOCAL:
        lab = _relabel(driver)['labels']
        for r in rows:
            r['label_s'], r['run'] = lab[r['key']], 'local_relabel'
    return rows


def history_best(driver):
    """(ACSetup H*, its label, its row)."""
    from rlsetup.ac.knobs import ACSetup
    rows = [r for r in history_rows(driver) if r['label_s'] is not None]
    r = min(rows, key=lambda r: (r['label_s'], r['key']))
    return ACSetup.from_dict(r['setup']), float(r['label_s']), r


def preload(search, driver):
    """A PolicySearch-family search: every history label known (never driven again), then batch 1 = H* with its known label."""
    from rlsetup.ac.knobs import ACSetup
    for r in history_rows(driver):
        search.labels.setdefault(r['key'], r['label_s'])
        search.setups.setdefault(r['key'], r['setup'])
    s, lab, row = history_best(driver)
    k = s.digest()
    assert k == row['key'] and ACSetup.from_dict(row['setup']).digest() == k
    search.evals.append({'j': 0, 'batch': 1, 'key': k, 'label_s': lab, 'source': 'history_best', 'anchor_key': None,
                         'clicks': None, 'cached_from': row['run']})
    search.log.append({'batch': 1, 'n_new': 0, 'best_s': lab, 'history_best': {'key': k, 'label_s': lab, 'run': row['run']}})
    return s, lab


def cma_stds(driver):
    """Per-knob spread in clicks of the best TOP_SHARE of the drivable history setups (at least MIN_STD_CLICKS)."""
    from rlsetup.ac.knobs import ACSetup
    from .baselines import clicks_of_setup
    rows = sorted([r for r in history_rows(driver) if r['label_s'] is not None], key=lambda r: (r['label_s'], r['key']))
    top = rows[:max(2, int(round(TOP_SHARE * len(rows))))]
    C = np.array([clicks_of_setup(ACSetup.from_dict(r['setup'])) for r in top], float)
    return np.maximum(C.std(0), MIN_STD_CLICKS)


def turbo_history(driver):
    """History laps as TuRBO evals (p in [-1, 1]); j < 0 so they never count toward the budget."""
    from . import problem
    out = []
    for i, r in enumerate(history_rows(driver)):
        p = [float(v) for v in r['x']]
        assert problem.key_of(p) == r['key']
        out.append({'j': -1 - i, 'p': p, 'physical': p, 'key': r['key'], 'label_s': r['label_s'], 'source': 'history',
                    'restart': 0})
    return out


__all__ = ['PREFIX', 'BUDGET', 'SESSION', 'LOCAL', 'session_keys', 'history_default', 'relabel_path', 'history_rows', 'history_best', 'preload', 'cma_stds', 'turbo_history']
