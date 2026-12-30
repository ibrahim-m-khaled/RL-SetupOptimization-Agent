"""Blind completeness check of the 105 stage-2 searches (runs/v3/rl_fix_prereg.md, amendment 4 items 2 and 5). Written and tested on
synthetic data (tests/test_stage2_turbo_t.py) before any stage-2 search exists (23 Dec 2026).

It opens the searches' state files but prints only PASS or FAIL per search, with reason codes: never a lap time, a key, a pick, a
gain or a valid share. Amendment 4 item 5: nobody reads stage-2 outcomes until all 105 searches have finished.

    DCSRL_LABEL_RULE=clean7 python scripts/stage2_complete.py                       # all 105 (once the PC's runs are on this machine)
    DCSRL_LABEL_RULE=clean7 python scripts/stage2_complete.py --drivers attacker_v3  # the Mac's 35

Checks for every search (5 sessions x 3 drivers x 7 arms: the six of amendment 1 and TuRBO-T):
  - the state file exists and parses;
  - eval rows are well formed (scripts/stage2_analysis.check_evals: distinct j and keys, labels None or finite positive);
  - exactly one history_best start, at j = 0, with a finite lap;
  - at least 48 new setups, j = 1..48 in order;
  - the start is the clean7 session start (scripts/stage2_analysis.session_start, by key), and all 7 arms of the session start
    from the same setup with the same label.
Mechanical-failure criteria:
  - V0, V4, E, R: every logged actor update within the KL cap after back-tracking (when the run has a cap), and finite actor outputs
    (proposal means and spreads, loss, KL). Prereg Stage 1 section and amendment 1 point 1.
  - TuRBO-T: the source data hash equals the V4 critic data hash recorded at its start and the one in V4's meta.json of the same
    driver and session; every GP fit is finite. Amendment 4 item 2.
Not checkable here: a restart caused by a bug (the run logs say so; amendment 4 item 2) and exit codes (queue progress files).
Exit code 0 only if every checked search passes.
"""
import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location('stage2_analysis', ROOT / 'scripts' / 'stage2_analysis.py')
S2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S2)          # the six-arm analysis, imported unchanged

XFER = 'xfer_turbo'                   # TuRBO-T's run name (dcsrl/turbo_transfer.py RUN_NAME)
ARMS7 = {**S2.ARMS, 'TuRBO-T': XFER}
CRITIC_ARMS = ('V0', 'V4', 'E', 'R')
N_EXPECTED = len(S2.DRIVERS) * len(S2.SESSIONS) * len(ARMS7)      # 105


def run_dir(driver, arm, s):
    return S2.RUNS / 'search' / driver / 'ac_sf70h_v3' / S2.PROTOCOL / f'h48_{ARMS7[arm]}_r{s}'


def _finite_numbers(x):
    """True if every number inside x (nested dicts and lists; None and bools ignored) is finite."""
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return True
    if isinstance(x, (int, float)):
        return math.isfinite(x)
    if isinstance(x, dict):
        return all(_finite_numbers(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return all(_finite_numbers(v) for v in x)
    return True


def _critic_codes(state):
    codes = []
    cap = float((state.get('config') or {}).get('max_kl') or 0.)
    for entry in state.get('log') or []:
        if not entry.get('updated'):
            continue
        if not _finite_numbers({k: entry.get(k) for k in ('kl', 'loss', 'mean_clicks', 'std_clicks')}):
            codes.append('non_finite_actor')
        elif cap > 0 and entry.get('kl') is not None and entry['kl'] > cap * (1 + 1e-9) + 1e-12:
            codes.append('kl_above_cap')
    for entry in state.get('log') or []:          # the actor's proposal distribution is logged for every batch, updated or not
        if not _finite_numbers({k: entry.get(k) for k in ('mean_clicks', 'std_clicks')}):
            codes.append('non_finite_actor')
    return sorted(set(codes))


def _v4_meta_hash(driver, s):
    p = run_dir(driver, 'V4', s) / 'meta.json'
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())['critic']['data_hash']
    except (KeyError, TypeError, ValueError):
        return None


def _xfer_codes(state, driver, s):
    codes = []
    src = state.get('sources') or {}
    h, rec = src.get('hash'), src.get('v4_hash')
    meta = _v4_meta_hash(driver, s)
    if not h:
        codes.append('no_source_hash')
    else:
        if rec is not None and rec != h:
            codes.append('source_hash_mismatch_recorded')
        if meta is None:
            codes.append('v4_meta_hash_unavailable')
        elif meta != h:
            codes.append('source_hash_mismatch_v4_meta')
    if not all(_finite_numbers(b.get('gp')) for b in state.get('batches') or []):
        codes.append('non_finite_gp')
    return codes


def check_search(driver, arm, s):
    """(codes, start) for one search; codes = [] means PASS. start = (key, label) for the cross-arm check; never printed."""
    p = run_dir(driver, arm, s) / 'state.json'
    if not p.exists():
        return ['missing'], None
    try:
        state = json.loads(p.read_bytes())
        ev = state['evals']
    except (ValueError, KeyError, TypeError):
        return ['unreadable'], None
    codes = []
    try:
        S2.check_evals(ev, f'{driver} {arm} s{s}')
    except (ValueError, KeyError, TypeError):
        codes.append('bad_rows')
    first = [e for e in ev if e.get('source') == 'history_best']
    start = None
    if len(first) != 1:
        codes.append('not_one_start')
    elif first[0].get('j') != 0 or not S2.is_lap(first[0].get('label_s')):
        codes.append('start_not_j0_lap')
    else:
        start = (first[0].get('key'), first[0]['label_s'])
    new = [e for e in ev if e.get('source') != 'history_best']
    js = sorted(e['j'] for e in new if type(e.get('j')) is int)
    if len(new) < 48:
        codes.append('incomplete')
    elif js[:48] != list(range(1, 49)):
        codes.append('new_not_j1_to_48')
    if arm in CRITIC_ARMS:
        codes += _critic_codes(state)
    if arm == 'TuRBO-T':
        codes += _xfer_codes(state, driver, s)
    return sorted(set(codes)), start


def check_all(drivers=S2.DRIVERS, sessions=S2.SESSIONS):
    """{(driver, s, arm): [codes]} over every expected search of the given drivers and sessions."""
    out = {}
    for d in drivers:
        for s in sessions:
            starts = {}
            for arm in ARMS7:
                codes, start = check_search(d, arm, s)
                out[(d, s, arm)] = codes
                if start is not None:
                    starts[arm] = start
            if len(set(starts.values())) > 1:
                for arm in starts:
                    out[(d, s, arm)] = sorted(set(out[(d, s, arm)]) | {'start_differs_between_arms'})
            if starts:
                try:
                    want_key, _ = S2.session_start(d, s)
                except (KeyError, ValueError, FileNotFoundError, SystemExit):
                    want_key = None
                for arm, (k, _) in starts.items():
                    if want_key is None:
                        out[(d, s, arm)] = sorted(set(out[(d, s, arm)]) | {'session_start_unavailable'})
                    elif k != want_key:
                        out[(d, s, arm)] = sorted(set(out[(d, s, arm)]) | {'start_not_session_start'})
    return out


def report(results):
    """Lines that name the search and its reason codes only (blind by construction)."""
    lines = [f"{'PASS' if not c else 'FAIL'} {d} s{s} {arm}" + (f": {', '.join(c)}" if c else '')
             for (d, s, arm), c in sorted(results.items())]
    n_pass = sum(not c for c in results.values())
    lines.append(f'{n_pass} of {len(results)} searches pass')
    return lines, n_pass == len(results)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--drivers', default=','.join(S2.DRIVERS))
    ap.add_argument('--sessions', default=','.join(map(str, S2.SESSIONS)))
    a = ap.parse_args(argv)
    if S2.jobs.LABEL_RULE != 'clean7':
        raise SystemExit('run with DCSRL_LABEL_RULE=clean7')
    results = check_all(tuple(a.drivers.split(',')), tuple(int(x) for x in a.sessions.split(',')))
    lines, ok = report(results)
    print('\n'.join(lines))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
