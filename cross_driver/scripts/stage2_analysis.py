"""Stage-2 confirmatory analysis (runs/v3/rl_fix_prereg.md amendments 2-3), written and tested before any stage-2 search exists
(23 Dec 2026). The statistics are in dcsrl/stage2_stats.py (tests/test_stage2_stats.py); this script loads and validates the searches.

    DCSRL_LABEL_RULE=clean7 python scripts/stage2_analysis.py                     # the confirmatory analysis: s7-s11, 3 drivers, 6 arms
    DCSRL_LABEL_RULE=clean7 python scripts/stage2_analysis.py --exploratory --drivers real_a_v3,wide_v3 --sessions 0,1
                                                                                  # a dry run on stage-1 data: EXPLORATORY, never a claim

Confirmatory mode refuses to run unless all 90 searches (5 sessions x 3 drivers x 6 arms) are complete (48 new setups each) under
clean7-v1, every arm of a session starts from the same setup with the same label, and the pre-registered sessions and arms are used.
Output: runs/v3/stage2_analysis.json and .md (confirmatory), or runs/v3/diag/stage2_dryrun_<drivers>_<sessions>.json/.md
(exploratory). Each claim is reported with its mean paired difference, per-session and per-cluster values, sign counts per driver,
the bootstrap interval (descriptive, probably too narrow), the exact sign-flip p and the Holm decision; "not shown" is never
reported as "no effect" (amendment 2, point 4). Input hashes and the git state are recorded.
"""
import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dcsrl.paths import RUNS, configure  # noqa: E402

configure()
from dcsrl import jobs  # noqa: E402
from dcsrl import stage2_stats as st  # noqa: E402

ARMS = {'V0': 'critic_ppo_history', 'V4': 'critic_ppo_history_obj_rank', 'E': 'critic_ppo_history_obj_rank_frozen',
        'R': 'critic_random_history_obj', 'TuRBO': 'turbo_restart', 'CMA': 'cma'}
DRIVERS = ('attacker_v3', 'real_a_v3', 'wide_v3')
SESSIONS = (7, 8, 9, 10, 11)
PROTOCOL = 'clean7-v1'


def run_dir(driver, arm, s):
    return RUNS / 'search' / driver / 'ac_sf70h_v3' / PROTOCOL / f'h48_{ARMS[arm]}_r{s}'


def is_lap(x):
    """A usable lap label: a finite positive number (not bool). None (invalid setup) is handled by the caller."""
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def check_evals(ev, where):
    """Row checks before any gain is computed (review of b60392d9, 23 Dec: synthetic runs with duplicate keys, a repeat of the start or
    a NaN label passed). Upstream the arms never drive a known key (setup_policy.py:168, critic_search.py:357, baselines.py:94-104,
    turbo_restart.py:69-80) and the clean7 label is a mean of finite positive laps or None (jobs.py:236-237, 275); this re-checks
    the file the claims are computed from. Raises ValueError."""
    js = [e.get('j') for e in ev]
    if any(type(j) is not int for j in js) or len(set(js)) != len(js):
        raise ValueError(f'{where}: eval indices j are not distinct integers')
    keys = [e.get('key') for e in ev]
    if any(not isinstance(k, str) for k in keys) or len(set(keys)) != len(keys):
        dup = sorted({k for k in keys if keys.count(k) > 1}, key=str)
        raise ValueError(f'{where}: a setup key occurs more than once ({dup[:3]}): a duplicate or a repeat of the start')
    for e in ev:
        x = e.get('label_s')
        if x is not None and not is_lap(x):
            raise ValueError(f"{where}: j {e['j']} label {x!r} is neither None nor a finite positive lap")


def load(driver, arm, s):
    """g16, g48 and the start of one search; raises on anything that would make the pairing or the label rule wrong.
    More than 48 new setups is allowed and only the first 48 by j count (prereg g48): a CMA-ES generation or a critic batch can
    bring fewer than 8 new setups, so the last batch may pass the budget (baseline_search.py:8, critic_search.py:106 / step)."""
    rd = run_dir(driver, arm, s)
    p = rd / 'state.json'
    if not p.exists():
        raise FileNotFoundError(f'{driver} {arm} s{s}: no {p}')
    raw = p.read_bytes()
    state = json.loads(raw)
    ev = state['evals']
    where = f'{driver} {arm} s{s}'
    check_evals(ev, where)
    first = [e for e in ev if e.get('source') == 'history_best']
    new = sorted([e for e in ev if e.get('source') != 'history_best'], key=lambda e: e['j'])
    if len(first) != 1:
        raise ValueError(f'{where}: {len(first)} history_best starts')
    if first[0]['j'] != 0 or not is_lap(first[0]['label_s']):
        raise ValueError(f"{where}: the start is not j = 0 with a finite lap ({first[0]['j']}, {first[0]['label_s']!r})")
    if [e['j'] for e in new[:48]] != list(range(1, min(49, len(new) + 1))):
        raise ValueError(f'{where}: new setups are not j = 1..48 in order')
    labels = [e['label_s'] for e in new[:48]]
    out = {'start_key': first[0]['key'], 'start': first[0]['label_s'], 'n_new': len(new), 'complete': len(new) >= 48,
           'n_valid48': sum(x is not None for x in labels), 'sha256': hashlib.sha256(raw).hexdigest()[:16], 'dir': str(rd)}
    out.update(st.gains(out['start'], labels))
    return out


def session_start(driver, s):
    """(key, label) of the clean7 session start: the fastest valid clean7 label among the session's 48 history laps (ties by key), as
    dcsrl.history_start.history_best picks it. Checked against every run's own start (the pairing check alone would pass if every arm
    of a session started from the same wrong setup; Wide s4 shows the old-rule start can differ: 90.91498 vs 90.84014)."""
    from dcsrl import history_start as hs
    from dcsrl import relabel
    rows = [(relabel.label_of(driver, k), k) for k in hs.session_keys(driver, s)]
    lab, key = min((x, k) for x, k in rows if x is not None)
    return key, lab


def git_state():
    try:
        head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(['git', 'status', '--porcelain', '--', 'dcsrl', 'scripts'], cwd=ROOT, capture_output=True,
                                    text=True).stdout.strip())
        return {'head': head, 'dirty_code': dirty}
    except OSError:
        return {'head': None, 'dirty_code': None}


def build_table(drivers, sessions, require_complete):
    table, runs, problems = {}, {}, []
    for d in drivers:
        for s in sessions:
            row = {}
            for arm in ARMS:
                try:
                    r = load(d, arm, s)
                except (FileNotFoundError, ValueError) as e:
                    problems.append(str(e))
                    continue
                if not r['complete']:
                    problems.append(f'{d} {arm} s{s}: incomplete ({r["n_new"]} new setups)')
                    if require_complete:
                        continue
                row[arm] = r
                runs[f'{d}|s{s}|{arm}'] = r
            starts = {(r['start_key'], r['start']) for r in row.values()}
            if len(starts) > 1:
                problems.append(f'{d} s{s}: arms start from different setups or labels {sorted(starts)}')
            elif starts:
                try:
                    want = session_start(d, s)
                except (KeyError, ValueError, FileNotFoundError) as e:
                    problems.append(f'{d} s{s}: the clean7 session start cannot be recomputed ({e})')
                else:
                    (k0, l0), = starts
                    if k0 != want[0] or abs(l0 - want[1]) > 1e-9:
                        problems.append(f'{d} s{s}: runs start from {k0} {l0}, the clean7 session start is {want[0]} {want[1]}')
            if len(row) == len(ARMS):
                table[(d, s)] = row
            else:
                problems.append(f'{d} s{s}: arms missing {sorted(set(ARMS) - set(row))}')
    return table, runs, problems


def fmt_claim(name, c):
    if 'iut_components' in c:
        parts = '; '.join(f"vs {b}: mean {v['mean']:+.3f} s, p {v['p']:.4f}, clusters {[round(x, 3) for x in v['cluster_sums']]}"
                          for b, v in c['iut_components'].items())
        return f"{name}: p (IUT) {c['p']:.4f}; {parts}"
    return (f"{name}: mean {c['mean']:+.3f}, p {c['p']:.4f} ({c['n_patterns']} patterns), cluster sums "
            f"{[round(x, 3) for x in c['cluster_sums']]} (sizes {c['cluster_sizes']}), signs {c['signs_by_driver']}, "
            f"bootstrap 95 % (descriptive) {[round(x, 3) for x in c['bootstrap95_descriptive']]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exploratory', action='store_true', help='dry run on other sessions or drivers; never a claim')
    ap.add_argument('--drivers', default=','.join(DRIVERS))
    ap.add_argument('--sessions', default=','.join(map(str, SESSIONS)))
    a = ap.parse_args()
    if jobs.LABEL_RULE != 'clean7':
        raise SystemExit('run with DCSRL_LABEL_RULE=clean7')
    drivers = tuple(a.drivers.split(','))
    sessions = tuple(int(x) for x in a.sessions.split(','))
    confirmatory = not a.exploratory
    if confirmatory and (drivers != DRIVERS or sessions != SESSIONS):
        raise SystemExit('the confirmatory analysis uses exactly the pre-registered drivers and sessions; use --exploratory otherwise')
    if a.exploratory and set(sessions) & set(SESSIONS):
        raise SystemExit('exploratory dry runs may not touch the held-out sessions s7-s11')
    table, runs, problems = build_table(drivers, sessions, require_complete=confirmatory)
    if confirmatory and (problems or len(table) != 15):
        raise SystemExit('confirmatory analysis refused:\n  ' + '\n  '.join(problems or [f'{len(table)} complete sessions']))
    out = {'mode': 'CONFIRMATORY' if confirmatory else 'EXPLORATORY (dry run, never a claim)', 'git': git_state(),
           'drivers': drivers, 'sessions': sessions, 'arms': ARMS, 'problems': problems, 'runs': runs,
           'primary': st.claims(table, 'g48', 'V4') if table else None,
           'secondary': {'g16_V4': st.claims(table, 'g16', 'V4') if table else None,
                         'g48_E_in_place_of_V4': st.claims(table, 'g48', 'E') if table else None}}
    if table:
        keys = sorted(table)
        cl = [st.cluster_of(d, s) for d, s in keys]
        dvr = [table[k]['V4']['g48'] - table[k]['R']['g48'] for k in keys]
        out['secondary']['V4_minus_R_g48'] = {**st.flip_test(dvr, cl), **st.describe(dvr, [f'{d}|s{s}' for d, s in keys], cl)}
    tag = 'stage2_analysis' if confirmatory else f"diag/stage2_dryrun_{'-'.join(drivers)}_s{'-'.join(map(str, sessions))}"
    jp = RUNS / 'v3' / f'{tag}.json'
    jp.parent.mkdir(parents=True, exist_ok=True)
    jp.write_text(json.dumps(out, indent=1, default=str))
    lines = [f"# Stage-2 analysis: {out['mode']}", f"git {out['git']}", f"sessions {len(table)}; problems: {problems or 'none'}", '']
    if table:
        prim = out['primary']
        for c in st.CLAIMS:
            h = prim['holm'][c]
            lines.append(fmt_claim(c, prim['claims'][c]) + f"  | Holm rank {h['rank']}, threshold {h['threshold']:.4f}, "
                         f"{'REJECTED (claim shown)' if h['rejected'] else 'not rejected (claim not shown; not evidence of no effect)'}")
        lines += ['', '## Secondary (unadjusted, never claims)', fmt_claim('V4 - R (g48)', out['secondary']['V4_minus_R_g48'])]
        for name, block in (('g16, V4', out['secondary']['g16_V4']), ('g48, E in place of V4', out['secondary']['g48_E_in_place_of_V4'])):
            for c, v in block['claims'].items():
                lines.append(fmt_claim(f'{name}: {c}', v))
    mp = jp.with_suffix('.md')
    mp.write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f'wrote {jp} and {mp}')


if __name__ == '__main__':
    main()
