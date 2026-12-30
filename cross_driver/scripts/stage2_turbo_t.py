"""TuRBO-T secondary analysis (runs/v3/rl_fix_prereg.md, amendment 4 item 4), written and tested on synthetic data
(tests/test_stage2_turbo_t.py) before any stage-2 search exists (23 Dec 2026).

SECONDARY: outside Holm's family, never called significant, never a claim. The six-arm analysis (scripts/stage2_analysis.py,
dcsrl/stage2_stats.py) is not changed: this script imports its loader, row checks and statistics.

TuRBO-T - TuRBO compares two algorithm variants. TuRBO-T changes five things together (the other drivers' laps, a learned noise
variance, the centre and the success threshold at the target's best measured lap, each target setup counted once), so no difference
is attributed to the other drivers' laps alone.

    DCSRL_LABEL_RULE=clean7 python scripts/stage2_turbo_t.py      # refuses unless all 105 stage-2 searches pass stage2_complete.py
    DCSRL_LABEL_RULE=clean7 python scripts/stage2_turbo_t.py --exploratory --drivers real_a_v3,wide_v3 --sessions 0,1
                                                                  # a dry run on the dev searches: EXPLORATORY, never a claim
Output: runs/v3/stage2_turbo_t_secondary.json and .md, or runs/v3/diag/stage2_turbo_t_dryrun_<drivers>_<sessions>.json/.md.
"""
import argparse
import contextlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / f'{name}.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


SC = _load('stage2_complete')         # the blind completeness check; it holds the six-arm analysis module as SC.S2
S2 = SC.S2
st = S2.st                            # dcsrl.stage2_stats, unchanged

ALPHA = 0.025
COMPARISONS = (('V4 - TuRBO-T', 'V4', 'TuRBO-T'), ('E - TuRBO-T', 'E', 'TuRBO-T'), ('TuRBO-T - TuRBO', 'TuRBO-T', 'TuRBO'))
CAVEAT_MEAN = ("V4 did not beat TuRBO-T, a TuRBO variant that also receives the other drivers' laps that V4's critic learns from "
               "(the baselines of C4 and C5 do not receive them); TuRBO-T also changes the noise, the centre, the success threshold and "
               "the duplicate handling, so this does not identify where V4's advantage over TuRBO comes from.")
CAVEAT_P = "an advantage of V4 over TuRBO-T, the TuRBO variant that also receives the other drivers' laps, was not shown."


@contextlib.contextmanager
def _with_xfer_arm():
    """S2.load finds a run through S2.ARMS; TuRBO-T is added for the call and removed afterwards, so the six-arm table is never
    built with it."""
    S2.ARMS['TuRBO-T'] = SC.XFER
    try:
        yield
    finally:
        S2.ARMS.pop('TuRBO-T', None)


def load_xfer(driver, s):
    """The same row checks, start rule, completeness and gains as the six arms (S2.load)."""
    with _with_xfer_arm():
        return S2.load(driver, 'TuRBO-T', s)


def xfer_details(driver, s):
    """Descriptive TuRBO-T facts: source setups among the first 48 new setups, and per-batch GP noise and fit time."""
    state = json.loads((SC.run_dir(driver, 'TuRBO-T', s) / 'state.json').read_bytes())
    new = sorted([e for e in state['evals'] if e.get('source') != 'history_best'], key=lambda e: e['j'])[:48]
    gp = [b.get('gp') or {} for b in state.get('batches') or []]
    return {'source_picks48': sum(bool(e.get('source_drivers')) for e in new),
            'noise_s2': [g.get('noise_s2') for g in gp if g], 'fit_s': [g.get('fit_s') for g in gp if g]}


def secondary(table, xrows, metric='g48'):
    """table: the six-arm table {(driver, s): {arm: row}} (S2.build_table); xrows: {(driver, s): TuRBO-T row (load_xfer)}.
    Pure: returns the three secondary comparisons with the primary comparisons' statistics, and the wording rules of amendment 4."""
    keys = sorted(table)
    if sorted(xrows) != keys:
        raise ValueError('TuRBO-T rows and the six-arm table cover different sessions')
    rows = {k: {**table[k], 'TuRBO-T': xrows[k]} for k in keys}
    sessions = [f'{d}|s{s}' for d, s in keys]
    clusters = [st.cluster_of(d, s) for d, s in keys]
    out = {'metric': metric, 'label': 'SECONDARY (outside Holm, never significant, never a claim)', 'n_sessions': len(keys),
           'n_clusters': len(set(clusters)), 'comparisons': {}}
    for name, a, b in COMPARISONS:
        d = [rows[k][a][metric] - rows[k][b][metric] for k in keys]
        out['comparisons'][name] = {**st.flip_test(d, clusters), **st.describe(d, sessions, clusters)}
    v = out['comparisons']['V4 - TuRBO-T']
    out['wording'] = {'mean_V4_minus_TuRBO_T_not_above_0': v['mean'] <= 0, 'p_V4_minus_TuRBO_T_above_alpha': v['p'] > ALPHA}
    out['required_sentences'] = ([CAVEAT_MEAN] if out['wording']['mean_V4_minus_TuRBO_T_not_above_0'] else []) + \
                                ([CAVEAT_P] if out['wording']['p_V4_minus_TuRBO_T_above_alpha'] else [])
    return out


def valid_shares(table, xrows):
    """Descriptive: mean share of valid setups among the first 48 new setups, per arm."""
    keys = sorted(table)
    arms = list(next(iter(table.values()))) + ['TuRBO-T'] if keys else []
    rows = {k: {**table[k], 'TuRBO-T': xrows[k]} for k in keys}
    return {a: sum(rows[k][a]['n_valid48'] for k in keys) / (48. * len(keys)) for a in arms}


def build(drivers, sessions, confirmatory):
    """Everything the report needs; raises SystemExit with the reasons if the data are not complete and paired."""
    if confirmatory:
        res = SC.check_all(drivers, sessions)
        lines, ok = SC.report(res)
        if not ok or len(res) != SC.N_EXPECTED:
            raise SystemExit('TuRBO-T analysis refused: the blind completeness check does not pass for all 105 searches:\n  '
                             + '\n  '.join(x for x in lines if not x.startswith('PASS')))
    table, _, problems = S2.build_table(drivers, sessions, require_complete=confirmatory)
    xrows, xprob = {}, []
    for k in sorted(table):
        try:
            r = load_xfer(*k)
        except (FileNotFoundError, ValueError) as e:
            xprob.append(str(e))
            continue
        if confirmatory and not r['complete']:
            xprob.append(f'{k[0]} TuRBO-T s{k[1]}: incomplete')
            continue
        if (r['start_key'], r['start']) != (table[k]['V4']['start_key'], table[k]['V4']['start']):
            xprob.append(f'{k[0]} s{k[1]}: TuRBO-T starts from a different setup or label than the six arms')
            continue
        xrows[k] = r
    if confirmatory and (problems or xprob or len(table) != 15 or len(xrows) != 15):
        raise SystemExit('TuRBO-T analysis refused:\n  ' + '\n  '.join(problems + xprob or [f'{len(table)} / {len(xrows)} sessions']))
    table = {k: v for k, v in table.items() if k in xrows}
    return table, xrows, problems + xprob


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--exploratory', action='store_true', help='dry run on the dev searches; never a claim')
    ap.add_argument('--drivers', default=','.join(S2.DRIVERS))
    ap.add_argument('--sessions', default=','.join(map(str, S2.SESSIONS)))
    a = ap.parse_args(argv)
    if S2.jobs.LABEL_RULE != 'clean7':
        raise SystemExit('run with DCSRL_LABEL_RULE=clean7')
    drivers = tuple(a.drivers.split(','))
    sessions = tuple(int(x) for x in a.sessions.split(','))
    confirmatory = not a.exploratory
    if confirmatory and (drivers != S2.DRIVERS or sessions != S2.SESSIONS):
        raise SystemExit('the stage-2 analysis uses exactly the pre-registered drivers and sessions; use --exploratory otherwise')
    if a.exploratory and set(sessions) & set(S2.SESSIONS):
        raise SystemExit('exploratory dry runs may not touch the held-out sessions s7-s11')
    table, xrows, problems = build(drivers, sessions, confirmatory)
    out = {'mode': 'SECONDARY, stage 2' if confirmatory else 'EXPLORATORY (dry run, never a claim)', 'git': S2.git_state(),
           'drivers': drivers, 'sessions': sessions, 'problems': problems,
           'g48': secondary(table, xrows, 'g48') if table else None, 'g16': secondary(table, xrows, 'g16') if table else None,
           'valid_shares48': valid_shares(table, xrows) if table else None,
           'turbo_t': {f'{d}|s{s}': xfer_details(d, s) for d, s in sorted(xrows)}}
    tag = 'stage2_turbo_t_secondary' if confirmatory else \
        f"diag/stage2_turbo_t_dryrun_{'-'.join(drivers)}_s{'-'.join(map(str, sessions))}"
    jp = S2.RUNS / 'v3' / f'{tag}.json'
    jp.parent.mkdir(parents=True, exist_ok=True)
    jp.write_text(json.dumps(out, indent=1, default=str))
    lines = [f"# TuRBO-T analysis: {out['mode']}", 'SECONDARY: outside Holm, never significant, never a claim. '
             'TuRBO-T - TuRBO compares two algorithm variants (five changes together); not attributed to the extra laps alone.',
             f"git {out['git']}", f"sessions {len(xrows)}; problems: {problems or 'none'}", '']
    for metric in ('g48', 'g16'):
        if out[metric]:
            for name, c in out[metric]['comparisons'].items():
                lines.append(S2.fmt_claim(f'{metric} {name}', c))
    if out['g48']:
        lines += ['', 'Required wording (amendment 4 item 4): ' + (' | '.join(out['g48']['required_sentences']) or 'none')]
        lines.append('Valid shares (first 48 new setups): ' + ', '.join(f'{k} {v:.2f}' for k, v in out['valid_shares48'].items()))
    mp = jp.with_suffix('.md')
    mp.write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f'wrote {jp} and {mp}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
