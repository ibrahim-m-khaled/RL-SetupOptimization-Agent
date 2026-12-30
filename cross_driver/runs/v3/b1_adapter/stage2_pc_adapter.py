"""B1 adapter: Attacker s9-s11 from the PC in the frozen stage-2 analysis (Ibrahim's approval, 24 Dec 2026 20:25:36 EET).

Why. Attacker s9, s10 and s11 ran on the PC (departure c; Ibrahim's override, 24 Dec 16:28), each from the PC's own start laps: the
48 setups of the session driven again on the PC under rule clean7 (PC file runs/v3/h48_relabel/attacker_v3_s<s>_clean7.json,
machine DSP000107017L), in folders h48m_<arm>_r<s> (dcsrl.history_start LOCAL_PREFIX). The frozen analysis scripts look for
h48_<arm>_r<s> and compute every session start from the Mac's Attacker labels (dcsrl.relabel). This adapter changes only WHERE the
frozen scripts read these 21 searches and WHICH labels define these three session starts. Every check, statistic, Holm step and
report format is the frozen code's own.

Not changed: scripts/stage2_analysis.py, scripts/stage2_complete.py, scripts/stage2_turbo_t.py, dcsrl/stage2_stats.py and every
other tracked file. They are loaded unchanged (stage2_turbo_t.py loads stage2_complete.py, which loads its own copy of
stage2_analysis.py) and, in that one loaded copy only, four names are replaced while the adapter runs:
  S2.run_dir, SC.run_dir  the 21 Attacker s9-s11 searches -> pc_mirror/search/.../h48m_<arm>_r<s>; every other search -> exactly
                          the path the original functions return (computed by them before anything is replaced)
  S2.session_start        Attacker s9-s11 -> the frozen rule (fastest valid label among the session's 48 history setups, ties by key)
                          on the PC's labels; every other session -> the original function
  S2.RUNS                 only where the frozen main() functions WRITE their reports (out/full15/v3/...), never
                          runs/v3/stage2_analysis.* or runs/v3/stage2_turbo_t_secondary.*; every read goes through run_dir

Analyses (both reported, whatever they show):
  PRIMARY      all 15 sessions: the frozen main() of stage2_analysis.py and of stage2_turbo_t.py, unchanged, confirmatory mode (they
               refuse unless all 90 six-arm searches are complete and paired, and all 105 pass the blind check).
  SENSITIVITY  Attacker s9-s11 left out: 12 sessions, 8 clusters (smallest possible p 1/256 = 0.0039; first Holm threshold
               0.025/6 = 0.0042). The same table rows, stage2_stats.claims, secondaries and TuRBO-T secondary. Never replaces the
               primary analysis.

Pre-checks (any failure = refusal, nothing computed, reasons printed):
  - the frozen files and this adapter, its tests and SPEC_B1.md have the sha256 recorded in FREEZE_B1.json;
  - every mirror file has the sha256 of the PC original, measured on the PC before and after the copy (MANIFEST.json);
  - no Attacker s9-s11 search exists on the Mac under h48_ (a search must not exist under both names);
  - each PC start-lap file: rule clean7, machine DSP000107017L, driver attacker_v3, its session, exactly the session's 48 setup keys
    (dcsrl.history_start.session_keys on the Mac), labels None or finite positive, a finite positive default;
  - arm identity: meta.json variant = the run name for V0, V4, E, R and CMA-ES; state arm = 'TuRBO-T' for TuRBO-T; for TuRBO (no
    meta.json, no arm field) no meta.json, no arm field, a restart field and proposals tagged turbo or design;
  - starting information of all 7 arms per session: the start (key, label) is the PC session start; V0, V4, E and R record the PC
    history (session, local, PC default, 48 setups, drivable count) and one critic data hash; CMA-ES's crash fitness is the PC
    default + 5 s and its per-knob spread is what the dcsrl.history_start.cma_stds rule gives on the PC labels; TuRBO-T's source
    hash is the critic data hash. Not checked: TuRBO's history inside its search.pkl (its start label is checked).

Run on the Mac, after all 105 stage-2 searches have finished and the PC's runs are on the Mac:
    DCSRL_LABEL_RULE=clean7 DCSRL_CAR=configs/car_v3.json <venv python> -B runs/v3/b1_adapter/stage2_pc_adapter.py
    ... --check-only     pre-checks + the blind PASS/FAIL report of the 21 Attacker s9-s11 searches (no outcome printed)
    ... --verify-freeze  compares the files with FREEZE_B1.json
Outputs: out/full15/v3/stage2_analysis.{json,md} and stage2_turbo_t_secondary.{json,md} (the frozen main()s),
         out/sens12/stage2_analysis_sens12.{json,md} and stage2_turbo_t_sens12.{json,md}, out/PROVENANCE.json.
"""
import argparse
import contextlib
import datetime
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MIRROR = HERE / 'pc_mirror'
OUT = HERE / 'out'
FREEZE = HERE / 'FREEZE_B1.json'
PC_DRIVER = 'attacker_v3'
PC_SESSIONS = (9, 10, 11)
PC_MACHINE = 'DSP000107017L'
PC_PREFIX = 'h48m_'
PC_RULE = 'clean7'
CRITIC_ARMS = ('V0', 'V4', 'E', 'R')
CRASH_MARGIN_S = 5.0          # dcsrl/baselines.py CRASH_MARGIN_S (checked in the tests)
TOL = 1e-9
FROZEN = ('scripts/stage2_analysis.py', 'scripts/stage2_complete.py', 'scripts/stage2_turbo_t.py', 'dcsrl/stage2_stats.py',
          'dcsrl/history_start.py', 'dcsrl/relabel.py')
FREEZE_FILES = ('stage2_pc_adapter.py', 'test_stage2_pc_adapter.py', 'SPEC_B1.md')


class Refused(Exception):
    """The adapter refuses: nothing is computed or reported."""


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _lap(x):
    """stage2_analysis.is_lap: a finite positive number, not a bool."""
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def _close(a, b):
    return _lap(a) and _lap(b) and abs(a - b) <= TOL


def load_frozen():
    """stage2_turbo_t.py loaded unchanged; T.SC is its stage2_complete.py and T.S2 the stage2_analysis.py that one loads."""
    spec = importlib.util.spec_from_file_location('stage2_turbo_t', ROOT / 'scripts' / 'stage2_turbo_t.py')
    T = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(T)
    return T


def is_pc(driver, s):
    return driver == PC_DRIVER and int(s) in PC_SESSIONS


def original_paths(T):
    """{(driver, arm, s): path} of the 105 searches, from the frozen functions themselves (call before anything is replaced)."""
    S2, SC = T.S2, T.SC
    out = {}
    for d in S2.DRIVERS:
        for s in S2.SESSIONS:
            for arm in SC.ARMS7:
                p = SC.run_dir(d, arm, s)
                if arm in S2.ARMS and S2.run_dir(d, arm, s) != p:
                    raise Refused(f'{d} {arm} s{s}: the two frozen run_dir functions disagree')
                out[(d, arm, s)] = p
    return out


def pc_dir(T, mirror, driver, arm, s):
    return Path(mirror) / 'search' / driver / 'ac_sf70h_v3' / T.S2.PROTOCOL / f'{PC_PREFIX}{T.SC.ARMS7[arm]}_r{s}'


def session_keys_mac(driver, s):
    """The session's history setup keys in driving order (dcsrl.history_start.session_keys, the PC's ada71f92 code is the same)."""
    from dcsrl import history_start as hs
    return hs.session_keys(driver, s)


def pc_relabel(mirror, s, session_keys=session_keys_mac):
    """The PC's start-lap file of Attacker session s, checked. ValueError on any problem (the frozen callers report it)."""
    p = Path(mirror) / 'h48_relabel' / f'{PC_DRIVER}_s{s}_{PC_RULE}.json'
    if not p.exists():
        raise ValueError(f'{p.name} missing from the mirror')
    t = json.loads(p.read_text())
    bad = []
    if t.get('rule') != PC_RULE:
        bad.append(f"rule {t.get('rule')!r}, not {PC_RULE}")
    if t.get('machine') != PC_MACHINE:
        bad.append(f"machine {t.get('machine')!r}, not {PC_MACHINE}")
    if t.get('driver') != PC_DRIVER or t.get('session') != s:
        bad.append(f"driver/session {t.get('driver')!r}/{t.get('session')!r}")
    if not _lap(t.get('default_s')):
        bad.append(f"default {t.get('default_s')!r}")
    labels = t.get('labels')
    if not isinstance(labels, dict):
        bad.append('no labels')
    else:
        keys = list(session_keys(PC_DRIVER, s))
        if len(keys) != 48 or len(set(keys)) != 48:
            bad.append(f'the session has {len(set(keys))} distinct setups, not 48')
        if set(labels) != set(keys):
            bad.append("the labelled setups are not the session's 48 setups")
        for k, x in labels.items():
            if x is not None and not _lap(x):
                bad.append(f'label of {k} is {x!r}')
    if bad:
        raise ValueError(f'{p.name}: ' + '; '.join(bad))
    return t


def pc_session_start(mirror, s, session_keys=session_keys_mac):
    """(key, label) by the rule of stage2_analysis.session_start, on the PC's labels."""
    t = pc_relabel(mirror, s, session_keys)
    rows = [(t['labels'][k], k) for k in session_keys(PC_DRIVER, s)]
    lab, key = min((x, k) for x, k in rows if x is not None)
    return key, lab


@contextlib.contextmanager
def patched(T, mirror=MIRROR, out_root=None, session_keys=session_keys_mac):
    """Replace S2.run_dir, SC.run_dir, S2.session_start (and S2.RUNS for the reports) in this loaded copy; restored on exit."""
    S2, SC = T.S2, T.SC
    orig = original_paths(T)
    saved = (S2.run_dir, SC.run_dir, S2.session_start, S2.RUNS)
    orig_start = S2.session_start

    def run_dir(driver, arm, s):
        return pc_dir(T, mirror, driver, arm, s) if is_pc(driver, s) else orig[(driver, arm, s)]

    def session_start(driver, s):
        return pc_session_start(mirror, s, session_keys) if is_pc(driver, s) else orig_start(driver, s)

    S2.run_dir, SC.run_dir, S2.session_start = run_dir, run_dir, session_start
    if out_root is not None:
        S2.RUNS = Path(out_root)
    try:
        yield orig
    finally:
        S2.run_dir, SC.run_dir, S2.session_start, S2.RUNS = saved


def mac_duplicates(orig):
    """Attacker s9-s11 folders on the Mac under the frozen h48_ names (the search must come from the PC only)."""
    return [str(p) for (d, arm, s), p in sorted(orig.items(), key=lambda kv: (kv[0][0], kv[0][2], kv[0][1]))
            if is_pc(d, s) and p.exists()]


def manifest_problems(mirror):
    """Every mirror file is listed in MANIFEST.json with the PC original's sha256 (before and after the copy) and matches it."""
    mirror = Path(mirror)
    m = mirror / 'MANIFEST.json'
    if not m.exists():
        return ['pc_mirror/MANIFEST.json missing']
    files = json.loads(m.read_text()).get('files') or {}
    present = {p.relative_to(mirror).as_posix() for p in mirror.rglob('*')
               if p.is_file() and p.name != 'MANIFEST.json' and not p.name.startswith('.')}
    out = [f'{rel}: in the mirror but not in the manifest' for rel in sorted(present - set(files))]
    for rel, f in sorted(files.items()):
        p = mirror / rel
        if not p.exists():
            out.append(f'{rel}: in the manifest but missing')
            continue
        h = sha256(p)
        pc = {str(x).lower() for x in (f.get('pc_sha256_before'), f.get('pc_sha256_after'))}
        if pc != {h} or f.get('mac_sha256') != h:
            out.append(f'{rel}: sha256 differs from the PC original or the copy record')
    return out


def cma_stds_from_labels(labels):
    """The per-knob CMA-ES spread that dcsrl.history_start.cma_stds gives on these labels: the best TOP_SHARE of the drivable
    history setups by (label, key), at least 2, per-knob std of their clicks, floored at MIN_STD_CLICKS."""
    import numpy as np
    from dcsrl import history_start as hs
    from dcsrl import ocd_critic as oc
    from dcsrl.baselines import clicks_of_setup
    from rlsetup.ac.knobs import ACSetup
    by = {r['key']: r for r in oc.driver_rows(PC_DRIVER)}
    rows = sorted((x, k) for k, x in labels.items() if x is not None)
    top = rows[:max(2, int(round(hs.TOP_SHARE * len(rows))))]
    C = np.array([clicks_of_setup(ACSetup.from_dict(by[k]['setup'])) for _, k in top], float)
    return np.maximum(C.std(0), hs.MIN_STD_CLICKS).tolist()


def start_info_problems(T, mirror, s, session_keys=session_keys_mac, cma_stds_fn=cma_stds_from_labels, arms=None):
    """Identical starting information across the arms of PC session s. Reads the start-lap file and, per run, the start row,
    meta.json's critic block, CMA-ES's config and TuRBO-T's source hash; prints nothing."""
    try:
        t = pc_relabel(mirror, s, session_keys)
        key, lab = pc_session_start(mirror, s, session_keys)
    except ValueError as e:
        return [f's{s}: {e}']
    out, hashes = [], {}
    n_drv = sum(x is not None for x in t['labels'].values())
    want = {'runs': ['local_relabel'], 'session': s, 'local': True, 'n_setups': 48, 'n_drivable': n_drv}
    for arm in arms or T.SC.ARMS7:
        rd = pc_dir(T, mirror, PC_DRIVER, arm, s)
        try:
            state = json.loads((rd / 'state.json').read_bytes())
        except (OSError, ValueError) as e:
            out.append(f's{s} {arm}: state.json unreadable ({type(e).__name__})')
            continue
        first = [e for e in state.get('evals') or [] if e.get('source') == 'history_best']
        if len(first) != 1 or first[0].get('key') != key or not _close(first[0].get('label_s'), lab):
            out.append(f's{s} {arm}: the start is not the PC session start')
        meta_p = rd / 'meta.json'
        if arm in CRITIC_ARMS or arm == 'CMA':           # arm identity (critic session, 24 Dec: V4 and E folders swapped)
            try:
                variant = json.loads(meta_p.read_text()).get('variant')
            except (OSError, ValueError, AttributeError):
                variant = None
            if variant != T.SC.ARMS7[arm]:
                out.append(f's{s} {arm}: meta.json variant is {variant!r}, not {T.SC.ARMS7[arm]!r}')
        elif arm == 'TuRBO-T' and state.get('arm') != 'TuRBO-T':
            out.append(f"s{s} TuRBO-T: state arm is {state.get('arm')!r}, not 'TuRBO-T'")
        elif arm == 'TuRBO':                             # no meta.json and no arm field: structure only
            srcs = {e.get('source') for e in state.get('evals') or [] if e.get('source') != 'history_best'}
            if meta_p.exists() or 'arm' in state or 'restart' not in state or not srcs <= {'turbo', 'design'}:
                out.append(f's{s} TuRBO: the folder does not hold a TuRBO run (meta.json, arm, restart or proposal sources)')
        if arm in CRITIC_ARMS:
            try:
                crit = json.loads((rd / 'meta.json').read_text())['critic']
                hist = crit['history']
            except (OSError, ValueError, KeyError, TypeError):
                out.append(f's{s} {arm}: no critic history block in meta.json')
                continue
            out += [f's{s} {arm}: history {k} is {hist.get(k)!r}, expected {v!r}' for k, v in want.items() if hist.get(k) != v]
            if not _close(hist.get('default_s'), t['default_s']):
                out.append(f's{s} {arm}: history default is not the PC default')
            if (state.get('critic') or {}).get('data_hash') != crit.get('data_hash'):
                out.append(f's{s} {arm}: state and meta.json record different critic data hashes')
            hashes[arm] = crit.get('data_hash')
        if arm == 'CMA':
            cfg = state.get('config') or {}
            if not _close(cfg.get('crash_fitness'), t['default_s'] + CRASH_MARGIN_S):
                out.append(f's{s} CMA: crash fitness is not the PC default + {CRASH_MARGIN_S} s')
            if cma_stds_fn is not None:
                w, g = cma_stds_fn(t['labels']), cfg.get('cma_stds')
                if not (isinstance(g, list) and len(g) == len(w) and all(_close(a, b) for a, b in zip(g, w))):
                    out.append(f's{s} CMA: the per-knob spread is not the one the PC labels give')
        if arm == 'TuRBO-T':
            hashes['TuRBO-T source'] = (state.get('sources') or {}).get('hash')
    if hashes and (len(set(hashes.values())) != 1 or None in hashes.values()):
        out.append(f's{s}: the critic data hashes and the TuRBO-T source hash are not one value')
    return out


def analysis_block(T, table):
    """'primary' and 'secondary' exactly as stage2_analysis.main builds them (checked against its own output on every run)."""
    st = T.st
    out = {'primary': st.claims(table, 'g48', 'V4'),
           'secondary': {'g16_V4': st.claims(table, 'g16', 'V4'), 'g48_E_in_place_of_V4': st.claims(table, 'g48', 'E')}}
    keys = sorted(table)
    cl = [st.cluster_of(d, s) for d, s in keys]
    dvr = [table[k]['V4']['g48'] - table[k]['R']['g48'] for k in keys]
    out['secondary']['V4_minus_R_g48'] = {**st.flip_test(dvr, cl), **st.describe(dvr, [f'{d}|s{s}' for d, s in keys], cl)}
    return out


def turbo_t_block(T, table, xrows):
    """The blocks of stage2_turbo_t.main (checked against its own output on every run). Call inside patched()."""
    return {'g48': T.secondary(table, xrows, 'g48'), 'g16': T.secondary(table, xrows, 'g16'),
            'valid_shares48': T.valid_shares(table, xrows),
            'turbo_t': {f'{d}|s{s}': T.xfer_details(d, s) for d, s in sorted(xrows)}}


def analysis_md(T, out, n_sessions):
    """The report lines of stage2_analysis.main."""
    S2, st = T.S2, T.st
    lines = [f"# Stage-2 analysis: {out['mode']}", f"git {out['git']}", f"sessions {n_sessions}; problems: {out['problems'] or 'none'}",
             '']
    prim = out['primary']
    for c in st.CLAIMS:
        h = prim['holm'][c]
        lines.append(S2.fmt_claim(c, prim['claims'][c]) + f"  | Holm rank {h['rank']}, threshold {h['threshold']:.4f}, "
                     f"{'REJECTED (claim shown)' if h['rejected'] else 'not rejected (claim not shown; not evidence of no effect)'}")
    lines += ['', '## Secondary (unadjusted, never claims)', S2.fmt_claim('V4 - R (g48)', out['secondary']['V4_minus_R_g48'])]
    for name, block in (('g16, V4', out['secondary']['g16_V4']), ('g48, E in place of V4', out['secondary']['g48_E_in_place_of_V4'])):
        for c, v in block['claims'].items():
            lines.append(S2.fmt_claim(f'{name}: {c}', v))
    return lines


def turbo_t_md(T, out, n_sessions):
    """The report lines of stage2_turbo_t.main."""
    S2 = T.S2
    lines = [f"# TuRBO-T analysis: {out['mode']}", 'SECONDARY: outside Holm, never significant, never a claim. '
             'TuRBO-T - TuRBO compares two algorithm variants (five changes together); not attributed to the extra laps alone.',
             f"git {out['git']}", f"sessions {n_sessions}; problems: {out['problems'] or 'none'}", '']
    for metric in ('g48', 'g16'):
        for name, c in out[metric]['comparisons'].items():
            lines.append(S2.fmt_claim(f'{metric} {name}', c))
    lines += ['', 'Required wording (amendment 4 item 4): ' + (' | '.join(out['g48']['required_sentences']) or 'none')]
    lines.append('Valid shares (first 48 new setups): ' + ', '.join(f'{k} {v:.2f}' for k, v in out['valid_shares48'].items()))
    return lines


def _write(path, obj, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=str))
    path.with_suffix('.md').write_text('\n'.join(lines) + '\n')


def _same(a, b):
    return json.loads(json.dumps(a, default=str)) == json.loads(json.dumps(b, default=str))


def freeze_problems():
    if not FREEZE.exists():
        return ['FREEZE_B1.json missing: the adapter is not frozen']
    fr = json.loads(FREEZE.read_text())
    out = [f'{n}: sha256 differs from FREEZE_B1.json' for n, h in fr['adapter_files'].items() if sha256(HERE / n) != h]
    out += [f'{f}: sha256 differs from FREEZE_B1.json' for f, h in fr['frozen_files'].items() if sha256(ROOT / f) != h]
    return out


def pre_checks(T, mirror, session_keys, cma_stds_fn, check_manifest, check_freeze):
    probs = freeze_problems() if check_freeze else []
    if T.S2.jobs.LABEL_RULE != 'clean7':
        probs.append('run with DCSRL_LABEL_RULE=clean7')
    if check_manifest:
        probs += manifest_problems(mirror)
    probs += [f'{p}: an Attacker s9-s11 search exists on the Mac under h48_ (it must come from the PC only)'
              for p in mac_duplicates(original_paths(T))]
    for s in PC_SESSIONS:
        probs += start_info_problems(T, mirror, s, session_keys, cma_stds_fn)
    return probs


def run(mirror=MIRROR, out=OUT, session_keys=session_keys_mac, cma_stds_fn=cma_stds_from_labels, check_manifest=True,
        check_freeze=True, T=None):
    """Both analyses. Raises Refused (pre-checks, self-check) or SystemExit (the frozen main()s' own refusals)."""
    T = T or load_frozen()
    probs = pre_checks(T, mirror, session_keys, cma_stds_fn, check_manifest, check_freeze)
    if probs:
        raise Refused('pre-checks failed:\n  ' + '\n  '.join(probs))
    out = Path(out)
    full = out / 'full15'
    with patched(T, mirror, out_root=full, session_keys=session_keys):
        argv = sys.argv
        sys.argv = [str(ROOT / 'scripts' / 'stage2_analysis.py')]
        try:
            T.S2.main()                                    # frozen, confirmatory
        finally:
            sys.argv = argv
        T.main([])                                         # frozen TuRBO-T secondary, confirmatory
        table, xrows, problems = T.build(T.S2.DRIVERS, T.S2.SESSIONS, True)
        w_a = json.loads((full / 'v3' / 'stage2_analysis.json').read_text())
        w_t = json.loads((full / 'v3' / 'stage2_turbo_t_secondary.json').read_text())
        mine_a, mine_t = analysis_block(T, table), turbo_t_block(T, table, xrows)
        if not (_same(mine_a['primary'], w_a['primary']) and _same(mine_a['secondary'], w_a['secondary'])
                and all(_same(mine_t[k], w_t[k]) for k in mine_t)):
            raise Refused('self-check failed: the rebuilt blocks differ from the frozen main() output; no sensitivity analysis')
        drop = {(PC_DRIVER, s) for s in PC_SESSIONS}
        t12 = {k: v for k, v in table.items() if k not in drop}
        x12 = {k: v for k, v in xrows.items() if k not in drop}
        git = T.S2.git_state()
        mode = ('SENSITIVITY (B1): Attacker s9-s11 left out, 12 sessions, 8 clusters; reported whatever it shows; '
                'the 15-session analysis is primary')
        a12 = {'mode': mode, 'git': git, 'sessions': [f'{d}|s{s}' for d, s in sorted(t12)], 'arms': T.S2.ARMS, 'problems': problems,
               'runs': {f'{d}|s{s}|{arm}': t12[(d, s)][arm] for d, s in sorted(t12) for arm in T.S2.ARMS}, **analysis_block(T, t12)}
        tt12 = {'mode': mode + '; SECONDARY', 'git': git, 'sessions': a12['sessions'], 'problems': problems,
                **turbo_t_block(T, t12, x12)}
    _write(out / 'sens12' / 'stage2_analysis_sens12.json', a12, analysis_md(T, a12, len(t12)))
    _write(out / 'sens12' / 'stage2_turbo_t_sens12.json', tt12, turbo_t_md(T, tt12, len(x12)))
    written = sorted(p for p in out.rglob('*') if p.is_file() and p.name != 'PROVENANCE.json')
    prov = {'time': datetime.datetime.now().astimezone().isoformat(timespec='seconds'), 'git': git,
            'adapter_files': {n: sha256(HERE / n) for n in FREEZE_FILES if (HERE / n).exists()},
            'frozen_files': {f: sha256(ROOT / f) for f in FROZEN},
            'manifest_sha256': sha256(Path(mirror) / 'MANIFEST.json') if (Path(mirror) / 'MANIFEST.json').exists() else None,
            'outputs': {p.relative_to(out).as_posix(): sha256(p) for p in written},
            'n_sessions': {'primary': len(table), 'sensitivity': len(t12)}}
    (out / 'PROVENANCE.json').write_text(json.dumps(prov, indent=1))
    return {'table': table, 'xrows': xrows, 'sens12': a12, 'turbo_t_sens12': tt12, 'provenance': prov}


def check_only(mirror=MIRROR, session_keys=session_keys_mac, cma_stds_fn=cma_stds_from_labels, T=None):
    """Pre-checks without the freeze, and the blind PASS/FAIL report of the 21 Attacker s9-s11 searches. Prints no outcome."""
    T = T or load_frozen()
    probs = pre_checks(T, mirror, session_keys, cma_stds_fn, check_manifest=True, check_freeze=False)
    with patched(T, mirror, session_keys=session_keys):
        lines, ok = T.SC.report(T.SC.check_all((PC_DRIVER,), PC_SESSIONS))
    return probs, lines, ok


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--check-only', action='store_true')
    ap.add_argument('--verify-freeze', action='store_true')
    a = ap.parse_args(argv)
    if a.verify_freeze:
        probs = freeze_problems()
        print('\n'.join(probs) if probs else 'FREEZE OK')
        return 1 if probs else 0
    if a.check_only:
        probs, lines, ok = check_only()
        print('\n'.join(['pre-checks: ' + ('none failed' if not probs else 'FAILED')] + ['  ' + p for p in probs] + lines))
        return 0 if ok and not probs else 1
    try:
        res = run()
    except Refused as e:
        print(f'B1 adapter refused: {e}')
        return 1
    print(f"wrote {OUT}: primary {res['provenance']['n_sessions']['primary']} sessions, sensitivity "
          f"{res['provenance']['n_sessions']['sensitivity']} sessions")
    return 0


if __name__ == '__main__':
    sys.exit(main())
