"""Tests of the B1 adapter (stage2_pc_adapter.py), 24 Dec 2026.

Synthetic: the frozen scripts on the original layout (all 105 searches under h48_) and the adapter on the same data with the 21
Attacker s9-s11 searches moved to the mirror under h48m_ must give the same reports, apart from those 21 folder paths; the unaffected
sessions' rows must not depend on the PC data; the sensitivity analysis must be stage2_stats.claims on the 12 other sessions; every
refusal case must refuse.
Real data (B1_REAL=1, read only, views logged in runs/v3/monitor/VIEW_LOG.md): the adapter reads the Mac's Attacker s7 exactly as
the frozen code does, the CMA-ES spread rule reproduces the Mac's s7 run, and the PC's s9 runs start from the PC session start.

    cd <worktree> && DCSRL_LABEL_RULE=clean7 DCSRL_CAR=configs/car_v3.json <venv python> -B -m pytest -q -p no:cacheprovider \
        runs/v3/b1_adapter/test_stage2_pc_adapter.py
"""
import importlib.util
import json
import math
import os
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
HASH = 'h_v4_data'
DEFAULT = 89.0
KEYS = ['k0'] + [f'h{i}' for i in range(1, 48)]          # the synthetic session's 48 history setups; k0 is the fastest on the PC
STDS = [0.5 + 0.01 * i for i in range(15)]
NAMES = {'V0': 'critic_ppo_history', 'V4': 'critic_ppo_history_obj_rank', 'E': 'critic_ppo_history_obj_rank_frozen',
         'R': 'critic_random_history_obj', 'TuRBO': 'turbo_restart', 'CMA': 'cma', 'TuRBO-T': 'xfer_turbo'}


def _load_adapter():
    spec = importlib.util.spec_from_file_location('stage2_pc_adapter', HERE / 'stage2_pc_adapter.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


A = _load_adapter()


def session_keys(driver, s):
    return list(KEYS)


def cma_ok(labels):
    return list(STDS)


@pytest.fixture()
def T(tmp_path, monkeypatch):
    m = A.load_frozen()
    root = tmp_path / 'mac'
    monkeypatch.setattr(m.S2, 'RUNS', root)
    monkeypatch.setattr(m.S2, 'session_start', lambda d, s: ('k0', 88.0))     # no history in the synthetic tree
    monkeypatch.setattr(m.S2.jobs, 'LABEL_RULE', 'clean7')
    m.root, m.mirror, m.out = root, tmp_path / 'mirror', tmp_path / 'out'
    return m


def gain(arm, d, s):
    base = {'V0': 0.10, 'V4': 0.30, 'E': 0.25, 'R': 0.15, 'TuRBO': 0.20, 'CMA': 0.12, 'TuRBO-T': 0.25}[arm]
    shift = {'attacker_v3': 0.02, 'real_a_v3': -0.01, 'wide_v3': 0.0}[d] * (s - 8)
    if d == 'attacker_v3' and s in (9, 10, 11) and arm in ('TuRBO', 'CMA'):
        shift += 0.2                                         # makes the 15- and 12-session results differ
    return round(base + shift, 4)


def evals(g, start=88.0, start_key='k0', n_new=48, pick_at=11, source_picks=0):
    ev = [{'j': 0, 'batch': 1, 'key': start_key, 'label_s': start, 'source': 'history_best'}]
    for j in range(1, n_new + 1):
        x = None if j <= 10 else (start - g if j == pick_at else start + 0.3)
        e = {'j': j, 'batch': 2 + (j - 1) // 8, 'key': f'k{j}', 'label_s': x, 'source': 'x'}
        if j <= source_picks:
            e['source_drivers'] = ['wide_v3']
        ev.append(e)
    return ev


def write(rd, arm, ev, s, pc=False):
    rd.mkdir(parents=True, exist_ok=True)
    state = {'evals': [dict(e, source='turbo') if arm == 'TuRBO' and e['source'] != 'history_best' else e for e in ev]}
    if arm in ('V0', 'V4', 'E', 'R'):
        learns = arm in ('V0', 'V4')
        state['config'] = {'max_kl': 0.0 if arm == 'V0' else 0.5}
        state['critic'] = {'data_hash': HASH}
        state['log'] = [{'batch': 1}] + [{'batch': b, 'updated': learns, 'kl': 0.45 if learns else None, 'loss': 0.1,
                                          'mean_clicks': [0.0] * 15, 'std_clicks': [1.0] * 15} for b in range(2, 8)]
        hist = {'runs': ['local_relabel'], 'session': s, 'local': True, 'default_s': DEFAULT, 'n_setups': 48, 'n_drivable': 41}
        (rd / 'meta.json').write_text(json.dumps({'variant': NAMES[arm], 'critic': {'data_hash': HASH, **({'history': hist} if pc else {})}}))
    if arm == 'CMA':
        state['config'] = {'crash_fitness': DEFAULT + 5.0, 'cma_stds': list(STDS)}
        (rd / 'meta.json').write_text(json.dumps({'variant': 'cma'}))
    if arm == 'TuRBO':
        state['restart'] = 0
    if arm == 'TuRBO-T':
        state['sources'] = {'hash': HASH, 'v4_hash': HASH}
        state['arm'] = 'TuRBO-T'
        state['batches'] = [{'batch': 1, 'kind': 'start'}] + [{'batch': b, 'gp': {'noise_s2': 0.01, 'fit_s': 2.0}} for b in range(2, 8)]
    (rd / 'state.json').write_text(json.dumps(state))


def relabel(s, **change):
    labels = {k: (88.0 if k == 'k0' else (None if i > 40 else 88.5)) for i, k in enumerate(KEYS)}
    other = {k: (87.95 if k == 'h1' else (88.2 if x is not None else None)) for k, x in labels.items()}   # the Mac picks h1
    t = {'driver': 'attacker_v3', 'session': s, 'machine': A.PC_MACHINE, 'rule': 'clean7', 'default_s': DEFAULT,
         'default_other_machine_s': DEFAULT + 0.02, 'labels': labels, 'labels_other_machine': other}
    t.update(change)
    return t


def original_tree(T):
    """All 105 searches in the frozen layout (S2.RUNS = T.root)."""
    for d in T.S2.DRIVERS:
        for s in T.S2.SESSIONS:
            for arm in T.SC.ARMS7:
                g = gain(arm, d, s)
                write(T.SC.run_dir(d, arm, s), arm, evals(g, source_picks=3 if arm == 'TuRBO-T' else 0), s)


def move_pc(T):
    """The 21 Attacker s9-s11 searches leave the Mac tree for the mirror (h48m_), with PC meta and the PC start-lap files."""
    for s in A.PC_SESSIONS:
        for arm in T.SC.ARMS7:
            src, dst = T.SC.run_dir('attacker_v3', arm, s), A.pc_dir(T, T.mirror, 'attacker_v3', arm, s)
            dst.parent.mkdir(parents=True, exist_ok=True)
            src.rename(dst)
            if arm in A.CRITIC_ARMS:                        # the PC's critic arms record the PC history
                write(dst, arm, json.loads((dst / 'state.json').read_text())['evals'], s, pc=True)
        p = T.mirror / 'h48_relabel' / f'attacker_v3_s{s}_clean7.json'
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(relabel(s)))


def adapted_tree(T):
    original_tree(T)
    move_pc(T)


def run(T, **kw):
    args = dict(mirror=T.mirror, out=T.out, session_keys=session_keys, cma_stds_fn=cma_ok, check_manifest=False,
                check_freeze=False, T=T)
    args.update(kw)
    return A.run(**args)


def frozen_reports(T):
    """The frozen main()s on the original layout; their reports, read back."""
    argv = sys.argv
    sys.argv = ['stage2_analysis.py']
    try:
        T.S2.main()
    finally:
        sys.argv = argv
    T.main([])
    return (json.loads((T.root / 'v3' / 'stage2_analysis.json').read_text()),
            json.loads((T.root / 'v3' / 'stage2_turbo_t_secondary.json').read_text()))


def pc_row(key):
    d, s = key.split('|')[:2]
    return d == 'attacker_v3' and int(s[1:]) in A.PC_SESSIONS


# ---------- the adapter reproduces the frozen analysis ----------

def test_adapter_reproduces_the_frozen_reports_exactly(T):
    original_tree(T)
    fa, ft = frozen_reports(T)
    for p in (T.root / 'v3').glob('*'):
        p.rename(T.root / f'frozen_{p.name}')               # keep them aside; the adapter must not write here
    (T.root / 'v3').rmdir()
    move_pc(T)                                              # state.json bytes unchanged; the critic arms' meta.json gains the PC history
    res = run(T)
    aa = json.loads((T.out / 'full15' / 'v3' / 'stage2_analysis.json').read_text())
    at = json.loads((T.out / 'full15' / 'v3' / 'stage2_turbo_t_secondary.json').read_text())
    assert aa['primary'] == fa['primary'] and aa['secondary'] == fa['secondary']
    assert {k: at[k] for k in ('g48', 'g16', 'valid_shares48', 'turbo_t')} == {k: ft[k] for k in ('g48', 'g16', 'valid_shares48', 'turbo_t')}
    assert set(aa['runs']) == set(fa['runs']) and len(aa['runs']) == 90
    for k in fa['runs']:
        a, f = dict(aa['runs'][k]), dict(fa['runs'][k])
        if pc_row(k):
            assert '/mirror/' in a['dir'] and Path(a['dir']).name.startswith('h48m_')
            a.pop('dir'), f.pop('dir')
        assert a == f, k                                    # unaffected sessions: identical rows, paths and hashes
    assert not (T.root / 'v3').exists()                     # nothing written under the frozen output names
    assert res['provenance']['n_sessions'] == {'primary': 15, 'sensitivity': 12}


def test_unaffected_rows_do_not_depend_on_the_pc_data(T):
    adapted_tree(T)
    first = run(T)
    rd = A.pc_dir(T, T.mirror, 'attacker_v3', 'V4', 10)
    write(rd, 'V4', evals(0.9), 10, pc=True)                # other PC data for one search
    second = run(T, out=T.out.parent / 'out2')
    for k in first['table']:
        if k == ('attacker_v3', 10):
            assert first['table'][k]['V4']['g48'] != second['table'][k]['V4']['g48']
        else:
            assert first['table'][k] == second['table'][k]
    assert first['sens12']['primary'] == second['sens12']['primary']     # the sensitivity analysis never sees the PC sessions


def test_sensitivity_is_claims_on_the_twelve_other_sessions(T):
    adapted_tree(T)
    res = run(T)
    t12 = {k: v for k, v in res['table'].items() if not (k[0] == 'attacker_v3' and k[1] in A.PC_SESSIONS)}
    assert len(t12) == 12
    want = json.loads(json.dumps(T.st.claims(t12, 'g48', 'V4')))
    got = json.loads(json.dumps(res['sens12']['primary']))
    assert got == want and got['n_sessions'] == 12 and got['n_clusters'] == 8
    assert all(c['n_patterns'] == 256 for c in (got['claims'][x] for x in ('C1', 'C2', 'C3', 'C6')))
    assert not any('attacker_v3|s9' in s or 'attacker_v3|s10' in s or 'attacker_v3|s11' in s for s in res['sens12']['sessions'])
    assert res['turbo_t_sens12']['g48']['n_sessions'] == 12
    full = json.loads((T.out / 'full15' / 'v3' / 'stage2_analysis.json').read_text())
    assert full['primary']['n_clusters'] == 9 and full['primary']['claims']['C2']['n_patterns'] == 512
    assert full['primary']['claims']['C5'] != res['sens12']['primary']['claims']['C5']     # the PC sessions do matter here
    for p in (T.out / 'sens12').glob('*.md'):
        assert 'SENSITIVITY' in p.read_text().splitlines()[0]


def test_patches_are_undone_and_outputs_stay_in_out(T):
    adapted_tree(T)
    fns = (T.S2.run_dir, T.SC.run_dir, T.S2.session_start, T.S2.RUNS)
    run(T)
    assert (T.S2.run_dir, T.SC.run_dir, T.S2.session_start, T.S2.RUNS) == fns
    assert not (T.root / 'v3').exists()
    assert (T.out / 'full15' / 'v3' / 'stage2_analysis.json').exists() and (T.out / 'sens12' / 'stage2_analysis_sens12.json').exists()


def test_constants_match_the_code():
    from dcsrl import baselines
    from dcsrl import history_start as hs
    assert A.CRASH_MARGIN_S == baselines.CRASH_MARGIN_S and A.PC_PREFIX == hs.LOCAL_PREFIX


def test_check_only_is_blind(T):
    adapted_tree(T)
    probs, lines, ok = A.check_only(T.mirror, session_keys, cma_ok, T=T)
    assert ok and lines[-1] == '21 of 21 searches pass'
    assert probs == ['pc_mirror/MANIFEST.json missing']
    assert not re.search(r'\d+\.\d+', '\n'.join(lines))


# ---------- refusals ----------

def _refused(T, **kw):
    fns = (T.S2.run_dir, T.SC.run_dir, T.S2.session_start, T.S2.RUNS)
    with pytest.raises((A.Refused, SystemExit)) as e:
        run(T, **kw)
    assert (T.S2.run_dir, T.SC.run_dir, T.S2.session_start, T.S2.RUNS) == fns
    return str(e.value)


def test_refuses_one_arm_with_another_start_label(T):
    adapted_tree(T)
    write(A.pc_dir(T, T.mirror, 'attacker_v3', 'V0', 10), 'V0', evals(0.1, start=88.001), 10, pc=True)
    assert 'start' in _refused(T)


def test_refuses_mac_labels_for_the_pc_sessions(T):
    adapted_tree(T)
    for arm in T.SC.ARMS7:                                  # every arm of s9 starts from the Mac-label best (h1, 87.95)
        rd = A.pc_dir(T, T.mirror, 'attacker_v3', arm, 9)
        write(rd, arm, evals(gain(arm, 'attacker_v3', 9), start=87.95, start_key='h1'), 9, pc=True)
    assert 'PC session start' in _refused(T)
    with A.patched(T, T.mirror, session_keys=session_keys):  # the frozen layer refuses it on its own as well
        _, _, problems = T.S2.build_table(('attacker_v3',), (9,), True)
    assert any('the clean7 session start is k0' in p for p in problems)


@pytest.mark.parametrize('change,text', [({'machine': 'imac'}, 'machine'), ({'rule': 'jad-v2-accept'}, 'rule'),
                                         ({'session': 8}, 'driver/session'), ({'default_s': float('nan')}, 'default')])
def test_refuses_a_bad_start_lap_file(T, change, text):
    adapted_tree(T)
    (T.mirror / 'h48_relabel' / 'attacker_v3_s11_clean7.json').write_text(json.dumps(relabel(11, **change)))
    assert text in _refused(T)


def test_refuses_start_laps_of_other_setups(T):
    adapted_tree(T)
    t = relabel(10)
    t['labels'].pop('h5')
    t['labels']['zz'] = 88.6
    (T.mirror / 'h48_relabel' / 'attacker_v3_s10_clean7.json').write_text(json.dumps(t))
    assert "not the session's 48 setups" in _refused(T)


@pytest.mark.parametrize('case', ['missing', 'short', 'nan', 'repeat'])
def test_refuses_bad_pc_runs(T, case):
    adapted_tree(T)
    rd = A.pc_dir(T, T.mirror, 'attacker_v3', 'CMA', 11)
    if case == 'missing':
        (rd / 'state.json').unlink()
    else:
        ev = evals(0.1, n_new=40 if case == 'short' else 48)
        if case == 'nan':
            ev[20]['label_s'] = float('nan')
        if case == 'repeat':
            ev[30]['key'] = ev[29]['key']
        write(rd, 'CMA', ev, 11, pc=True)
    _refused(T)


def _swap(T, s, a, b):
    da, db = A.pc_dir(T, T.mirror, 'attacker_v3', a, s), A.pc_dir(T, T.mirror, 'attacker_v3', b, s)
    tmp = da.with_name('swap_tmp')
    da.rename(tmp), db.rename(da), tmp.rename(db)


@pytest.mark.parametrize('a,b', [('V4', 'E'), ('TuRBO', 'CMA'), ('TuRBO', 'TuRBO-T'), ('V0', 'R')])
def test_refuses_swapped_arms(T, a, b):
    adapted_tree(T)
    _swap(T, 9, a, b)                                        # contents of two arms' folders exchanged (critic's 18th case)
    msg = _refused(T)
    assert 'variant' in msg or 'TuRBO run' in msg or "arm is" in msg


def test_refuses_a_search_under_both_names(T):
    adapted_tree(T)
    write(T.SC.run_dir('attacker_v3', 'TuRBO', 10), 'TuRBO', evals(0.2), 10)
    assert 'under h48_' in _refused(T)


def test_refuses_other_starting_information(T):
    adapted_tree(T)
    rd = A.pc_dir(T, T.mirror, 'attacker_v3', 'V0', 10)
    meta = json.loads((rd / 'meta.json').read_text())
    meta['critic']['history']['n_drivable'] = 40
    (rd / 'meta.json').write_text(json.dumps(meta))
    assert 'n_drivable' in _refused(T)


def test_refuses_another_data_hash(T):
    adapted_tree(T)
    rd = A.pc_dir(T, T.mirror, 'attacker_v3', 'E', 11)
    st = json.loads((rd / 'state.json').read_text())
    st['critic']['data_hash'] = 'other'
    (rd / 'state.json').write_text(json.dumps(st))
    meta = json.loads((rd / 'meta.json').read_text())
    meta['critic']['data_hash'] = 'other'
    (rd / 'meta.json').write_text(json.dumps(meta))
    assert 'not one value' in _refused(T)


def test_refuses_another_cma_spread_or_crash_fitness(T):
    adapted_tree(T)
    assert 'spread' in _refused(T, cma_stds_fn=lambda labels: [x + 0.01 for x in STDS])
    rd = A.pc_dir(T, T.mirror, 'attacker_v3', 'CMA', 9)
    st = json.loads((rd / 'state.json').read_text())
    st['config']['crash_fitness'] = DEFAULT + 5.02                 # the Mac default + 5 s
    (rd / 'state.json').write_text(json.dumps(st))
    assert 'crash fitness' in _refused(T)


def _manifest(mirror):
    files = {}
    for p in sorted(mirror.rglob('*')):
        if p.is_file() and p.name != 'MANIFEST.json':
            h = A.sha256(p)
            files[p.relative_to(mirror).as_posix()] = {'pc_sha256_before': h.upper(), 'pc_sha256_after': h, 'mac_sha256': h}
    (mirror / 'MANIFEST.json').write_text(json.dumps({'files': files}))


def test_manifest_is_checked(T):
    adapted_tree(T)
    _manifest(T.mirror)
    run(T, check_manifest=True)
    rd = A.pc_dir(T, T.mirror, 'attacker_v3', 'TuRBO', 9)
    (rd / 'state.json').write_text((rd / 'state.json').read_text() + ' ')
    assert 'sha256 differs' in _refused(T, check_manifest=True)
    _manifest(T.mirror)
    (rd / 'extra.json').write_text('{}')
    assert 'not in the manifest' in _refused(T, check_manifest=True)


def test_refuses_unless_frozen(T, monkeypatch, tmp_path):
    adapted_tree(T)
    monkeypatch.setattr(A, 'FREEZE', tmp_path / 'none.json')
    assert 'not frozen' in _refused(T, check_freeze=True)


# ---------- real data (read only; set B1_REAL=1; log the views) ----------

real = pytest.mark.skipif(os.environ.get('B1_REAL') != '1', reason='real-data checks: B1_REAL=1')


@real
def test_real_attacker_s7_is_read_exactly_as_the_frozen_code_reads_it():
    T = A.load_frozen()
    arms = list(T.S2.ARMS)
    before = {arm: T.S2.load('attacker_v3', arm, 7) for arm in arms}
    start = T.S2.session_start('attacker_v3', 7)
    checks = {arm: T.SC.check_search('attacker_v3', arm, 7) for arm in arms}
    with A.patched(T, A.MIRROR):
        assert {arm: T.S2.load('attacker_v3', arm, 7) for arm in arms} == before
        assert T.S2.session_start('attacker_v3', 7) == start
        assert {arm: T.SC.check_search('attacker_v3', arm, 7) for arm in arms} == checks


@real
def test_real_cma_spread_rule_reproduces_the_mac_s7_run():
    T = A.load_frozen()
    from dcsrl import history_start as hs
    from dcsrl import relabel as rl
    labels = {k: rl.label_of('attacker_v3', k) for k in hs.session_keys('attacker_v3', 7)}
    got = json.loads((T.SC.run_dir('attacker_v3', 'CMA', 7) / 'state.json').read_text())['config']['cma_stds']
    want = A.cma_stds_from_labels(labels)
    assert len(got) == 15 and all(abs(a - b) <= 1e-9 for a, b in zip(got, want))


@real
def test_real_pc_s9_runs_start_from_the_pc_session_start():
    T = A.load_frozen()
    key, lab = A.pc_session_start(A.MIRROR, 9)
    assert key.startswith('a2950a12') and abs(lab - 87.8746) < 1e-4
    have = [arm for arm in T.SC.ARMS7 if (A.pc_dir(T, A.MIRROR, 'attacker_v3', arm, 9) / 'state.json').exists()]
    assert len(have) >= 3
    assert A.start_info_problems(T, A.MIRROR, 9, arms=have) == []
