"""Recompute the numbers of the paper from the files in this repository and compare each with the printed value.

    python paper/reproduce.py            # about a minute; needs numpy and scipy (requirements-lock.txt)
    python paper/reproduce.py --verbose  # also print every computed value

Inputs: the search records under cross_driver/runs and the compact tables in paper/data (README.md there). No simulator,
game or network access is needed. Exit status 0 means every number matched.
"""
import csv
import itertools
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'cross_driver' / 'runs'
DATA = ROOT / 'paper' / 'data'
sys.path.insert(0, str(ROOT))
from rlsetup.ac.knobs import KNOBS, ACSetup  # noqa: E402  (pure Python: setting ranges, steps and the setup digest)

VERBOSE = '--verbose' in sys.argv
MASSES = (155.35053749999997, 186.77446250000003)  # front, rear corner sprung mass [kg] of the car (rlsetup.ac.data.corner_sprung_mass_kg):
                                                   # the springs are normalized in Hz; the value needs the AC data, so it is fixed here
RESULTS = []
SECTION = ['']


def section(name):
    SECTION[0] = name


def check(what, printed, value, scale=1.0):
    """printed: the paper's text ('122.6', '0.0313', '48'); value: the recomputation. Equal after rounding to the printed digits."""
    digits = len(printed.split('.')[1]) if '.' in printed else 0
    ok = value is not None and round(value * scale, digits) == float(printed)
    if not ok and value is not None:   # a value exactly half way, e.g. 0.125 printed as 0.13: allow round-half-up
        ok = abs(value * scale - float(printed)) <= 0.5 * 10 ** -digits + 1e-12
    RESULTS.append((SECTION[0], what, printed, value if value is None else value * scale, ok))


def read_csv(name):
    with (DATA / name).open() as f:
        return list(csv.DictReader(f))


def load(path):
    return json.loads(Path(path).read_text())


def num(x):
    return None if x in ('', None) else float(x)


def t_interval(d):
    d = np.asarray(d, float)
    h = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))
    return d.mean(), d.mean() - h, d.mean() + h


def signflip_p(d):
    d = np.asarray(d, float)
    null = np.array(list(itertools.product([-1, 1], repeat=len(d)))) @ d
    return float(np.mean(np.abs(null) >= abs(d.sum()) - 1e-9))


def perm_p(x, y):
    return float(stats.permutation_test((x, y), lambda u, v, axis: u.mean(axis) - v.mean(axis), permutation_type='independent',
                                        n_resamples=np.inf, batch=2000).pvalue)


def holm(p):
    order, out, last = sorted(range(len(p)), key=p.__getitem__), [0.0] * len(p), 0.0
    for k, i in enumerate(order):
        last = out[i] = min(1.0, max(last, (len(p) - k) * p[i]))
    return out


# ---------------------------------------------------------------------------------------------------------------- I. Introduction
section('I. Introduction (F1DB)')
rows = read_csv('f1db_best_laps.csv')
weekend = defaultdict(list)
for r in rows:
    if r['best_lap_s'] not in ('', 'nan'):
        weekend[r['season'], r['round']].append((r, float(r['best_lap_s'])))
gaps, keep = [], defaultdict(list)
for (year, rnd), g in weekend.items():
    times = lambda s: sorted(t for r, t in g if r['session'] in s)      # noqa: E731
    q, fp = times(['QUALI']), times(['FP1', 'FP2'])
    if not (q and fp and 1 <= min(fp) / min(q) <= 1.04):
        continue
    gaps.append([b - a for a, b in zip(q, q[1:])])
    if any(r['sprint_weekend'].lower() in ('true', '1') for r, _ in g):
        continue
    med = {s: st.median(times([s])) for s in ('FP1', 'FP2', 'FP3', 'QUALI') if times([s])}
    rel = defaultdict(dict)
    for r, t in g:
        if r['session'] in med and float(r['laps'] or 0) >= 5:
            rel[r['driver_id'], r['constructor_id']][r['session']] = t - med[r['session']]
    for u in rel.values():
        if len(u) == 4:
            keep[year].append(max(abs(t - u['QUALI']) for t in u.values()))
flat = sum(gaps, [])
check('weekends', '80', len(gaps))
check('last 2026 round', '17', max(int(r['round']) for r in rows if r['season'] == '2026'))
check('gaps below 0.1 s', '849', sum(d < 0.1 - 1e-8 for d in flat))
check('adjacent gaps', '1532', len(flat))
check('median gap (s)', '0.087', st.median(flat))
for year, n, of, pct in (('2025', '152', '290', '52'), ('2026', '67', '204', '33')):
    k = sum(p <= .5 for p in keep[year])
    check(f'{year} driver-weekends within 0.5 s', n, k)
    check(f'{year} driver-weekends', of, len(keep[year]))
    check(f'{year} share (%)', pct, 100 * k / len(keep[year]))

# ------------------------------------------------------------------------------------------------------- IV and V-A. Method, car
section('IV-V. Method and setup space')
check('break-even validity (%), 0.10 s saving, 1 s penalty', '91', 100 / 1.1)
table1 = {  # field: (low, high, step, default) in the units of Table I
    'spring_front_kNpm': (40, 80, 10, 40), 'spring_rear_kNpm': (15, 50, 5, 30), 'heave_spring_front_kNpm': (80, 180, 10, 120),
    'heave_spring_rear_kNpm': (70, 150, 10, 120), 'arb_front_Npm': (30e3, 100e3, 2e3, 64e3), 'arb_rear_Npm': (5e3, 29e3, 2e3, 15e3),
    'rod_front_u': (100, 500, 10, 250), 'rod_rear_u': (-300, 400, 50, 0), 'wing_front_deg': (0, 30, 1, 14), 'wing_rear_deg': (0, 30, 1, 16),
    'camber_front_u': (-36, 0, 1, 0), 'camber_rear_u': (-25, 0, 1, 0), 'toe_front_u': (0, 100, 1, 50), 'toe_rear_u': (-120, 120, 1, 6),
    'brake_bias_front_pct': (52, 68, 1, 54)}
code = {k.field: (k.low, k.high, k.step, k.default) for k in KNOBS}
check('Table I rows equal to the code (of 15)', '15', sum(code.get(f) == v for f, v in table1.items()))
check('settings tuned', '15', len(KNOBS))
n_setups = math.prod(round((hi - lo) / step) + 1 for lo, hi, step, _ in code.values())
check('setups (x1e20)', '4.4', n_setups / 1e20)
check('front spring click (N/m)', '10000', 1000 * code['spring_front_kNpm'][2])

section('V-A. Model against AC')
mc = read_csv('model_original_vs_revised.csv')
check('acceleration comparisons', '56', len(mc))
check('setups compared', '14', len({r['setup'] for r in mc}))
check('comparisons with lower error after revision', '56', sum(float(r['revised_accel_abs_pct']) < float(r['original_accel_abs_pct']) for r in mc))
for col, printed in (('original_accel_abs_pct', '21.9'), ('revised_accel_abs_pct', '1.6'), ('original_downforce_abs_pct', '4.3'),
                     ('revised_downforce_abs_pct', '1.5')):
    check(f'mean {col} (%)', printed, st.mean(float(r[col]) for r in mc))
brake = [float(r['abs_pct']) for r in read_csv('model_straight.csv') if r['measure'] == 'braking_m_s2']
check('braking error (%)', '2.3', st.mean(brake))
corners = read_csv('model_corners.csv')
check('corners within 3 m/s (of 6)', '6', sum(abs(float(r['difference_m_s'])) < 3 for r in corners))

# ------------------------------------------------------------------------------------------------ records shared by later sections
SRC = ('attacker_v3', 'real_a_v3', 'wide_v3')
relabel = {d: load(RUNS / 'v3/relabel_clean7' / f'{d}.json') for d in SRC}
hist_keys = {}
for d in SRC:
    keys = {}
    for run in sorted((RUNS / 'search' / d / 'ac_sf70h_v3/jad-v2-accept').glob('*_r?')):
        if run.name.startswith(('policy_', 'turbo_')):
            for e in load(run / 'state.json')['evals']:
                keys.setdefault(e['key'], run)
    hist_keys[d] = keys
valid = lambda d, k: relabel[d]['labels'][k][0] is not None      # noqa: E731

section('V-C. Source data')
n_rows = sum(len(hist_keys[d]) for d in SRC)
n_valid = sum(valid(d, k) for d in SRC for k in hist_keys[d])
check('source trials', '5136', n_rows)
check('valid source trials', '3979', n_valid)
check('failed source trials', '1157', n_rows - n_valid)
check('distinct source setups', '5040', len(set().union(*[set(hist_keys[d]) for d in SRC])))
check('other-driver trials for A-C', '3424', n_rows - len(hist_keys['attacker_v3']))
D_META = load(RUNS / 'search/r6b_v3/ac_sf70h_v3/r6b-clean/r6b_critic_ppo_obj_rank_r0/meta.json')['critic']
check("Driver D critic's source rows", '5136', sum(D_META['n_setups'].values()))
check("Driver D critic's valid source rows", '3979', sum(D_META['n_drivable'].values()))

# --------------------------------------------------------------------------------------------------------- VI-A. Driver dependence
section('VI-A. Driver dependence')
shared = [k for k in set().union(*[set(hist_keys[d]) for d in SRC]) if sum(k in hist_keys[d] for d in SRC) >= 2]
mixed = [k for k in shared if len({valid(d, k) for d in SRC if k in hist_keys[d]}) == 2]
check('setups shared by source drivers', '80', len(shared))
check('valid for one, invalid for another', '43', len(mixed))
cross = read_csv('cross_v3.csv')
base = {d: float(cross[0][d]) for d in SRC}
picked = [r for r in cross if r['found_by'] != 'default']
check('best setups tested by every driver', '21', len(picked))
table2 = {('attacker_v3', 'attacker_v3'): ('1.11', 7), ('attacker_v3', 'real_a_v3'): ('0.59', 5), ('attacker_v3', 'wide_v3'): (None, 0),
          ('real_a_v3', 'attacker_v3'): ('0.50', 7), ('real_a_v3', 'real_a_v3'): ('0.81', 7), ('real_a_v3', 'wide_v3'): (None, 0),
          ('wide_v3', 'attacker_v3'): ('-0.05', 7), ('wide_v3', 'real_a_v3'): ('0.30', 7), ('wide_v3', 'wide_v3'): ('0.20', 6)}
for (src, drv), (gain, n) in table2.items():
    laps = [float(r[drv]) for r in picked if r['found_by'] == src and r[drv]]
    check(f'Table II {src} setups, {drv}: valid of 7', str(n), len(laps))
    if gain:
        check(f'Table II {src} setups, {drv}: mean gain (s)', gain, st.mean(base[drv] - x for x in laps))
check('setups for A and B valid for C', '0', sum(bool(r['wide_v3']) for r in picked if r['found_by'] != 'wide_v3'))
car = load(DATA / 'car_v3_best_setups.json')
drag = [-100 * car[d]['drag_change'] for d in SRC]
check('drag cut, smallest (%)', '0.9', min(drag))
check('drag cut, largest (%)', '2.2', max(drag))
check('top speed gained, largest (m/s)', '2', max(car[d]['best']['v_max'] - car[d]['default']['v_max'] for d in SRC))
check("Driver A's grip at 45 m/s (%)", '3.6', 100 * car['attacker_v3']['ay45_change'])

# ---------------------------------------------------------------------------------------------------------------- VI-B. Driver D
section('VI-B. Driver D')
R6 = RUNS / 'search/r6b_v3/ac_sf70h_v3'
ARMS_D = {'Agent': R6 / 'r6b-clean/r6b_critic_ppo_obj_rank_r{}', 'No transfer': R6 / 'r6b-clean/r6b_notransfer_rl_r{}',
          'Frozen': RUNS / 'r6b_frozen_critic_29dec/search/V4_FROZEN_CRITIC_r{}', 'TuRBO-T': R6 / 'r6b-clean/r6b_xfer_turbo_r{}',
          'TuRBO': R6 / 'jad-v2-accept/turbo_restart_r{}', 'CMA-ES': R6 / 'jad-v2-accept/cma_r{}'}
SD = {a: [load(Path(str(p).format(i)) / 'state.json') for i in range(10)] for a, p in ARMS_D.items()}
EV = {a: [sorted(s['evals'], key=lambda e: e['j'])[:48] for s in v] for a, v in SD.items()}
start = [(e['key'], e['label_s']) for e in EV['Agent'][0][:8]]
same_start = all([(e['key'], e['label_s']) for e in ev[:8]] == start for v in EV.values() for ev in v)
check('arms sharing the eight initial trials (of 6)', '6', 6 * same_start)
check('drivable initial setups', '1', sum(lab is not None for _, lab in start))
L0 = start[0][1]


def gain_d(ev, k):
    return 1000 * (L0 - min([L0] + [e['label_s'] for e in ev[:k] if e['label_s'] is not None]))


G = {a: {k: np.array([gain_d(ev, k) for ev in v]) for k in (16, 24, 32, 40, 48)} for a, v in EV.items()}
beat = {a: np.array([sum(e['label_s'] is not None and e['label_s'] < L0 for e in ev[8:16]) for ev in v]) for a, v in EV.items()}
for a, printed in (('Agent', '48'), ('No transfer', '16'), ('TuRBO-T', '27'), ('CMA-ES', '17'), ('TuRBO', '2')):
    check(f'{a}: first-batch choices beating default (of 80)', printed, beat[a].sum())
check('agent searches improving before any online update', '10', sum(G['Agent'][16] > 0))
source_keys = set().union(*[set(hist_keys[d]) for d in SRC])
check("agent's 400 choices copying a source setup", '0', sum(e['key'] in source_keys for ev in EV['Agent'] for e in ev[8:48]))
table3 = {'Agent': ('122.6', '131.8', '152.7', '29.0', '41.8'), 'No transfer': ('49.1', '74.2', '130.7', '48.6', '46.2'),
          'Frozen': ('122.6', '130.0', '132.6', '35.8', '34.2'), 'TuRBO-T': ('78.5', '141.9', '199.5', '30.6', '42.2'),
          'TuRBO': ('4.9', '41.3', '146.3', '38.8', '34.5'), 'CMA-ES': ('66.0', '90.9', '136.3', '43.4', '60.5')}
for a, (g16, g24, g48, sd, val) in table3.items():
    check(f'Table III {a} g16', g16, G[a][16].mean())
    check(f'Table III {a} g24', g24, G[a][24].mean())
    check(f'Table III {a} g48', g48, G[a][48].mean())
    check(f'Table III {a} SD', sd, G[a][48].std(ddof=1))
    check(f'Table III {a} valid (%)', val, 100 * np.mean([e['label_s'] is not None for ev in EV[a] for e in ev[8:48]]))
check('Agent and frozen share trials 1-16', '1', float(all([e['key'] for e in a[:16]] == [e['key'] for e in b[:16]]
                                                         for a, b in zip(EV['Agent'], EV['Frozen']))))
d16 = G['Agent'][16] - G['No transfer'][16]
d48 = G['Agent'][48] - G['No transfer'][48]
check('transfer leads at trial 16 (of 10 pairs)', '9', sum(d16 > 0))
check('paired transfer difference at 16 (ms)', '73.5', d16.mean())
m, lo, hi = t_interval(d48)
check('transfer difference at 48 (ms)', '22', m)
check('  95% interval low', '-19', lo)
check('  95% interval high', '63', hi)
check("agent's share of final gain at 16 (%)", '80', 100 * G['Agent'][16].mean() / G['Agent'][48].mean())
check("TuRBO-T's share of final gain at 16 (%)", '39', 100 * G['TuRBO-T'][16].mean() / G['TuRBO-T'][48].mean())
check('agent lead over TuRBO-T at 16 (ms)', '44', G['Agent'][16].mean() - G['TuRBO-T'][16].mean())
w = stats.ttest_ind(G['TuRBO-T'][48], G['Agent'][48], equal_var=False).confidence_interval()
check('TuRBO-T lead at 48 (ms)', '47', G['TuRBO-T'][48].mean() - G['Agent'][48].mean())
check('  95% interval low', '19', w.low)
check('  95% interval high', '75', w.high)
check('agent ahead at 16, runs of 10', '9', sum(G['Agent'][16] > G['TuRBO-T'][16]))
check('TuRBO-T ahead at 48, runs of 10', '9', sum(G['TuRBO-T'][48] > G['Agent'][48]))
check('lead reversal 16-24 in runs r3-r9 (of 7)', '2', sum(G['Agent'][16][i] > G['TuRBO-T'][16][i] and G['TuRBO-T'][24][i] > G['Agent'][24][i]
                                                      for i in range(3, 10)))
check('initial failures', '7', sum(lab is None for _, lab in start))

# second batch: setups rebuilt from each anchor and click offsets; the rebuilt digest must equal the record's key
FIELD = [k.field for k in KNOBS]
STEP = {k.field: (k.low, k.high, k.step) for k in KNOBS}
default = ACSetup.from_dict({k.field: k.default for k in KNOBS})


def rebuild(ev):
    setups, bad = {default.digest(): default.to_dict()}, 0
    for e in ev:
        if e['clicks'] is None:
            continue
        a = setups[e['anchor_key']]
        s = {f: min(max(a[f] + c * STEP[f][2], STEP[f][0]), STEP[f][1]) for f, c in zip(FIELD, e['clicks'])}
        bad += ACSetup.from_dict(s).digest() != e['key']
        setups[e['key']] = s
    return setups, bad


wing = defaultdict(list)
bad = 0
for ev in EV['Agent']:
    setups, b = rebuild(ev)
    bad += b
    for e in ev[8:24]:
        wing[e['batch']].append(setups[e['key']]['wing_rear_deg'])
check('rebuilt agent setups differing from their record (digest)', '0', bad)
check('first-batch choices at 14 deg rear wing (of 80)', '80', sum(x == 14 for x in wing[2]))
check('second-batch rear wing, lowest (deg)', '12', min(wing[3]))
check('second-batch rear wing, highest (deg)', '13', max(wing[3]))
check('first-batch valid choices', '60', sum(e['label_s'] is not None for ev in EV['Agent'] for e in ev[8:16]))
p3 = [p for s in SD['Agent'] for L in s['log'] if L['batch'] == 3 for p in L['critic_p']]
check('critic validity for trials 17-24 (%)', '99', 100 * np.mean(p3))
v17 = [e for ev in EV['Agent'] for e in ev[16:24] if e['label_s'] is not None]
check('agent valid in trials 17-24 (of 80)', '17', len(v17))
check('  share (%)', '21', 100 * len(v17) / 80)


def beat_anchor(ev, lo, hi):
    best = min(e['label_s'] for e in ev[:lo] if e['label_s'] is not None)
    return sum(e['label_s'] is not None and e['label_s'] < best for e in ev[lo:hi])


check('agent choices 17-24 beating the anchor', '2', sum(beat_anchor(ev, 16, 24) for ev in EV['Agent']))
tt_wing = [ACSetup.from_normalized(np.clip(e['p'], -1, 1), snap=True, masses=MASSES).to_dict()['wing_rear_deg'] for ev in EV['TuRBO-T'] for e in ev[16:24]]
check('TuRBO-T rear wing 17-24, lowest (deg)', '15', min(tt_wing))
check('TuRBO-T rear wing 17-24, highest (deg)', '16', max(tt_wing))
ls = [b['gp']['lengthscales'] for s in SD['TuRBO-T'] for b in s['batches'] if b.get('gp')]
check('TuRBO-T fits with the two wings shortest (of all)', str(len(ls)), sum(sorted(np.argsort(x)[:2]) == [FIELD.index('wing_front_deg'), FIELD.index('wing_rear_deg')]
                                                                              for x in ls))
check('TuRBO-T valid in trials 17-24', '42', sum(e['label_s'] is not None for ev in EV['TuRBO-T'] for e in ev[16:24]))
check('TuRBO-T choices 17-24 beating the anchor', '21', sum(beat_anchor(ev, 16, 24) for ev in EV['TuRBO-T']))
check('TuRBO-T gain added 16-24 (ms)', '63', G['TuRBO-T'][24].mean() - G['TuRBO-T'][16].mean())
check('agent gain added 16-24 (ms)', '9', G['Agent'][24].mean() - G['Agent'][16].mean())
p0 = read_csv('driver_d_policy0.csv')
logged3 = [s['log'][[L['batch'] for L in s['log']].index(3)]['mean_clicks'][FIELD.index('wing_rear_deg')] for s in SD['Agent']]
check('policy0 table equals the logged means (batch 3, of 10)', '10',
      sum(abs(float(r['logged_rw']) - x) < 1e-9 for r, x in zip([r for r in p0 if r['batch'] == '3'], logged3)))
check('rear-wing offset with online updates, median (clicks)', '-1.74', st.median(logged3))
check('rear-wing offset without, median (clicks)', '-1.68', st.median(float(r['policy0_rw']) for r in p0 if r['batch'] == '3'))
changed = []                       # trials 17-48: settings that differ from the best valid setup before the batch
for ev in EV['Agent']:
    setups, _ = rebuild(ev)
    for b in range(2, 6):
        best = min((e for e in ev[:8 * b] if e['label_s'] is not None), key=lambda e: e['label_s'])
        changed += [sum(abs(setups[e['key']][f] - setups[best['key']][f]) > 1e-9 for f in FIELD) for e in ev[8 * b:8 * b + 8]]
check('settings changed per proposal against the best so far, mean', '10', st.mean(changed))

def read_setups(path):
    """The setups a policy search stored, without importing the research code its pickle names (classes become plain stand-ins)."""
    import pickle

    class Plain:
        def __init__(self, *a, **k):
            pass

        def __setstate__(self, state):
            self.__dict__.update(state if isinstance(state, dict) else {})

    class Reader(pickle.Unpickler):
        def find_class(self, module, name):
            return super().find_class(module, name) if module.split('.')[0] in ('builtins', 'collections', 'numpy', 'torch', 'copyreg', '_codecs') else Plain

    with open(path, 'rb') as f:
        return Reader(f).load().setups


# the critic's source rows nearest each second-batch choice (normalized setting space, as the critic sees it)
src_x = {}
for d in SRC:
    xs, ok = [], []
    pkl = {}
    for k, run in hist_keys[d].items():
        if run.name.startswith('policy'):
            if run not in pkl:
                pkl[run] = read_setups(run / 'search.pkl')
            s = ACSetup.from_dict(pkl[run][k])
        else:
            s = next(ACSetup.from_normalized(np.clip(e['p'], -1, 1), snap=True, masses=MASSES) for e in load(run / 'state.json')['evals'] if e['key'] == k)
        xs.append(s.to_normalized(MASSES))
        ok.append(valid(d, k))
    src_x[d] = (np.array(xs, float), np.array(ok))
near = {d: [] for d in SRC}
for ev in EV['Agent']:
    setups, _ = rebuild(ev)
    for e in ev[16:24]:
        x = np.array(ACSetup.from_dict(setups[e['key']]).to_normalized(MASSES), float)
        for d in SRC:
            X, ok = src_x[d]
            near[d].append(ok[np.argsort(np.linalg.norm(X - x, axis=1))[:10]].mean())
check('valid share of the ten nearest Driver C rows (%)', '24', 100 * np.mean(near['wide_v3']))
RESULTS.append((SECTION[0], 'valid share of the ten nearest Driver A rows (%), "nearly 100": at least 97.5', 'nearly 100', 100 * np.mean(near['attacker_v3']), 100 * np.mean(near['attacker_v3']) >= 97.5))
RESULTS.append((SECTION[0], 'valid share of the ten nearest Driver B rows (%), "nearly 100": at least 97.5', 'nearly 100', 100 * np.mean(near['real_a_v3']), 100 * np.mean(near['real_a_v3']) >= 97.5))

rows = load(RUNS / 'r6b_frozen_critic_29dec/report/mechanism_rows.json')
late = [r for r in rows if r['arm'] == 'FC' and r['batch'] >= 4]
check("frozen variant's choices at trials 25-48", '240', sum(len(r['valid']) for r in late))
check('frozen critic predicted validity (%)', '99', 100 * np.mean([p for r in late for p in r['used']['p']]))
check('refit critic predicted validity (%)', '28', 100 * np.mean([p for r in late for p in r['other']['p']]))
check('observed validity (%)', '22', 100 * np.mean([v for r in late for v in r['valid']]))
refit = G['Agent'][48] - G['Frozen'][48]
m, lo, hi = t_interval(refit)
check('refitting minus frozen at 48 (ms)', '20.1', m)
check('  95% interval low', '0.7', lo)
check('  95% interval high', '39.5', hi)
check('leave-one-out intervals including zero (of 10)', '6', sum(t_interval(np.delete(refit, i))[1] <= 0 for i in range(10)))

# ----------------------------------------------------------------------------------------------------- VI-C. Drivers A-C, stage 2
section('VI-C. Drivers A-C from prior bests')
S2 = load(RUNS / 'v3/b1_adapter/out/full15/v3/stage2_analysis.json')
S2T = load(RUNS / 'v3/b1_adapter/out/full15/v3/stage2_turbo_t_secondary.json')


def run_path(original):
    tail = original.split('/runs/', 1)[1]
    return RUNS / tail


bad = 0
for name, r in S2['runs'].items():
    ev = sorted(load(run_path(r['dir']) / 'state.json')['evals'], key=lambda e: e['j'])
    s0 = ev[0]['label_s']
    for k in (16, 48):
        g = s0 - min([s0] + [e['label_s'] for e in ev[1:1 + k] if e['label_s'] is not None])
        bad += abs(g - r[f'g{k}']) > 1e-9
check('stage-2 gains differing from the records (of 90)', '0', bad)
starts = {}
for name, r in S2['runs'].items():
    drv, ses, arm = name.split('|')
    if arm != 'V4':                     # the agent's record carries the session's default lap
        continue
    hist = load(run_path(r['dir']) / 'state.json')['critic']['history']
    starts[drv, ses] = hist['default_s'] - r['start']
check('start gain over default, smallest (s)', '0.18', min(starts.values()))
check('start gain over default, largest (s)', '1.20', max(starts.values()))
tt, bad = {}, 0                       # TuRBO-T (secondary): its runs sit beside the agent's, one per session
for name, r in S2['runs'].items():
    if name.endswith('|V4'):
        ev = sorted(load(run_path(r['dir'].replace('critic_ppo_history_obj_rank', 'xfer_turbo')) / 'state.json')['evals'], key=lambda e: e['j'])
        s0 = ev[0]['label_s']
        g = {f'g{k}': s0 - min([s0] + [e['label_s'] for e in ev[1:1 + k] if e['label_s'] is not None]) for k in (16, 48)}
        tt[name[:-3]] = g
        for k in (16, 48):
            bad += abs(r[f'g{k}'] - g[f'g{k}'] - S2T[f'g{k}']['comparisons']['V4 - TuRBO-T']['per_session'][name[:-3]]) > 1e-9
check('TuRBO-T gains differing from the secondary analysis (of 30)', '0', bad)
for arm, printed in (('V4', '11'), ('V0', '5')):
    check(f'{arm}: sessions improved (of 15)', printed, sum(r['g48'] > 0 for n, r in S2['runs'].items() if n.endswith('|' + arm)))
check('TuRBO-T: sessions improved (of 15)', '14', sum(r['g48'] > 0 for r in tt.values()))
for arm, runs_, g16, g48 in (('V4', S2['runs'], '14', '64'), ('TuRBO-T', tt, '81', '167')):
    sel = [r for n, r in runs_.items() if arm == 'TuRBO-T' or n.endswith('|V4')]
    check(f'{arm}: mean gain after 16 new trials (ms)', g16, 1000 * st.mean(r['g16'] for r in sel))
    check(f'{arm}: mean gain after 48 new trials (ms)', g48, 1000 * st.mean(r['g48'] for r in sel))
check('matched sessions', '15', S2['primary']['n_sessions'])
check('clusters', '9', S2['primary']['n_clusters'])

# --------------------------------------------------------------------------------------------------------- VI-D. Original car (V2)
section('VI-D. Original car')
lab2 = {(r['driver'], r['key']): num(r['label_s']) for r in read_csv('v2_labels.csv')}
V2 = {'Earlier agent': 'critic_ppo', 'Local policy': 'policy_reg', 'TuRBO': None, 'TuRBO-T': 'xfer'}
g2 = defaultdict(dict)
val2 = defaultdict(int)
for d in ('attacker_v2', 'real_a_v2', 'wide_v2'):
    for m, pre in V2.items():
        for i in range(3):
            if pre == 'xfer':
                p = RUNS / 'search' / d / 'ac_sf70h_v2/v2-xfer' / f'xfer_turbo_r{i}'
            else:
                pre_ = pre or ('turbo_long' if d == 'real_a_v2' else 'turbo_restart')
                p = RUNS / 'search' / d / 'ac_sf70h_v2/jad-v2-accept' / f'{pre_}_r{i}'
            ev = sorted(load(p / 'state.json')['evals'], key=lambda e: e['j'])[:200]
            lv = [lab2[d, e['key']] for e in ev]
            for k in (16, 48, 100, 200):
                g2[m].setdefault(k, []).append((d, lv[0] - min(x for x in lv[:k] if x is not None)))
            val2[m] += sum(x is not None for x in lv[8:48])
table4 = {'Earlier agent': ('0.18', '0.55', '0.75', '0.86', '86.1'), 'Local policy': ('0.10', '0.21', '0.48', '0.82', '66.1'),
          'TuRBO': ('0.09', '0.26', '0.33', '0.40', '51.4'), 'TuRBO-T': ('0.11', '0.33', '0.53', '0.67', '89.4')}
for m, vals in table4.items():
    for k, printed in zip((16, 48, 100, 200), vals[:4]):
        check(f'Table IV {m} g{k} (s)', printed, st.mean(v for _, v in g2[m][k]))
    check(f'Table IV {m} valid (%)', vals[4], 100 * val2[m] / 360)
by = lambda m, k, d: st.mean(v for dd, v in g2[m][k] if dd == d)   # noqa: E731
for d, printed in (('attacker_v2', '0.27'), ('real_a_v2', '0.21'), ('wide_v2', '0.55')):
    check(f'earlier agent minus local policy at 48, {d} (s)', printed, by('Earlier agent', 48, d) - by('Local policy', 48, d))
gap = lambda k: st.mean(v for _, v in g2['Earlier agent'][k]) - st.mean(v for _, v in g2['Local policy'][k])   # noqa: E731
check('mean gap at 48 (s)', '0.34', gap(48))
check('mean gap at 200 (s)', '0.04', gap(200))
check('earlier agent leads both Bayesian methods at 48 (drivers of 3)', '3',
      sum(by('Earlier agent', 48, d) > max(by('TuRBO', 48, d), by('TuRBO-T', 48, d)) for d in ('attacker_v2', 'real_a_v2', 'wide_v2')))
check('... at 200, Drivers A and C (of 2)', '2',
      sum(by('Earlier agent', 200, d) > max(by('TuRBO', 200, d), by('TuRBO-T', 200, d)) for d in ('attacker_v2', 'wide_v2')))
check('TuRBO-T for B at 200 (s)', '0.60', by('TuRBO-T', 200, 'real_a_v2'))
check('earlier agent for B at 200 (s)', '0.55', by('Earlier agent', 200, 'real_a_v2'))

# -------------------------------------------------------------------------------------------------------------- AC lap records
AC = defaultdict(dict)
for r in read_csv('ac_laps.csv'):
    AC[r['driver'] + '/' + r['drive']][r['start']] = r          # the folder names repeat across drivers (dcsrl_00_default)
STARTS = ['standard'] + [f'alt{i}' for i in range(8)]


def drive_name(driver, pattern):
    import fnmatch
    hits = sorted(d for d in AC if d.startswith(driver + '/') and fnmatch.fnmatch(d.split('/')[1], pattern) and '_rep' not in d)
    assert len(hits) == 1, (pattern, hits)
    return hits[0]


def state(r):
    """The reading of the AC tests: a harness fault (error, or neutral gear for over 0.6 s) is lost, not failed."""
    if r['outcome'] in ('error', 'no_result'):
        return 'lost', None
    if r['outcome'] == 'clean':
        return 'clean', float(r['lap2_s'])
    return ('lost', None) if num(r['neutral_moving_s']) and float(r['neutral_moving_s']) > .6 else ('failed', None)


def drive(name):
    """{start: (state, lap)}; repeat folders (_rep1, _rep2) replace only starts lost to a fault."""
    out = {}
    for d in [name] + sorted(x for x in AC if x.startswith(name + '_rep')):
        for t in STARTS:
            if t in AC[d] and (t not in out or out[t][0] == 'lost'):
                out[t] = state(AC[d][t])
    return out


def default_ref(driver):
    dm = defaultdict(list)
    for name in AC:
        if name.startswith(driver + '/dcsrl_00_default'):
            for t, (s, lap) in drive(name).items():
                if s == 'clean':
                    dm[t].append(lap)
    return {t: st.mean(v) for t, v in dm.items()}


def laps(name):
    return {t: lap for t, (s, lap) in drive(name).items() if s == 'clean'}


def score(name, ref):
    S = drive(name)
    c = [t for t in S if S[t][0] == 'clean']
    f = [t for t in S if S[t][0] == 'failed']
    gain = st.mean(ref[t] - S[t][1] for t in c) if len(c) >= 3 else None
    return dict(clean=len(c), failed=len(f), lost=len(S) - len(c) - len(f), gain=gain,
                valid='standard' not in f and len([t for t in f if t != 'standard']) <= 1 and len(c) >= 3)


def paired(a, b):
    """mean, n, low, high of a[t] - b[t] over starts clean in both (seconds)."""
    d = [a[t] - b[t] for t in STARTS if t in a and t in b]
    if len(d) < 3:
        return None, len(d), None, None
    m, lo, hi = t_interval(d)
    return m, len(d), lo, hi


# ------------------------------------------------------------------------------------------------------------ VI-E. AC transfer
section('VI-E. Transfer to AC')
amap = read_csv('ac_mapping.csv')        # V3 -> AC: per setting, the scale of a change below and above the default (Sec. V-D)
DEFAULTS = {k.field: k.default for k in KNOBS}
check('mapped settings that are setup settings with the code\'s default (of 6)', '6', sum(float(r['default']) == DEFAULTS.get(r['field']) for r in amap))
check('settings scaled', '6', len(amap))
check('settings left unchanged', '9', len(KNOBS) - len(amap))
check('scale of rear-wing reductions', '0.65', next(float(r['scale_below_default']) for r in amap if r['field'] == 'wing_rear_deg'))
refA = laps('attacker_v3/dcsrl_00_default_24dec')     # the default driven in the same block as drives 170-176 (24-25 Dec)
A = {n: laps(drive_name('attacker_v3', f'dcsrl_{n}_*')) for n in range(170, 177)}
gA = []
for n in range(170, 177):
    d = [refA[t] - A[n][t] for t in STARTS if t in A[n] and t in refA]
    gA.append((len(d), sum(x > 0 for x in d), st.mean(d)))
check('Driver A setups beating default on all nine starts (of 7)', '7', sum(n == 9 and k == 9 for n, k, _ in gA))
check('  smallest mean gain (s)', '0.383', min(g for *_, g in gA))
check('  largest mean gain (s)', '0.465', max(g for *_, g in gA))
vs_start = [paired(A[s], A[n]) for n, s in ((172, 170), (173, 170), (174, 171), (175, 171), (176, 171))]
check('selection against its prior best, fastest (ms)', '19', 1000 * max(m for m, *_ in vs_start))
check('selection against its prior best, slowest (ms)', '-41', 1000 * min(m for m, *_ in vs_start))
check('intervals including zero (of 5)', '5', sum(lo <= 0 <= hi for _, _, lo, hi in vs_start))
refB = {t: v for t, v in default_ref('real_a_v3').items()}
B0 = {n: laps(drive_name('real_a_v3', f'dcsrl_{n}_*_mapped')) for n in range(177, 181)}
first_ref = laps('real_a_v3/dcsrl_00_default_26dec')   # the default driven in the same block as drives 177-180 (26 Dec)
check("Driver B's prior best over default (s)", '0.25', paired(first_ref, B0[177])[0])
for n, printed in ((179, '4'), (180, '7'), (178, '8')):
    check(f'Driver B drive {n}: clean starts of 9', printed, len(B0[n]))
check('Driver B selections faster than its prior best (of 3)', '0',
      sum((paired(B0[177], B0[n])[0] or -1) > 0 for n in (178, 179, 180)))
# best of five sessions at 16, 24 and 48 new trials, read as fixed on 26-27 Dec
S0 = {7: '177', 10: '196', 11: '204'}
CELLS = [(16, 10, '200'), (16, 7, '201'), (16, 10, '202'), (16, 7, '203'), (24, 7, '205'), (24, 11, '206'), (24, 10, '207'),
         (24, 7, '208'), (48, 7, '179'), (48, 10, '197'), (48, 10, '198'), (48, 7, '199')]
ref5 = laps('real_a_v3/dcsrl_00_default_26dec')


def bo5_laps(no):
    name = drive_name('real_a_v3', f'dcsrl_{no}_*_mapped')
    if no == '201':        # the repeat re-drove the six lost starts; standard, alt2 and alt3 keep their first outcome
        first, rep = AC[name], AC[name + '_rep1']
        return {t: float(r['lap2_s']) for t in STARTS for r in [first[t] if t in ('standard', 'alt2', 'alt3') else rep.get(t)]
                if r is not None and r['outcome'] == 'clean'}
    if no == '196':        # the start setup of session 10 was driven again in full
        name += '_rep1'
    return {t: float(r['lap2_s']) for t, r in AC[name].items() if r['outcome'] == 'clean'}


vs_def, vs_own = [], []
for budget, ses, no in CELLS:
    x = bo5_laps(no)
    a, b = paired(x, ref5), paired(x, bo5_laps(S0[ses]))
    if a[0] is not None:
        vs_def.append(a[0])
    if b[0] is not None:
        vs_own.append(b[0])
check('comparisons with three clean pairs against default (of 12)', '10', len(vs_def))
check('  mean, faster than default (s)', '0.02', -st.mean(vs_def))
check('  mean, slower than their starts (s)', '0.25', st.mean(vs_own))
ref3 = default_ref('real_a_v3')
check('TuRBO setup 206 over default (s)', '0.65', score(drive_name('real_a_v3', 'dcsrl_206_*'), ref3)['gain'])
check('  driven again (210) (s)', '0.59', score('real_a_v3/dcsrl_210_real_a_v3_acft_anchor206', ref3)['gain'])
r6 = [r for d, rr in AC.items() for r in rr.values() if r['driver'] == 'r6b_v3']
check('Driver D clean AC starts (default, both calibrations, and ten selections)', '0', sum(r['outcome'] == 'clean' for r in r6))
check('Driver D drives', '12', len({r['drive'] for r in r6}))

# ------------------------------------------------------------------------------------------------------------- VI-F. Direct AC search
section('VI-F. Direct AC search')
H = RUNS / 'ac_h2h_28dec'
picks = {(a, b): load(H / f'picks/{a}{b}.json') for a in 'RB' for b in (1, 2)}
names = {a: [p['name'] for b in (1, 2) for p in picks[a, b]['picks']] for a in 'RB'}
stems = {}
for a, tag in (('R', 'RL'), ('B', 'TT')):
    for i, p in enumerate(names[a]):
        stems[a, p] = drive_name('real_a_v3', f'dcsrl_2*_h2h_{tag}{i + 1}_*')
S = {(a, p): score(stems[a, p], ref3) for (a, p) in stems}
saved = {a: load(H / 'labels' / f'{a}.json') for a in 'RB'}
check('AC labels differing from the recorded labels (of 32)', '0',
      sum(abs(S[a, p]['gain'] - saved[a][picks[a, b]['picks'][i]['digest']]) > 1e-9
          for a in 'RB' for b in (1, 2) for i, p in enumerate([q['name'] for q in picks[a, b]['picks']])))
check('valid setups (of 32)', '32', sum(s['valid'] for s in S.values()))
for a, b8, b16, m1, m2, f1, f2 in (('R', '521', '631', '252', '242', '7', '8'), ('B', '153', '511', '-50', '192', '3', '6')):
    g = [S[a, p]['gain'] for p in names[a]]
    check(f'{a}: best gain at 8 (ms)', b8, 1000 * max(g[:8]))
    check(f'{a}: best gain at 16 (ms)', b16, 1000 * max(g))
    check(f'{a}: mean gain batch 1 (ms)', m1, 1000 * st.mean(g[:8]))
    check(f'{a}: mean gain batch 2 (ms)', m2, 1000 * st.mean(g[8:]))
    check(f'{a}: faster than default, batch 1', f1, sum(x > 0 for x in g[:8]))
    check(f'{a}: faster than default, batch 2', f2, sum(x > 0 for x in g[8:]))
for a, c, f, l in (('R', '104', '3', '37'), ('B', '88', '5', '51')):
    check(f'{a}: clean starts', c, sum(S[a, p]['clean'] for p in names[a]))
    check(f'{a}: failed starts', f, sum(S[a, p]['failed'] for p in names[a]))
    check(f'{a}: technical losses', l, sum(S[a, p]['lost'] for p in names[a]))
check('best gain at 8, agent over TuRBO-T (times)', '3.4', max(S['R', p]['gain'] for p in names['R'][:8]) / max(S['B', p]['gain'] for p in names['B'][:8]))
check('agent beat default (of 16)', '15', sum(S['R', p]['gain'] > 0 for p in names['R']))
check('TuRBO-T beat default (of 16)', '9', sum(S['B', p]['gain'] > 0 for p in names['B']))
check('agent planning (s)', '38', picks['R', 1]['planning_s'] + picks['R', 2]['planning_s'])
check('TuRBO-T planning (min)', '7.7', (picks['B', 1]['planning_s'] + picks['B', 2]['planning_s']) / 60)
t16 = load(H / 'result_16.json')
for a, key, printed in (('R', 'RL (V4)', '12.9'), ('B', 'TuRBO-T', '11.0')):
    dt = t16[key]['7_time']['driving']
    check(f'{a}: driving time (h)', printed, (dt['minutes'] + dt['repeat_minutes']) / 60)
check("agent critic's weight of nine AC records, in OCD trials", '5136', 9 * picks['R', 2]['extra']['weight_per_ac_row'])
fresh = {k: laps(drive_name('real_a_v3', f'dcsrl_27{n}_*')) for k, n in (('default', 1), ('R', 2), ('B', 3))}
for a, printed, lo_, hi_, n_ in (('R', '511', '263', '758', '8'), ('B', '461', '220', '703', '9')):
    m, n, lo, hi = paired(fresh['default'], fresh[a])
    check(f'confirmation {a} over fresh default (ms)', printed, 1000 * m)
    check('  95% interval low', lo_, 1000 * lo)
    check('  95% interval high', hi_, 1000 * hi)
    check('  clean pairs', n_, n)
    check('  pairs won', n_ if a == 'R' else '8', sum(fresh['default'][t] > fresh[a][t] for t in STARTS if t in fresh[a] and t in fresh['default']))
m, n, lo, hi = paired(fresh['B'], fresh['R'])
check('agent selection over TuRBO-T selection (ms)', '72', 1000 * m)
check('  95% interval low', '-130', 1000 * lo)
check('  95% interval high', '273', 1000 * hi)
check('  common starts led (of 8)', '6', sum(fresh['B'][t] > fresh['R'][t] for t in STARTS if t in fresh['B'] and t in fresh['R']))
pct = [100 * (fresh['default'][t] - fresh['R'][t]) / fresh['default'][t] for t in STARTS if t in fresh['R'] and t in fresh['default']]
check('saving per lap (%)', '0.58', st.mean(pct))
ds = read_csv('ac_direct_search.csv')
b2 = [r for r in ds if r['method'] == 'RL' and r['batch'] == '2']
check('direct-search table equal to the labels (of 32)', '32', sum(abs(float(r['gain_ms']) - 1000 * S['R' if r['method'] == 'RL' else 'B', r['pick']]['gain']) < 1e-3 for r in ds))
check('critic error on batch 2 before refit (s)', '0.38', st.mean(abs(float(r['prior_RL_prediction_ms']) - float(r['gain_ms'])) for r in b2) / 1000)
check('critic error on batch 2 after refit (s)', '1.07', st.mean(abs(float(r['planned_gain_ms']) - float(r['gain_ms'])) for r in b2) / 1000)
check('predicted gain, batch 2 (s)', '1.31', st.mean(p['pred_gain'] for p in picks['R', 2]['picks']))
check('measured gain, batch 2 (s)', '0.24', st.mean(float(r['gain_ms']) for r in b2) / 1000)
cw = {r['ac_share']: r for r in read_csv('ac_critic_weight.csv')}
check('prediction with AC weights cut 100-fold (s)', '0.46', float(cw['0.01']['pred_mean_s']))
check('  of its eight picks, already driven', '0', int(cw['0.01']['same_as_driven']))

# ---------------------------------------------------------------------------------------------------------- VI-G. Table VI tests
section('VI-G. Table VI')
fam = []
count = beat['Agent'] - beat['No transfer']
ac = 1000 * np.array([fresh['default'][t] - fresh['R'][t] for t in STARTS if t in fresh['R'] and t in fresh['default']])
fam.append(('count', count.mean(), *t_interval(count)[1:], signflip_p(count)))
fam.append(('transfer g16', d16.mean(), *t_interval(d16)[1:], signflip_p(d16)))
w16 = stats.ttest_ind(G['Agent'][16], G['TuRBO-T'][16], equal_var=False).confidence_interval()
fam.append(('agent vs TuRBO-T g16', G['Agent'][16].mean() - G['TuRBO-T'][16].mean(), w16.low, w16.high, perm_p(G['Agent'][16], G['TuRBO-T'][16])))
fam.append(('AC', ac.mean(), *t_interval(ac)[1:], signflip_p(ac)))
h4 = holm([f[-1] for f in fam])
for (name, eff, lo, hi, p), h, pe, pl, ph, pp in zip(fam, h4, ('3.2', '74', '44', '511'), ('1.8', '30', '8', '263'),
                                                       ('4.6', '117', '80', '758'), ('0.0078', '0.0098', '0.0190', '0.0078')):
    check(f'{name}: effect', pe, eff)
    check(f'{name}: 95% low', pl, lo)
    check(f'{name}: 95% high', ph, hi)
    check(f'{name}: p', pp, p)
    check(f'{name}: Holm, four tests', '0.0313', h)
ext = [f[-1] for f in fam]
for k in (24, 32, 40, 48):
    ext.append(signflip_p(G['Agent'][k] - G['No transfer'][k]))
    ext.append(perm_p(G['Agent'][k], G['TuRBO-T'][k]))
h12 = holm(ext)
check('twelve tests: count', '0.078', h12[0])
check('twelve tests: transfer at 16', '0.078', h12[1])
check('twelve tests: AC', '0.078', h12[3])
check('twelve tests: TuRBO-T at 16', '0.114', h12[2])
check("twelve tests: TuRBO-T's lead at 48", '0.031', h12[11])
C = S2['primary']['claims']
H6 = S2['primary']['holm']
p6 = holm([H6[c]['p'] for c in ('C1', 'C2', 'C3', 'C4', 'C5', 'C6')])
holm6 = dict(zip(('C1', 'C2', 'C3', 'C4', 'C5', 'C6'), p6))
for name, c, eff, lo, hi, p, hp in (('fixed policy (C3)', C['C3'], '20', '-7', '57', '0.2031', '0.8125'),
                                    ('TuRBO (C5)', C['C5']['iut_components']['TuRBO'], '-50', '-91', '-12', '0.9883', '1.000'),
                                    ('CMA-ES (C5)', C['C5']['iut_components']['CMA'], '-6', '-66', '49', None, None),
                                    ('pre-trained vs untrained (C6)', C['C6'], '-29', '-64', '7', '0.9121', '1.000')):
    check(f'{name}: effect (ms)', eff, 1000 * c['mean'])
    check(f'{name}: 95% low (ms)', lo, 1000 * c['bootstrap95_descriptive'][0])
    check(f'{name}: 95% high (ms)', hi, 1000 * c['bootstrap95_descriptive'][1])
    if p:
        key = name.split('(')[1][:2]
        check(f'{name}: p', p, H6[key]['p'])
        check(f'{name}: Holm', hp, holm6[key])
check('prespecified tests passing Holm (of 6)', '0', sum(H6[c]['rejected'] for c in H6))

# --------------------------------------------------------------------------------------------------------- VI-H. Open questions
section('VI-H. Limitations')
S12 = load(RUNS / 'v3/b1_adapter/out/sens12/stage2_analysis_sens12.json')
check('success gap, 15 sessions (pp)', '40', 100 * C['C1']['mean'])
check('success gap, without the second machine (pp)', '25', 100 * S12['primary']['claims']['C1']['mean'])
mac = relabel['attacker_v3']['labels']
diff, seen = [], set()
for s in (9, 10, 11):
    for k, v in load(RUNS / f'v3/b1_adapter/pc_mirror/h48_relabel/attacker_v3_s{s}_clean7.json')['labels'].items():
        if k in seen or k not in mac:
            continue
        seen.add(k)
        if mac[k][0] is not None and v is not None:
            diff.append(1000 * (v - mac[k][0]))
check('setups driven by A on both machines', '135', len(diff))
check('cross-machine SD (ms)', '32', st.stdev(diff))

# ------------------------------------------------------------------------------------------------------ Abstract and conclusion
section('Abstract and conclusion')
check('improvements, ratio with/without transfer', '3', beat['Agent'].sum() / beat['No transfer'].sum())
check('mean gain at 16, ratio to no transfer', '2.5', G['Agent'][16].mean() / G['No transfer'][16].mean())
check('more than TuRBO-T at 16 (%)', '56', 100 * (G['Agent'][16].mean() / G['TuRBO-T'][16].mean() - 1))

# ------------------------------------------------------------------------------------------------------- Method settings (IV-V)
section('Method settings')
import ast  # noqa: E402


def defaults(path, func):
    """Default arguments of a function or method in a source file, read without importing it."""
    for node in ast.walk(ast.parse((ROOT / path).read_text())):
        if isinstance(node, ast.FunctionDef) and node.name == func:
            a = node.args
            return {x.arg: ast.literal_eval(d) for x, d in zip(a.args[len(a.args) - len(a.defaults):], a.defaults)
                    if isinstance(d, ast.Constant)}
    raise KeyError(func)


cfgs = [s['config'] for s in SD['Agent']] + [load(run_path(r['dir']) / 'state.json')['config'] for n, r in S2['runs'].items() if n.endswith('|V4')]
same = all({k: v for k, v in c.items() if k != 'history'} == {k: v for k, v in cfgs[0].items() if k != 'history'} for c in cfgs)
check('agent runs with one configuration (Driver D 10, A-C 15; only the history flag differs)', '25', len(cfgs) * same)
c = cfgs[0]
for what, printed, key in (('proposals per batch, up to', '256', 'n_cand'), ('trials per batch', '8', 'batch'), ('kappa (clicks per setting)', '2', 'max_clicks'),
                           ('C, crash value (s)', '-1', 'crash_reward'), ('s, gain scale (s)', '0.5', 'gain_scale'), ('critic steps per refit', '300', 'critic_steps'),
                           ('pre-training steps', '400', 'pretrain_steps'), ('pre-training anchors', '32', 'pretrain_anchors'), ('moves per anchor', '8', 'pretrain_samples'),
                           ('online epochs, up to', '10', 'ppo_epochs'), ('epsilon (clip)', '0.2', 'ppo_clip'), ('beta (mean penalty)', '0.2', 'mean_penalty'),
                           ('learning rate, pre-training', '0.003', 'pretrain_lr'), ('learning rate, critic fitting', '0.003', 'critic_lr'),
                           ('learning rate, online', '0.03', 'lr'), ('KL cap', '0.5', 'max_kl')):
    check(what, printed, c[key])
fit = defaults('cross_driver/dcsrl/ocd_critic.py', 'fit')
check('critic: AdamW steps on source data', '1500', fit['steps'])
check('critic: learning rate', '0.003', fit['lr'])
check('critic: units per SiLU layer', '64', fit['hidden'])
check('critics in the ensemble', '5', defaults('cross_driver/dcsrl/critic_search.py', 'train_critic')['members'])
check('policy: units in the tanh layer', '64', defaults('cross_driver/dcsrl/critic_search.py', '__init__')['hidden'])
turbo_L0 = next(ast.literal_eval(k.value) for n in ast.walk(ast.parse((ROOT / 'rlsetup/a3/baselines.py').read_text()))
          if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == 'TURBO' for k in n.value.keywords if k.arg == 'L0')
check('TuRBO initial width, share of each range (L0 on [-1, 1])', '0.16', turbo_L0 / 2)
tt_dirs = {run_path(r['dir'].replace('critic_ppo_history_obj_rank', 'xfer_turbo')) for n, r in S2['runs'].items() if n.endswith('|V4')}
check('stage-2 searches (90 + 15 TuRBO-T)', '105', len(S2['runs']) + sum((p / 'state.json').exists() for p in tt_dirs))
gate = {n.target.id: ast.literal_eval(n.value) for n in ast.walk(ast.parse((ROOT / 'rlsetup/ac/data.py').read_text()))
        if isinstance(n, ast.AnnAssign) and getattr(n.target, 'id', '').startswith('gate_') and isinstance(n.value, ast.Constant)}
check('feasibility gate: hold speed (m/s)', '85', gate['gate_speed_mps'])
check('feasibility gate: hold time (s)', '4', gate['gate_hold_s'])
check('feasibility gate: lowest ride height (m)', '0', gate['gate_min_height_m'])
import zipfile  # noqa: E402
D_RUN = ROOT / 'cross_driver/driver_d/runs/mac/D2/monza_ac_v3_jad'
d_ckpt = json.loads(zipfile.ZipFile(D_RUN / 'frozen/r6b_v3_3400k_run/checkpoints/r6b_v3_3400k.zip').read('data'))
check('Driver D steps on the revised model (M; a warm start resets the counter)', '3.4', d_ckpt['num_timesteps'] / 1e6)
init = load(D_RUN / 'frozen/r6b_v3_3400k_run/config.json')['init_from']
check("Driver D's original-model checkpoint (M steps, from its name)", '2.4', int(init.rsplit('_', 1)[1].split('k')[0]) / 1e3)

# -------------------------------------------------------------------------------------------------------------------------- report
def report():
    width = max(len(w) for _, w, *_ in RESULTS)
    failed = [r for r in RESULTS if not r[4]]
    last = None
    for sec, what, printed, value, ok in RESULTS:
        if VERBOSE or not ok:
            if sec != last:
                print(f'\n{sec}')
                last = sec
            shown = 'missing' if value is None else f'{value:.6g}'
            print(f"  {'ok  ' if ok else 'FAIL'} {what:<{width}}  paper {printed:>8}  computed {shown}")
    print(f'\n{len(RESULTS) - len(failed)} of {len(RESULTS)} numbers match the paper.')
    return failed


if __name__ == '__main__':
    sys.exit(1 if report() else 0)
