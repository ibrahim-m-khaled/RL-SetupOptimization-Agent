"""The analysis fixed in PLAN_28dec.md, written and tested before the first drive. Read only on drives, picks and labels.
  analyse.py 8 | 16 | confirm   [--home DIR] [--drives DIR]        writes <home>/result_<n>.json and winners.json (at 16)
Gain = AC default's lap (mean of its three earlier drives on that start) minus the setup's lap, over clean starts. Reward = gain, or -1 s if the driver could not drive it.
One search per method: descriptive numbers only, no test between the methods."""
if __package__:
    from .env import ROOT
else:
    from env import ROOT
import argparse, itertools, json, re
from pathlib import Path
import numpy as np
from scipy import stats
from rlsetup.ac.knobs import ACSetup, KNOBS
NAME = {'R': 'RL (V4)', 'B': 'TuRBO-T'}; STEP = np.array([k.step for k in KNOBS]); F = [k.field for k in KNOBS]
r3 = lambda x: None if x is None else round(float(x), 3)  # noqa: E731


def ci(d):
    d = np.asarray(d, float); h = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / len(d) ** .5 if len(d) > 1 else None
    return dict(mean=r3(d.mean()) if len(d) else None, half95=r3(h), n=len(d))


def clicks(a, b): return np.array([(a[f] - b[f]) for f in F]) / STEP
def norm(s): return np.asarray(ACSetup.from_dict(s).to_normalized(), float)


def spread(ps, key, anchor):
    X = [norm(p[key]) for p in ps]; c = [clicks(p[key], anchor) for p in ps]
    return dict(pairwise=r3(np.mean([np.linalg.norm(a - b) for a, b in itertools.combinations(X, 2)])), to_incumbent=r3(np.mean([np.linalg.norm(x - norm(anchor)) for x in X])),
                knobs_changed=r3(np.mean([(np.abs(k) > 1e-9).sum() for k in c])), clicks_per_changed_knob=r3(np.mean([np.abs(k[np.abs(k) > 1e-9]).mean() if (np.abs(k) > 1e-9).any() else 0 for k in c])))


def load(home, batches):
    lab, picks = {}, {a: [] for a in 'RB'}; ex = {}
    for b in batches:
        det = {(d['arm'], d['pick']): (st, d) for st, d in json.load(open(home / f'labels/b{b}_detail.json')).items()}
        for a in 'RB':
            P = json.load(open(home / f'picks/{a}{b}.json')); ex[a, b] = P
            for p in P['picks']: st, d = det[a, p['name']]; assert d['digest'] == p['digest']; picks[a].append({**p, 'batch': b, 'stem': st, **{k: d[k] for k in ('gain', 'drivable', 'reward', 'clean', 'failed', 'lost', 'reps', 'failed_starts', 'lost_starts', 'starts')}})
    return picks, ex


def common(s1, s2):
    """Lap of s1 minus lap of s2 on the starts clean in both [s]."""
    return [s1[t][1] - s2[t][1] for t in s1 if s1[t][0] == 'clean' and t in s2 and s2[t][0] == 'clean']


def minutes(home, batches):
    """Minutes per arm in the game, from the PC's block logs copied to <home>/logs: main drives and repeats."""
    out = {}
    for f in sorted(f for b in batches for f in (home / 'logs').glob(f'block_b{b}*.log')):
        t0 = None
        for l in f.read_text(errors='ignore').replace('\0', '').splitlines():
            m = re.match(r'\S*?(\d\d) (\d\d):(\d\d):(\d\d) (\S+) (\(dcsrl_\S+?h2h_(\w+?)\d*_|end:)', l)
            if not m: continue
            t = int(m[1]) * 86400 + int(m[2]) * 3600 + int(m[3]) * 60 + int(m[4])
            if m[7]: t0, arm = t, {'RL': 'R', 'TT': 'B'}.get(m[7])
            elif t0 is not None and arm: k = out.setdefault(arm, dict(drives=0, minutes=0., repeat_drives=0, repeat_minutes=0.)); r = 'r' in m[5]; k['repeat_drives' if r else 'drives'] += 1; k['repeat_minutes' if r else 'minutes'] = round(k['repeat_minutes' if r else 'minutes'] + (t - t0) / 60, 1); t0 = None
    return out


def main(n, home):
    B = [1] if n == 8 else [1, 2]; picks, ex = load(home, B); res = dict(evaluations=n)
    for a in 'RB':
        P = picks[a]; assert len(P) == n; r = {}; best = lambda ps: max((p for p in ps if p['drivable']), key=lambda p: p['gain'], default=None)  # noqa: E731
        w = best(P); r['1_best'] = dict(improvement=max(0., r3(w['gain'])) if w else 0., pick=w and w['name'], gain=w and ci([d for d in gains(w)]), default_kept=not w or w['gain'] <= 0)
        r['2_batches'] = {b: dict(mean_reward=r3(np.mean([p['reward'] for p in q])), mean_gain_drivable=r3(np.mean([p['gain'] for p in q if p['drivable']])) if any(p['drivable'] for p in q) else None, drivable=sum(p['drivable'] for p in q), of=len(q),
                                  clean=sum(p['clean'] for p in q), valid=sum(p['clean'] + p['failed'] for p in q), lost_for_technical_reasons=sum(p['lost'] for p in q), repeats=sum(p['reps'] for p in q), faster_than_default=sum(p['drivable'] and p['gain'] > 0 for p in q))
                          for b in B for q in [[p for p in P if p['batch'] == b]]}
        r['2_batches']['all'] = dict(mean_reward=r3(np.mean([p['reward'] for p in P])), drivable=sum(p['drivable'] for p in P), of=n)
        if n == 16:
            w1, w2 = best(P[:8]), best(P[8:]); b1 = max(0., w1['gain']) if w1 else 0.; b2 = max(b1, w2['gain'] if w2 else b1)
            r['3_second_batch'] = dict(best_after_8=r3(b1), best_after_16=r3(b2), added=r3(b2 - b1), mean_reward_change=r3(np.mean([p['reward'] for p in P[8:]]) - np.mean([p['reward'] for p in P[:8]])))
            r['4_beats_first_batch_incumbent'] = dict(setups_above=sum(p['drivable'] and p['gain'] > b1 for p in P[8:]), improved=b2 > b1, best_of_batch2=w2 and w2['name'], incumbent=w1['name'] if w1 and w1['gain'] > 0 else 'default',
                                                      same_starts_faster_by=ci([-x for x in common(w2['starts'], w1['starts'])]) if w1 and w2 and w1['gain'] > 0 else None)
        r['5_spread'] = {b: {**{s: spread([p for p in P if p['batch'] == b], k, ex[a, b]['extra']['anchor']['own_setup'] if k == 'own_setup' else to_ac(ex[a, b]['extra']['anchor'])) for s, k in (('simulator_knobs', 'own_setup'), ('ac_knobs', 'setup'))}, 'incumbent': 'default' if ex[a, b]['extra']['anchor']['is_default'] else next(p['name'] for p in P if p['digest'] == ex[a, b]['extra']['anchor']['digest'])} for b in B}
        r['6_predicted'] = {}
        for b in B + (['all'] if n == 16 else []):
            q = [p for p in P if b in ('all', p['batch']) and p['gain'] is not None]; x, y = np.array([p['pred_gain'] for p in q]), np.array([p['gain'] for p in q])
            r['6_predicted'][b] = dict(n=len(q), rank_correlation=r3(stats.spearmanr(x, y)[0]) if len(q) > 2 else None, mean_predicted=r3(x.mean()) if len(q) else None, mean_actual=r3(y.mean()) if len(q) else None, mean_abs_error=r3(np.abs(x - y).mean()) if len(q) else None,
                                       **({'mean_predicted_validity': r3(np.mean([p['pred_valid'] for p in P if b in ('all', p['batch'])]))} if a == 'R' else {}))
        r['7_time'] = dict(planning_s={b: ex[a, b]['planning_s'] for b in B}, driving=minutes(home, B).get(a))
        r['failed_starts'] = {p['name']: p['failed_starts'] for p in P if p['failed_starts']}; r['lost_starts'] = {p['name']: p['lost_starts'] for p in P if p['lost_starts']}; r['picks'] = {p['name']: dict(ac=p['digest'], gain=r3(p['gain']), drivable=p['drivable'], clean=p['clean'], failed=p['failed'], lost=p['lost'], reps=p['reps'], predicted=r3(p['pred_gain'])) for p in P}
        r['replaced_same_ac_setup'] = ex[a, B[-1]]['replaced_same_ac_setup']; res[NAME[a]] = r
    d = [np.array([p['reward'] for p in picks[a]]) for a in 'RB']; res['between'] = dict(best_RL_minus_TuRBO_T=r3(res[NAME['R']]['1_best']['improvement'] - res[NAME['B']]['1_best']['improvement']), mean_reward_RL_minus_TuRBO_T=r3(d[0].mean() - d[1].mean()), same_ac_setup_in_both=len({p['digest'] for p in picks['R']} & {p['digest'] for p in picks['B']}))
    json.dump(res, open(home / f'result_{n}.json', 'w'), indent=1, default=str); print(json.dumps(res, indent=1, default=str))
    if n == 16:
        W = {}
        for a in 'RB': w = max((p for p in picks[a] if p['drivable']), key=lambda p: p['gain'], default=None); W[a] = w and dict(name=w['name'], digest=w['digest'], setup=w['setup'], selection_gain=w['gain'], stem=w['stem'])
        json.dump(W, open(home / 'winners.json', 'w'), indent=1)


def gains(p):
    if __package__:
        from . import read_result as rr
    else:
        import read_result as rr
    return [rr.DM[t] - v[1] for t, v in p['starts'].items() if v[0] == 'clean']
def to_ac(anchor):
    import knob_map as km; s = km.mapped(ACSetup.from_dict(anchor['own_setup']).to_dict(), json.load(open(ROOT / 'runs/ac/knob_map/mapping_v1_frozen.json'))); assert s.digest() == anchor['digest']; return s.to_dict()


def confirm(home):
    D = {d['arm']: d for d in json.load(open(home / 'labels/confirm_detail.json')).values()}; W = json.load(open(home / 'winners.json')); out = {}
    for a in 'RB':
        if a not in D: out[NAME[a] + ' winner against the default'] = 'no setup faster than the default was found: the default stays'; continue
        out[NAME[a] + ' winner against the default'] = dict(pick=W[a]['name'], gain_when_selected=r3(W[a]['selection_gain']), faster_than_todays_default_by=ci([-x for x in common(D[a]['starts'], D['default']['starts'])]), against_the_old_default_reference=r3(D[a]['gain']),
                                                                       clean=D[a]['clean'], failed=D[a]['failed'], lost=D[a]['lost'], drivable=D[a]['drivable'])
    out['RL winner faster than TuRBO-T winner by'] = ci([-x for x in common(D['R']['starts'], D['B']['starts'])]) if 'R' in D and 'B' in D else None; out['default today against its old reference'] = dict(gain=r3(D['default']['gain']), clean=D['default']['clean'], failed=D['default']['failed'], lost=D['default']['lost'])
    json.dump(out, open(home / 'result_confirm.json', 'w'), indent=1); print(json.dumps(out, indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('what', choices=['8', '16', 'confirm']); p.add_argument('--home', default=str(ROOT / 'runs/ac_h2h_28dec')); p.add_argument('--drives'); a = p.parse_args(); h = Path(a.home)
    confirm(h) if a.what == 'confirm' else main(int(a.what), h)
