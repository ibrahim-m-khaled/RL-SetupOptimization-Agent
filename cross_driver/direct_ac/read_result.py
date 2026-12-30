"""The reading fixed in PLAN_27dec.md, written before the first drive. Read only.
  python3 -B read_result.py                 the test itself (drives 210-218, 221-228)
  python3 -B read_result.py selftest        the same code on drives of 14-27 Dec, to check it against ac_gain.py (no meaning as a comparison)
Per start: the last try counts. Lost = telemetry fault, or stuck in neutral (AC gear 1 while moving for more than 0.6 s, the rule of 27 Dec 11:25).
Gain = default lap (mean of its three drives on that start) minus lap, on clean starts. Drivable = standard start not failed, at most one other start
failed, at least three clean. Reward = gain if drivable, else -1 s. Repeats of a drive ('_rep1') replace the starts that were lost, nothing else."""
import glob, gzip, json, re, sys
from pathlib import Path
import numpy as np
if __package__:
    from . import ac_gain
else:
    import ac_gain
B = ac_gain.B; D = str(Path(__file__).resolve().parents[1] / 'runs/ac/pc/drive/real_a_v3') + '/'
TAGS = ac_gain.TAGS; _, DEF = ac_gain.table('real_a_v3'); DM = {t: float(np.mean(v)) for t, v in DEF.items() if v}


def neutral(path):
    """Longest time in neutral while moving [s] in one try's packets."""
    best, s = 0., None
    with gzip.open(path, 'rt') as f:
        for l in f:
            x = json.loads(l)
            if 'event' in x: continue
            if x['actualGear'] == 1 and x['speed'] > 5:
                s = x['timestamp_ac'] if s is None else s; best = max(best, x['timestamp_ac'] - s)
            else: s = None
    return best


def one(drive):
    out = {}
    for d in [drive] + sorted(glob.glob(D + drive + '_rep*')):
        d = d if Path(d).is_absolute() else D + d
        for t in TAGS:
            fs = sorted(glob.glob(f'{d}/{t}_try[0-9].json'))
            if not fs or (t in out and out[t]['state'] != 'lost'): continue
            j = json.load(open(fs[-1])); r = j.get('result') or {}
            if j.get('error') or not r: st = 'lost'
            elif r.get('clean'): st = 'clean'
            else: st = 'lost' if neutral(fs[-1].replace('.json', '_packets.jsonl.gz')) > .6 else 'failed'
            out[t] = dict(state=st, lap=r.get('lap2_s') if st == 'clean' else None, end=(r.get('termination') or r.get('truncation') or 'fault'), rep='_rep' in d)
    return out


def score(S):
    c = [t for t in S if S[t]['state'] == 'clean']; f = [t for t in S if S[t]['state'] == 'failed']
    d = [DM[t] - S[t]['lap'] for t in c]
    ok = 'standard' not in f and len([t for t in f if t != 'standard']) <= 1 and len(c) >= 3
    g = float(np.mean(d)) if len(c) >= 3 else None
    return dict(clean=len(c), failed=len(f), lost=len(S) - len(c) - len(f), gain=g, drivable=ok, reward=g if ok else -1.)


def boot(a, b, n=10000):
    rng = np.random.default_rng(0); a, b = np.asarray(a), np.asarray(b)
    x = rng.choice(a, (n, len(a))).mean(1) - rng.choice(b, (n, len(b))).mean(1)
    return float(a.mean() - b.mean()), float(np.percentile(x, 5)), float(np.percentile(x, 95))


def main(arms, anchor, pred=None):
    R = {}
    for a, ds in {**arms, 'anchor': anchor}.items():
        for d in ds: S = one(d); R[d] = dict(arm=a, **score(S), starts={t: (v['state'][:1], v['lap'] and round(v['lap'], 3)) for t, v in S.items()})
    for d, r in R.items(): print(f"{r['arm']:6s} {d[6:44]:40s} clean {r['clean']} failed {r['failed']} lost {r['lost']}  gain {'  none' if r['gain'] is None else format(r['gain'], '+.3f')}  drivable {r['drivable']!s:5}  reward {r['reward']:+.3f}")
    T, C = ([r for r in R.values() if r['arm'] == k] for k in 'TC')
    m = boot([r['reward'] for r in T], [r['reward'] for r in C])
    print(f"\n1. MAIN mean reward: tuned {np.mean([r['reward'] for r in T]):+.3f} s, current {np.mean([r['reward'] for r in C]):+.3f} s, difference {m[0]:+.3f} s, 90 % interval {m[1]:+.3f} to {m[2]:+.3f}:",
          'tuning helped in this test' if m[1] > 0 else 'the tuned critic\'s setups were worse' if m[2] < 0 else 'not shown')
    gt, gc = [r['gain'] for r in T if r['gain'] is not None], [r['gain'] for r in C if r['gain'] is not None]
    if gt and gc: q = boot(gt, gc); print(f"2. mean gain over the default: tuned {np.mean(gt):+.3f} s ({len(gt)} setups), current {np.mean(gc):+.3f} s ({len(gc)}), difference {q[0]:+.3f} [{q[1]:+.3f}, {q[2]:+.3f}]; best {max(gt):+.3f} against {max(gc):+.3f}")
    for k, A in (('tuned', T), ('current', C)): print(f"   {k}: clean {sum(r['clean'] for r in A)} of {sum(r['clean'] + r['failed'] for r in A)} valid starts, lost {sum(r['lost'] for r in A)}, drivable {sum(r['drivable'] for r in A)} of {len(A)}")
    an = [r['gain'] for r in R.values() if r['arm'] == 'anchor' and r['gain'] is not None]
    if an: print(f"   starting setup 206, {len(an)} drives: {', '.join(format(x, '+.3f') for x in an)}, mean {np.mean(an):+.3f}; faster than it: tuned {sum(g > np.mean(an) for g in gt)} of {len(T)}, current {sum(g > np.mean(an) for g in gc)} of {len(C)}")
    if pred:
        from scipy.stats import spearmanr
        P = {p['name']: p for p in pred}; n = [d for d in R if R[d]['arm'] in 'TC' and R[d]['gain'] is not None and d in P]
        for k, f in (('tuned', lambda p: p['T_gain']), ('current', lambda p: p.get('C_gain_sim', p['C_gain_ac']))):
            print(f"3. rank correlation of the {k} critic's predicted gain with AC, {len(n)} new setups: {spearmanr([f(P[d]) for d in n], [R[d]['gain'] for d in n])[0]:+.2f}")
    return R


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'selftest':
        o, _ = ac_gain.table('real_a_v3'); nm = [d for r in o.values() for d in r['drives'][:1] if len(r['drives']) == 1 and '_v3_s' in d]
        R = main({'T': nm[:8], 'C': nm[8:16]}, ['dcsrl_206_real_a_v3_s11_turbo_f3554e53_mapped'])
        g = {r['drives'][0]: r for r in o.values()}; bad = [d for d in R if R[d]['gain'] is not None and abs(R[d]['gain'] - g[d]['gain']) > 1e-9 or R[d]['clean'] != g[d]['clean']]
        print('selftest: gains and clean counts equal ac_gain.py for', len(R) - len(bad), 'of', len(R), bad)
    else:
        m = json.load(open(B + 'setups_acft_27dec/manifest.json'))['files'][1:]
        R = main({a: [f['setup_id'] for f in m if f['arm'] == a] for a in 'TC'}, ['dcsrl_206_real_a_v3_s11_turbo_f3554e53_mapped', m[0]['setup_id']], json.load(open(B + 'predictions_before_driving.json')))
        json.dump(R, open(B + 'result.json', 'w'), indent=1)
