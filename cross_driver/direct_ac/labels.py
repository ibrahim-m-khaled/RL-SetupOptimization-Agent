"""Labels of the head-to-head from the drive folders (PLAN_28dec.md). Read only on the drives; writes <home>/labels and a list of repeats.
  labels.py 1 | 2 | confirm [--home DIR] [--drives DIR]
States and score = direct_ac/read_result.py, unchanged: last try per start counts; lost = telemetry fault or gearbox stuck in neutral; gain = AC
default (mean of its three earlier drives on that start) minus lap, over clean starts; drivable = standard start not failed, at most one other failed, at least 3 clean.
A technical loss is never counted as a failure: undecided = fewer than 3 clean starts, standard start not failed, at most one other start failed. Then the lost starts
are driven again in a fresh game, at most twice (_rep1, _rep2); starts with an outcome are never repeated. Still undecided after that: the search waits for a person.
Label for the search = gain if drivable, null if the driver could not drive it. Each arm's file holds that arm's own drives only."""
import argparse, json, os, re, sys
from pathlib import Path
if __package__:
    from . import read_result as rr
else:
    import read_result as rr
ROOT = Path(__file__).resolve().parents[1]; MAXREP = 2


def undecided(s): return not s['drivable'] and s['clean'] < 3 and not s['std_failed'] and s['other_failed'] <= 1


def look(stem):
    S = rr.one(stem); s = rr.score(S); f = [t for t in S if S[t]['state'] == 'failed']
    lost = [t for t in rr.TAGS if t in S and S[t]['state'] == 'lost']; reps = len([d for d in os.listdir(rr.D) if re.fullmatch(re.escape(stem) + r'_rep\d', d)])
    return S, {**s, 'n_starts': len(S), 'std_failed': 'standard' in f, 'other_failed': len([t for t in f if t != 'standard']), 'lost_starts': lost, 'reps': reps, 'failed_starts': {t: S[t]['end'] for t in f}}


def main(which, home):
    tag = f'b{which}' if which in '12' else 'confirm'; M = json.load(open(home / f'jobs/{tag}_manifest.json'))['files']; rep, wait, out = [], [], {}
    for f in M:
        S, s = look(f['stem']); assert s['n_starts'] == 9, (f['stem'], s['n_starts'])
        s.update(arm=f['arm'], pick=f['pick'], digest=f['digest'], starts={t: (v['state'], v['lap'], v['end'], v['rep']) for t, v in S.items()}); out[f['stem']] = s
        need = undecided(s) if tag != 'confirm' else bool(s['lost_starts'])
        if need:
            (rep if s['reps'] < (MAXREP if tag != 'confirm' else 1) else wait).append((f, s))
    for st, s in out.items(): print(st[6:].ljust(46), s['pick'].ljust(8), 'clean', s['clean'], 'failed', s['failed'], 'lost', s['lost'], 'reps', s['reps'], 'gain', None if s['gain'] is None else round(s['gain'], 3), 'drivable' if s['drivable'] else 'UNDECIDED' if undecided(s) else 'not drivable')
    r = max([s['reps'] for _, s in rep], default=0) + 1
    jobs = [dict(name=f"{f['stem'].split('_')[1]}r{s['reps'] + 1}", stem=f['stem'], out=f"{f['stem']}_rep{s['reps'] + 1}", alts=','.join(t[3:] for t in s['lost_starts'] if t != 'standard')) for f, s in rep]
    for j in jobs:                                                                      # only the standard start lost: the runner needs one alternate; its result is not used (that start already has an outcome)
        if not j['alts']: j['alts'] = '0'
    (home / 'labels').mkdir(exist_ok=True); json.dump(out, open(home / f'labels/{tag}_detail.json', 'w'), indent=1)
    if jobs: json.dump(jobs, open(home / f'jobs/{tag}_rep{r}.json', 'w'), indent=1); print('REPEATS', tag, r, ' '.join(f"{j['name']}:{j['alts']}" for j in jobs)); return 2
    if wait and tag != 'confirm': print('WAIT', ' '.join(f['pick'] for f, _ in wait), 'still undecided after', MAXREP, 'repeats'); return 3
    if tag != 'confirm':
        for a in 'RB':
            p = home / f'labels/{a}.json'; L = json.load(open(p)) if p.exists() else {}; new = {s['digest']: (s['gain'] if s['drivable'] else None) for s in out.values() if s['arm'] == a}
            assert len(new) == 8 and all(k not in L or L[k] == v for k, v in new.items()), 'a saved label would change'
            json.dump({**L, **new}, open(p, 'w'), indent=1)
    print('LABELS COMPLETE', tag); return 0


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('which', choices=['1', '2', 'confirm']); p.add_argument('--home', default=str(ROOT / 'runs/ac_h2h_28dec')); p.add_argument('--drives', default=rr.D)
    a = p.parse_args(); rr.D = str(Path(a.drives).resolve()) + '/'; sys.exit(main(a.which, Path(a.home)))
