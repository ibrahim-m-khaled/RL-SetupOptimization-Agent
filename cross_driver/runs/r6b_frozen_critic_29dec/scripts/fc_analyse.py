"""fc_analyse.py K: the comparisons fixed in PLAN_29dec.md at K = 16, 24, 32, 40 or 48 evaluations -> report/at_K.md and .json.
Paired only for the frozen-critic variant against the original V4 (same seed, same first 16 evaluations); every other arm was generated
independently and is compared unpaired (Welch)."""
import itertools
import json
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import fc_core as C                                                   # noqa: E402
import numpy as np                                                    # noqa: E402
from scipy import stats                                               # noqa: E402

R, KS = C.R, (16, 24, 32, 40, 48)
FC, V4 = 'V4 frozen critic', 'Original V4'
ARMS = {FC: C.rdir_of, V4: R.run_dir, 'RL without transfer': lambda r: R.OUT_DIR / f'r6b_notransfer_rl_r{r}',
        'TuRBO-T': lambda r: R.OUT_DIR / f'r6b_xfer_turbo_r{r}', 'TuRBO': lambda r: R.BASE_DIR / f'turbo_restart_r{r}',
        'CMA-ES': lambda r: R.BASE_DIR / f'cma_r{r}'}


def labels(d):
    ev = sorted(json.loads((d / 'state.json').read_text())['evals'], key=lambda e: e['j'])
    return [(e['key'], e['label_s']) for e in ev]


def gain(labs, k):
    """ms saved over the default by the fastest valid setup among the first k evaluations."""
    return 1000 * (R.DEFAULT_LABEL - min(x for _, x in labs[:k] if x is not None))


def paired(a, b):
    """a - b over the repeats that have both: mean, 95 % t-interval, median, exact two-sided sign-flip p, counts."""
    d = np.array([a[r] - b[r] for r in sorted(set(a) & set(b))])
    out = {'n': len(d), 'diffs': d.round(3).tolist(), 'mean': float(d.mean()), 'median': float(np.median(d)),
           'better': int((d > 1e-9).sum()), 'equal': int((abs(d) <= 1e-9).sum()), 'worse': int((d < -1e-9).sum())}
    if len(d) > 1:
        h = float(stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / len(d) ** .5)
        flips = np.array(list(itertools.product((1, -1), repeat=len(d))))
        out.update(sd=float(d.std(ddof=1)), lo=out['mean'] - h, hi=out['mean'] + h,
                   p_signflip=float((abs((flips * d).mean(1)) >= abs(d.mean()) - 1e-9).mean()))
    return out


def welch(a, b):
    x, y = np.array(list(a.values())), np.array(list(b.values()))
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    m, h = float(x.mean() - y.mean()), float(stats.t.ppf(.975, df) * (vx + vy) ** .5)
    return {'mean': m, 'lo': m - h, 'hi': m + h}


def job_times():
    """{setup: simulator seconds of the job that measured it}, over every saved Driver D search."""
    out = {}
    for d in [*R.baseline_dirs(), *sorted(R.OUT_DIR.glob('*_r*')), *[C.rdir_of(r) for r in C.REPEATS]]:
        for f in (d / 'jobs').glob('*/result.json'):
            q = json.loads(f.read_text())
            out.setdefault(q.get('setup_digest', f.parent.name.split('_')[1]), q.get('wall_s'))
    return out


def run(K, arms=ARMS, title=''):
    data = {a: {r: L for r in C.REPEATS if (f(r) / 'state.json').exists() and len(L := labels(f(r))) >= K} for a, f in arms.items()}
    G = {a: {k: {r: gain(L, k) for r, L in d.items()} for k in KS if k <= K} for a, d in data.items()}
    res = {'K': K, 'written': time.strftime('%F %T'), 'repeats': {a: sorted(d) for a, d in data.items()}, 'gain_ms': G, 'arms': {}}
    for a, d in data.items():
        if d:
            new = [x is not None for L in d.values() for _, x in L[8:K]]
            late = [x is not None for L in d.values() for _, x in L[16:K]]
            res['arms'][a] = {'n': len(d), 'valid_pct_9_to_K': 100 * float(np.mean(new)), 'valid_pct_17_to_K': 100 * float(np.mean(late)) if late else None,
                              **{f'g{k}': {'mean': st.mean(v.values()), 'sd': st.stdev(v.values()) if len(v) > 1 else None, 'median': st.median(v.values())}
                                 for k, v in G[a].items()}}
    if data[FC]:
        res['paired_vs_V4'] = {k: paired(G[FC][k], G[V4][k]) for k in G[FC]}
        res['paired_increment_after_16'] = paired({r: G[FC][K][r] - G[FC][16][r] for r in G[FC][K]}, {r: G[V4][K][r] - G[V4][16][r] for r in G[V4][K]})
        share = lambda L: 100 * float(np.mean([x is not None for _, x in L[16:K]]))  # noqa: E731
        if K > 16:
            res['paired_valid_pct_17_to_K'] = paired({r: share(L) for r, L in data[FC].items()}, {r: share(L) for r, L in data[V4].items()})
        if len(data[FC]) > 1:
            res['welch_vs'] = {a: {k: welch(G[FC][k], G[a][k]) for k in G[FC]} for a in arms if a not in (FC, V4)}
            res['welch_V4_vs'] = {a: {k: welch(G[V4][k], G[a][k]) for k in G[V4]} for a in arms if a not in (FC, V4)}
        T, tm = job_times(), {}
        for a in (FC, V4):
            other = {r: sum(b['other_s'] for b in json.loads((arms[a](r) / 'timing.json').read_text())['batches'][1:K // 8 - 1]) for r in data[a]}
            sim = {r: sum(T.get(k) or 0 for k, _ in L[16:K]) for r, L in data[a].items()}
            tm[a] = {'planning_s_per_search_17_to_K': st.mean(other.values()), 'simulator_slot_h_per_search_17_to_K': st.mean(sim.values()) / 3600}
        res['time'] = tm
    f1 = lambda x: '–' if x is None else f'{x:.1f}'  # noqa: E731
    ks = [k for k in KS if k <= K]
    L = [f'# Driver D after {K} evaluations{title}', '', f"Written {res['written']}. Exploratory ablation, see PLAN_29dec.md. Gains over the default in ms.", '',
         '| Method | Searches | ' + ' | '.join(f'@{k}: mean (SD), median' for k in ks) + f' | Valid, trials 9–{K} (%) |', '|---|' + '---|' * (len(ks) + 2)]
    for a, s in res['arms'].items():
        L.append(f"| {a} | {s['n']} | " + ' | '.join(f"{f1(s[f'g{k}']['mean'])} ({f1(s[f'g{k}']['sd'])}), {f1(s[f'g{k}']['median'])}" for k in ks) + f" | {f1(s['valid_pct_9_to_K'])} |")
    if 'paired_vs_V4' in res:
        L += ['', '## Frozen critic minus original V4, paired by repeat (ms)', '', '| Trials | n | Mean [95 % t-interval] | Median | Better / equal / worse | Sign-flip p |', '|---|---|---|---|---|---|']
        row = lambda n, q: f"| {n} | {q['n']} | {q['mean']:+.1f} [{f1(q.get('lo'))}, {f1(q.get('hi'))}] | {q['median']:+.1f} | {q['better']} / {q['equal']} / {q['worse']} | {q.get('p_signflip', float('nan')):.3f} |"  # noqa: E731
        L += [row(f'@{k}', q) for k, q in res['paired_vs_V4'].items()] + [row(f'gain added after 16, up to {K}', res['paired_increment_after_16'])]
        if K > 16:
            L.append(row(f'valid share, trials 17–{K} (points)', res['paired_valid_pct_17_to_K']))
        L += ['', '## Individual repeats (ms)', '', '| Repeat | ' + ' | '.join(f'@{k} frozen / V4' for k in ks) + ' |', '|---|' + '---|' * len(ks)]
        L += [f'| r{r} | ' + ' | '.join(f'{G[FC][k][r]:.1f} / {G[V4][k][r]:.1f}' for k in ks) + ' |' for r in sorted(data[FC])]
        if 'welch_vs' in res:
            L += ['', '## Against independently generated searches, unpaired (Welch 95 % intervals, ms)', '', '| Comparison | ' + ' | '.join(f'@{k}' for k in ks) + ' |', '|---|' + '---|' * len(ks)]
            for nm, key in ((FC, 'welch_vs'), (V4, 'welch_V4_vs')):
                L += [f'| {nm} − {a} | ' + ' | '.join(f"{q[k]['mean']:+.1f} [{q[k]['lo']:.1f}, {q[k]['hi']:.1f}]" for k in ks) + ' |' for a, q in res[key].items()]
        L += ['', '## Time per search, trials 17 to ' + str(K), '', '| Method | Planning (s) | Simulator (slot-hours, eight run at once) |', '|---|---|---|']
        L += [f"| {a} | {t['planning_s_per_search_17_to_K']:.1f} | {t['simulator_slot_h_per_search_17_to_K']:.2f} |" for a, t in res['time'].items()]
    return res, '\n'.join(L) + '\n'


if __name__ == '__main__':
    K = int(sys.argv[1])
    res, md = run(K)
    (C.HOME / 'report').mkdir(exist_ok=True)
    (C.HOME / 'report' / f'at_{K}.json').write_text(json.dumps(res, indent=1, default=float))
    (C.HOME / 'report' / f'at_{K}.md').write_text(md)
    print(md)
