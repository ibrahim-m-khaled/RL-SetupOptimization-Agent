"""The pre-registered stage-2 inference (runs/v3/rl_fix_prereg.md: amendment 2, clarified by amendment 3). Pure functions, no I/O;
scripts/stage2_analysis.py loads the searches and calls these. Written and tested (tests/test_stage2_stats.py) on synthetic data
before any stage-2 search exists (23 Dec 2026, 3rd review).

Test statistic (amendment 2, point 1): T = the SUM over sessions of the paired differences minus the null value. The sign of each
CLUSTER'S SUM is flipped in all 2^K patterns, and the one-sided p is the share of patterns whose T is at least the observed T (the
observed pattern included). Cluster SUMS, not cluster means: with unequal cluster sizes (1, 2, 2 sessions per driver) the two weight
sessions differently and can change a Holm decision (3rd review; the regression test has such a case).

Assumption (amendment 3): p is exact if, under H0, flipping the signs of the cluster sums leaves their joint distribution
unchanged (sufficient: independent clusters, each sum symmetric about the null value). Enumerating every pattern makes p exact under
that assumption; it does not make the assumption true. g48 is floored at 0 (skew), and a driver's three clusters share the driver
model, default setup and transfer critic (possible dependence), so every result is reported with its per-cluster values.

Claims (one-sided; Holm over the six at family-wise 0.025; C4 and C5 intersection-union over the two baselines, p = the larger):
  C1  V4 improves on the start in more sessions than V0: d = 1[g48(V4) > 0] - 1[g48(V0) > 0]
  C2  V4 > V0           d = g48(V4) - g48(V0)
  C3  V4 > E            d = g48(V4) - g48(E)          (online actor learning)
  C4  V4 non-inferior to TuRBO and to CMA-ES at 0.05 s:  d_B = g48(V4) - g48(B) + 0.05, p = max over B
  C5  V4 > TuRBO and > CMA-ES:                           d_B = g48(V4) - g48(B),        p = max over B
  C6  E > R             d = g48(E) - g48(R)           (RL pre-training given critic selection)
Secondary, never claims (unadjusted p, labelled secondary): the same with E in place of V4 (C1, C2, C4, C5), V4 - R, g16 versions.
"""
import itertools

import numpy as np

ALPHA = 0.025
MARGIN = 0.05
CLAIMS = ('C1', 'C2', 'C3', 'C4', 'C5', 'C6')
BASELINES = ('TuRBO', 'CMA')


def cluster_of(driver, session):
    """Sessions sharing a learning-off run (s mod 3) form one cluster per driver: r0 {s9}, r1 {s7, s10}, r2 {s8, s11}."""
    return f'{driver}|r{int(session) % 3}'


def sign_patterns(k):
    """All 2^k sign vectors; row 0 is all +1 (the observed pattern)."""
    return np.array(list(itertools.product([1., -1.], repeat=k)))


def cluster_sums(diffs, clusters, null=0.):
    labels = sorted(set(clusters))
    d = np.asarray(diffs, float) - null
    cl = np.asarray(clusters)
    sums = np.array([d[cl == lab].sum() for lab in labels])
    sizes = np.array([int((cl == lab).sum()) for lab in labels])
    return labels, sums, sizes


def flip_test(diffs, clusters, null=0.):
    """Exact one-sided cluster sign-flip test of 'the mean difference exceeds `null`' (amendment 2). Returns a dict with p, the
    observed statistic T (sum over sessions of diff - null), and the per-cluster sums and sizes."""
    diffs = np.asarray(diffs, float)
    if len(diffs) != len(clusters) or not len(diffs):
        raise ValueError('one cluster label per session difference is needed')
    if not np.all(np.isfinite(diffs)):
        raise ValueError('non-finite session difference')
    labels, sums, sizes = cluster_sums(diffs, clusters, null)
    t = sign_patterns(len(labels)) @ sums
    tol = 1e-9 * (1. + np.abs(sums).sum())       # float ties (e.g. a zero cluster sum) count as "at least as large": conservative
    p = float(np.mean(t >= t[0] - tol))
    return {'p': p, 'T': float(t[0]), 'n_patterns': int(len(t)), 'clusters': labels, 'cluster_sums': sums.tolist(),
            'cluster_sizes': sizes.tolist(), 'null': float(null)}


def holm(pvals, alpha=ALPHA):
    """Holm's step-down over a dict {name: p}: sort ascending (ties in the dict's order); the j-th smallest (j = 1..m) is rejected
    if it and every smaller one satisfy p <= alpha / (m - j + 1). Returns {name: {'p', 'threshold', 'rank', 'rejected'}}."""
    names = list(pvals)
    order = sorted(range(len(names)), key=lambda i: (pvals[names[i]], i))
    m, out, going = len(names), {}, True
    for j, i in enumerate(order, start=1):
        thr = alpha / (m - j + 1)
        going = going and pvals[names[i]] <= thr
        out[names[i]] = {'p': float(pvals[names[i]]), 'threshold': thr, 'rank': j, 'rejected': bool(going)}
    return out


def iut(ps):
    """Intersection-union test (Berger 1982): the claim holds only if every component holds; p = the largest component p."""
    return float(max(ps))


def bootstrap_interval(diffs, clusters, n=10000, seed=0, level=0.95):
    """Descriptive only (amendment 2: probably too narrow with 9 clusters): percentile interval of the mean over sessions, resampling
    clusters with replacement (numpy default_rng(seed))."""
    _, sums, sizes = cluster_sums(diffs, clusters)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), (n, len(sums)))
    means = sums[idx].sum(1) / sizes[idx].sum(1)
    q = (1 - level) / 2
    return [float(np.quantile(means, q)), float(np.quantile(means, 1 - q))]


def gains(start_lap, labels, ks=(16, 48)):
    """g_k = max(0, start lap - the fastest valid lap among the first k new setups); labels in driving order, None = invalid."""
    out = {}
    for k in ks:
        valid = [x for x in labels[:k] if x is not None]
        out[f'g{k}'] = max(0., start_lap - min(valid)) if valid else 0.
    return out


def describe(diffs, sessions, clusters, null=0.):
    """Effect size and the per-cluster values that go with every test."""
    diffs = np.asarray(diffs, float)
    drivers = sorted({c.split('|')[0] for c in clusters})
    signs = {dr: {'pos': int(sum(1 for d, c in zip(diffs, clusters) if c.startswith(dr + '|') and d > 0)),
                  'neg': int(sum(1 for d, c in zip(diffs, clusters) if c.startswith(dr + '|') and d < 0)),
                  'zero': int(sum(1 for d, c in zip(diffs, clusters) if c.startswith(dr + '|') and d == 0))} for dr in drivers}
    return {'mean': float(diffs.mean()), 'per_session': {str(s): float(d) for s, d in zip(sessions, diffs)},
            'signs_by_driver': signs, 'bootstrap95_descriptive': bootstrap_interval(diffs, clusters)}


def _diff(table, keys, a, b, metric, indicator=False):
    f = (lambda x: float(x > 0)) if indicator else float
    return np.array([f(table[k][a][metric]) - f(table[k][b][metric]) for k in keys])


def claims(table, metric='g48', learner='V4'):
    """table: {(driver, session): {arm: {'g48': .., 'g16': ..}}} with the arms V0, V4, E, R, TuRBO, CMA.
    Returns the six primary claims (with learner='V4' and metric='g48'), their Holm decisions and descriptions."""
    keys = sorted(table)
    sessions = [f'{d}|s{s}' for d, s in keys]
    clusters = [cluster_of(d, s) for d, s in keys]
    res = {}

    def one(name, diffs, null=0.):
        t = flip_test(diffs, clusters, null)
        res[name] = {**t, **describe(diffs, sessions, clusters, null)}
    one('C1', _diff(table, keys, learner, 'V0', metric, indicator=True))
    one('C2', _diff(table, keys, learner, 'V0', metric))
    if learner == 'V4':
        one('C3', _diff(table, keys, 'V4', 'E', metric))
    for c, null in (('C4', -MARGIN), ('C5', 0.)):
        parts = {}
        for B in BASELINES:
            d = _diff(table, keys, learner, B, metric)
            parts[B] = {**flip_test(d, clusters, null), **describe(d, sessions, clusters, null)}
        res[c] = {'p': iut([v['p'] for v in parts.values()]), 'iut_components': parts}
    if learner == 'V4':
        one('C6', _diff(table, keys, 'E', 'R', metric))
    out = {'metric': metric, 'learner': learner, 'n_sessions': len(keys), 'n_clusters': len(set(clusters)), 'claims': res}
    if learner == 'V4' and metric == 'g48':
        out['holm'] = holm({c: res[c]['p'] for c in CLAIMS})
    return out


__all__ = ['ALPHA', 'MARGIN', 'CLAIMS', 'BASELINES', 'cluster_of', 'sign_patterns', 'cluster_sums', 'flip_test', 'holm', 'iut',
           'bootstrap_interval', 'gains', 'describe', 'claims']
