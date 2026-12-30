"""TuRBO-T: A3's TuRBO-1 whose first trust region's GP also holds the other two drivers' laps (Ibrahim, 23 Dec 2026).

Why: V4's critic is trained on the other two drivers' laps (critic_search.train_critic: ocd_critic.dataset(others), 1,712 setups
each); TuRBO-1 as run in the history test (scripts/turbo_restart.py) sees only the target's 48-lap session. This arm gives TuRBO-1
the same data and changes nothing else that is not forced by that data ("run TuRBO as is ... give it the necessary history"), so
the comparison with V4 is not a comparison of data access. It is NOT "TuRBO as is": items 2 and 3 below change its model fit and
its centre rule. scripts/turbo_restart.py and rlsetup.a3 stay unchanged; the runner is scripts/turbo_transfer.py.

FROZEN SPECIFICATION (differences from turbo_restart + rlsetup.a3.baselines.TuRBO1; everything not listed is theirs):
 1. Data of the GP of the first trust region (restart 0, the restart that also holds the session history):
    a. the target's reliable laps (this run's + the session's), each setup ONCE: the history best H* is batch 1 and in the session,
       and turbo_restart's GP held it twice;
    b. + every DRIVABLE row of ocd_critic.dataset(others), the rows V4's critic is trained on (same label rule, same data hash,
       checked at start against V4's meta.json of the same driver and session when it exists). A source lap in the target's
       seconds: y = D_target - (D_source - lap_source), D = the driver's default-setup label (ocd_critic.default_label): each
       driver's gain over its own default, placed on the target's default (per-driver default centring). Undrivable source rows
       are left out: TuRBO-1 drops its own failures too, V4's critic learns from them (disclosed, not equalised).
    A later restart's GP holds only that restart's setups, as before (no history, no sources).
 2. GP with sources: the same model and fit settings as rlsetup.a3.gp.MaternGP (ARD Matern-5/2, constant mean profiled by GLS,
    y standardised, LS_BOUNDS, SF2_BOUNDS, JITTER, 5 L-BFGS-B starts: the first at LS_INIT / signal variance 1, the others uniform
    in the log box from the seeded RNG, no priors), plus ONE learned homoscedastic noise VARIANCE in standardised-y units
    (NOISE_INIT 0.01, NOISE_BOUNDS [1e-6, 1]; reported also in s^2). A3 fixes the noise at sigma_seed^2 = 0, which cannot hold for
    the laps of three drivers. Exact gradients, no n x n x 15 array: A3's fit differentiates numerically and its kernel builds an
    n x n x 15 array (about 1.2 GB at n = 3,200), which does not run at this size. Without sources the GP is A3's MaternGP with
    the fixed noise, exactly.
 3. Trust-region centre and success threshold: the TARGET's best MEASURED lap (its fastest reliable own setup, ties to the earlier
    driven; the same setup as the repair incumbent H(n)) and that lap itself, not the pooled posterior mean. A source setup is never
    the centre. Why (reviewer, 23 Dec; checked on the smoke run): A3's rule, the lowest posterior mean over the distinct reliable
    setups, is the best measured lap when the noise is 0 (all 24 saved stage-1A TuRBO batches: the centre is the best own setup and
    its posterior mean equals that lap within 1.3e-7 s). With other drivers' laps and a learned noise it is not: in Wide s0's
    batch 2 it chose the setup Wide drove in 91.650 s, 21st of 22 own laps and 0.752 s slower than H* (90.898 s), because the
    Attacker drove it fast. Published TuRBO-1 also centres on the best observed value and judges success against it. Without
    sources A3's rule is kept as it is (bit-for-bit).
 4. Source setups are not excluded from proposals: a setup another driver drove may be driven for the target (it has no target
    label). The target's driven setups and its session's setups are excluded, as before.
 5. Unchanged: trust-region shape and rule (L0 0.32, L_max 2, L_min 0.04, 3 successes / 2 failures; success = batch best <
    centre posterior mean - sigma_seed, sigma_seed = 0), 4,096 Sobol candidates, Thompson sampling, repair, duplicate rules,
    label reuse, budget, optimiser seed (repeat + 1), job seeds (40000 + 1000 repeat + j), restart rule.
Logged per batch: noise (standardised, s^2), length scales, signal variance, nll, rows (own / source), fit seconds, the centre
rule, the centre's measured lap and its posterior mean, and the setup A3's rule would have chosen; per driven setup: the source
drivers that drove the same setup.
"""
import hashlib
import json
import math
import time

import numpy as np

from .paths import configure

configure()                       # rlsetup (A3's TuRBO1 and GP) on sys.path, as dcsrl.setup_agent does
NOISE_INIT = 0.01                 # learned noise variance, standardised-y units (reviewer's settings, 23 Dec)
NOISE_BOUNDS = (1e-6, 1.0)
RUN_NAME = 'xfer_turbo'           # run folder <PREFIX>xfer_turbo_r<repeat>: not matched by h48_turbo* or turbo_* globs


# --- the GP ----------------------------------------------------------------------------------------------------------------------
def _a3gp():
    from rlsetup.a3 import gp
    return gp


class FastMaternGP:
    """rlsetup.a3.gp.MaternGP's model with exact gradients (envelope theorem for the GLS mean) and an optional learned noise.

    theta = [log length scales (d), log signal variance] (+ [log noise variance] when learn_noise), as A3's (+ one entry).
    NLL(theta) = 0.5 r' K^-1 r + 0.5 log|K| + 0.5 n log 2 pi, r = ys - m(theta), m = GLS mean; K = K0 + (noise + JITTER) I.
    dNLL/dtheta_i = -0.5 tr(W dK/dtheta_i), W = alpha alpha' - K^-1, alpha = K^-1 r (m is optimal, so its derivative drops out).
    dK0/dlog l_k = sf2 5/3 (1 + s) exp(-s) (dx_k / l_k)^2, s = sqrt(5) r; dK/dlog sf2 = K0; dK/dlog noise = noise I.
    """

    def __init__(self, restarts=5, seed=0, ls_bounds=None, sf2_bounds=None, learn_noise=False, noise_init=NOISE_INIT,
                 noise_bounds=NOISE_BOUNDS):
        g = _a3gp()
        self.restarts, self.seed = int(restarts), int(seed)
        self.ls_bounds = g.LS_BOUNDS if ls_bounds is None else ls_bounds
        self.sf2_bounds = g.SF2_BOUNDS if sf2_bounds is None else sf2_bounds
        self.learn_noise, self.noise_init, self.noise_bounds = bool(learn_noise), float(noise_init), noise_bounds
        self.n_evals = 0

    # -- fit -------------------------------------------------------------------------------------------------------------
    def fit(self, X, y, noise_var_s2):
        """X (n, d), y (n,) [s]; noise_var_s2 [s^2] is the fixed noise when learn_noise is False (A3's), ignored otherwise."""
        from scipy.optimize import minimize
        g = _a3gp()
        self.X = np.asarray(X, float)
        y = np.asarray(y, float)
        n, d = self.X.shape
        self.d = d
        self.y_mean = float(np.mean(y))
        sd = float(np.std(y)) if n > 1 else 0.
        self.y_sd = sd if sd > 1e-12 else 1.
        self.ys = (y - self.y_mean) / self.y_sd
        self.fixed_noise = float(noise_var_s2) / self.y_sd ** 2
        rng = np.random.default_rng(self.seed)
        lo = [self.ls_bounds[0]] * d + [self.sf2_bounds[0]]
        hi = [self.ls_bounds[1]] * d + [self.sf2_bounds[1]]
        first = [g.LS_INIT] * d + [1.]
        if self.learn_noise:
            lo, hi, first = lo + [self.noise_bounds[0]], hi + [self.noise_bounds[1]], first + [self.noise_init]
        lo, hi, first = np.log(lo), np.log(hi), np.log(first)
        best, self.starts = None, []
        for r in range(self.restarts):
            th0 = first if r == 0 else rng.uniform(lo, hi)
            res = minimize(self.nll_grad, th0, jac=True, method='L-BFGS-B', bounds=list(zip(lo, hi)))
            self.starts.append({'nll': float(res.fun), 'nit': int(res.nit), 'nfev': int(res.nfev), 'success': bool(res.success)})
            if best is None or res.fun < best.fun:
                best = res
        self.theta = best.x
        self.nll = float(best.fun)
        self._factor()
        return self

    @property
    def lengthscales(self):
        return np.exp(self.theta[:self.d])

    @property
    def signal_var(self):
        return float(np.exp(self.theta[self.d]))

    @property
    def noise(self):
        """Noise variance in standardised-y units (the fitted one, or A3's fixed sigma_seed^2 / y_sd^2)."""
        return float(np.exp(self.theta[self.d + 1])) if self.learn_noise else self.fixed_noise

    @property
    def noise_s2(self):
        return self.noise * self.y_sd ** 2

    def _parts(self, th):
        ls, sf2 = np.exp(th[:self.d]), float(np.exp(th[self.d]))
        noise = float(np.exp(th[self.d + 1])) if self.learn_noise else self.fixed_noise
        return ls, sf2, noise

    @staticmethod
    def _dist(A, B, ls):
        from scipy.spatial.distance import cdist
        return cdist(np.asarray(A, float) / ls, np.asarray(B, float) / ls)

    @staticmethod
    def _matern(R, sf2):
        s = math.sqrt(5.) * R
        return sf2 * (1. + s + s * s / 3.) * np.exp(-s)

    def nll_grad(self, th):
        """(NLL, gradient) at theta; (1e10, 0) when K is not positive definite (A3 returns 1e10 there too)."""
        from scipy.linalg import lapack
        self.n_evals += 1
        g = _a3gp()
        ls, sf2, noise = self._parts(th)
        n = len(self.X)
        Z = self.X / ls
        S = math.sqrt(5.) * self._dist(self.X, self.X, ls)
        E = np.exp(-S)
        K0 = sf2 * (1. + S + S * S / 3.) * E
        K = K0.copy()
        K[np.diag_indices(n)] += noise + g.JITTER
        L, info = lapack.dpotrf(K, lower=1, clean=1)
        del K
        if info:
            return 1e10, np.zeros(len(th))
        one = np.ones(n)
        a1 = lapack.dpotrs(L, one, lower=1)[0]
        ay = lapack.dpotrs(L, self.ys, lower=1)[0]
        m = float(one @ ay / (one @ a1))
        r = self.ys - m
        alpha = lapack.dpotrs(L, r, lower=1)[0]
        nll = float(.5 * r @ alpha + np.log(np.diag(L)).sum() + .5 * n * math.log(2 * math.pi))
        Ki, info = lapack.dpotri(L, lower=1)
        if info:
            return 1e10, np.zeros(len(th))
        Ki = np.tril(Ki) + np.tril(Ki, -1).T
        W = np.outer(alpha, alpha)
        W -= Ki
        del Ki
        grad = np.empty(len(th))
        grad[self.d] = -.5 * float((W * K0).sum())
        if self.learn_noise:
            grad[self.d + 1] = -.5 * noise * float(np.trace(W))
        M = W
        M *= sf2 * (5. / 3.) * (1. + S) * E                      # W o G, G = sf2 5/3 (1 + s) e^-s
        rs = M.sum(1)
        grad[:self.d] = -.5 * (2. * (Z * Z).T @ rs - 2. * ((M @ Z) * Z).sum(0))     # sum_ij M_ij (Z_ik - Z_jk)^2
        return nll, grad

    def nll_at(self, th):
        return self.nll_grad(th)[0]

    def _factor(self):
        from scipy.linalg import lapack
        g = _a3gp()
        ls, sf2, noise = self._parts(self.theta)
        K = self._matern(self._dist(self.X, self.X, ls), sf2)
        K[np.diag_indices(len(K))] += noise + g.JITTER
        self.L, info = lapack.dpotrf(K, lower=1, clean=1)
        if info:
            raise np.linalg.LinAlgError('FastMaternGP: K not positive definite at the fitted theta')
        one = np.ones(len(K))
        a1 = lapack.dpotrs(self.L, one, lower=1)[0]
        ay = lapack.dpotrs(self.L, self.ys, lower=1)[0]
        self.m = float(one @ ay / (one @ a1))
        self.alpha = lapack.dpotrs(self.L, self.ys - self.m, lower=1)[0]

    def __getstate__(self):
        """search.pkl holds the agent after every batch: leave out the n x n factor (82 MB at n = 3,200); rebuilt on demand."""
        return {k: v for k, v in self.__dict__.items() if k not in ('L', 'alpha')}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.L = self.alpha = None

    def _ensure_factor(self):
        if getattr(self, 'L', None) is None:
            self._factor()

    # -- predict (as A3's, with triangular solves) --------------------------------------------------------------------------
    def _cross(self, Xs):
        return self._matern(self._dist(Xs, self.X, self.lengthscales), self.signal_var)

    def predict(self, Xs):
        """(mean [s], latent variance [s^2]) at Xs (m, d); the noise is not added."""
        from scipy.linalg import solve_triangular
        self._ensure_factor()
        Ks = self._cross(Xs)
        mu = self.m + Ks @ self.alpha
        v = solve_triangular(self.L, Ks.T, lower=True)
        var = np.maximum(self.signal_var - (v * v).sum(0), 0.)
        return self.y_mean + self.y_sd * mu, self.y_sd ** 2 * var

    def sample(self, Xs, n_samples, rng):
        """(n_samples, m) joint draws of the latent function at Xs [s] (A3's procedure)."""
        from scipy.linalg import solve_triangular
        self._ensure_factor()
        Xs = np.asarray(Xs, float)
        Ks = self._cross(Xs)
        mu = self.m + Ks @ self.alpha
        v = solve_triangular(self.L, Ks.T, lower=True)
        C = self._matern(self._dist(Xs, Xs, self.lengthscales), self.signal_var) - v.T @ v
        C = .5 * (C + C.T)
        jit = 1e-10 * max(self.signal_var, 1.)
        for _ in range(8):
            try:
                Lc = np.linalg.cholesky(C + jit * np.eye(len(C)))
                break
            except np.linalg.LinAlgError:
                jit *= 10.
        else:
            w, U = np.linalg.eigh(C)
            Lc = U * np.sqrt(np.maximum(w, 0.))
        z = rng.standard_normal((len(C), int(n_samples)))
        f = mu[:, None] + Lc @ z
        return (self.y_mean + self.y_sd * f).T


# --- TuRBO-1 with source rows ----------------------------------------------------------------------------------------------------
def _turbo1():
    from rlsetup.a3 import baselines
    return baselines.TuRBO1


class TuRBO1T(_turbo1()):
    """A3's TuRBO1 (propose / observe inherited unchanged); begin_batch takes the source rows (spec items 1-3).

    gp_cls: the GP without sources (default A3's MaternGP); dedupe: each target setup once in the GP (spec 1a; False only for the
    reproduction test of turbo_restart). With source=None, gp_cls=MaternGP and dedupe=False this is A3's TuRBO1.begin_batch."""
    name = 'turbo_t'

    def __init__(self, seed, sigma_seed_s, dim=15, gp_cls=None, dedupe=True, **kw):
        super().__init__(seed, sigma_seed_s, dim=dim, **kw)
        self.gp_cls, self.dedupe = gp_cls, bool(dedupe)

    def begin_batch(self, b, evals, incumbent_p, source=None):
        from scipy.stats import qmc
        from rlsetup.a3 import search
        from rlsetup.a3.gp import MaternGP
        rel = [e for e in evals if e['label_s'] is not None]
        if self.dedupe:                                  # first occurrence of each setup (labels are deterministic)
            seen, own = set(), []
            for e in rel:
                if e['key'] not in seen:
                    seen.add(e['key'])
                    own.append(e)
            rel = own
        if not rel:
            raise RuntimeError('TuRBO-1: no reliable label to fit the GP')
        Xo = np.array([e['p'] for e in rel], float)
        yo = np.array([e['label_s'] for e in rel], float)
        with_src = source is not None and len(source['y']) > 0
        X = np.vstack([Xo, source['X']]) if with_src else Xo
        y = np.concatenate([yo, source['y']]) if with_src else yo
        gp_seed = int(self.rng.integers(2 ** 31))        # same RNG call order as TuRBO1.begin_batch
        gp = (FastMaternGP(self.cfg['gp_restarts'], seed=gp_seed, learn_noise=True) if with_src
              else (self.gp_cls or MaternGP)(self.cfg['gp_restarts'], seed=gp_seed))
        t0 = time.time()
        self.gp = gp.fit(X, y, self.sigma_seed ** 2)
        fit_s = time.time() - t0
        Xu, first = np.unique(Xo, axis=0, return_index=True)
        Xu = Xo[np.sort(first)]                          # the target's distinct reliable points, first-driven order
        mu, _ = self.gp.predict(Xu)
        i = int(np.argmin(mu))                           # A3's rule: lowest posterior mean
        a3_centre, a3_mu = Xu[i], float(mu[i])
        if with_src:                                     # spec 3: the target's best measured lap, and that lap as the threshold
            k = min(range(len(rel)), key=lambda q: (rel[q]['label_s'], rel[q].get('j', 0)))
            self.centre, self.centre_mu = Xo[k].copy(), float(yo[k])
            rule = 'best measured own lap'
        else:
            self.centre, self.centre_mu = a3_centre, a3_mu
            rule = 'A3: lowest posterior mean'
        centre_post = float(self.gp.predict(self.centre[None])[0][0])
        ls = self.gp.lengthscales
        w = ls / np.prod(ls) ** (1. / self.dim)
        self.lb = np.clip(self.centre - w * self.L / 2., -1., 1.)
        self.ub = np.clip(self.centre + w * self.L / 2., -1., 1.)
        sob = qmc.Sobol(self.dim, scramble=True, seed=int(self.rng.integers(2 ** 31)))
        self.cand = self.lb + (self.ub - self.lb) * sob.random(self.cfg['n_cand'])
        t1 = time.time()
        self.draws = self.gp.sample(self.cand, 4 * search.BATCH, self.rng)
        sample_s = time.time() - t1
        self._used, self._d, self._n = set(), 0, 0
        noise = getattr(self.gp, 'noise', None)
        self.log.append({'batch': b, 'L': self.L, 'centre': self.centre.tolist(), 'centre_mu_s': self.centre_mu,
                         'lengthscales': ls.tolist(), 'signal_var': self.gp.signal_var, 'nll': self.gp.nll,
                         'lb': self.lb.tolist(), 'ub': self.ub.tolist(), 'n_fit': len(X),
                         'n_own': len(Xo), 'n_source': len(X) - len(Xo), 'gp': type(self.gp).__name__,
                         'noise_std_units': noise, 'noise_s2': None if noise is None else noise * self.gp.y_sd ** 2,
                         'y_sd_s': self.gp.y_sd, 'fit_s': round(fit_s, 2), 'sample_s': round(sample_s, 2),
                         'starts': getattr(self.gp, 'starts', None), 'centre_rule': rule, 'centre_post_mu_s': centre_post,
                         'a3_centre': a3_centre.tolist(), 'a3_centre_mu_s': a3_mu,
                         'a3_centre_is_centre': bool(np.array_equal(a3_centre, self.centre))})


# --- the source rows (V4's critic data) --------------------------------------------------------------------------------------------
def data_hash(data):
    """critic_search.train_critic's hash of a critic's data (the same expression; checked against V4's meta.json)."""
    return hashlib.sha256(json.dumps({d: sorted(zip(v['keys'], np.nan_to_num(v['gain']).round(9).tolist())) for d, v in data.items()},
                                     sort_keys=True).encode()).hexdigest()[:16]


def source_data(target):
    """The other drivers' drivable rows as GP data in the target's seconds (spec 1b), with the audit numbers."""
    from . import ocd_critic as oc
    others = [d for d in oc.DRIVERS if d != target]
    data = oc.dataset(others)
    d_t = float(oc.default_label(target))
    X, y, drv, keys = [], [], [], []
    for d in others:
        v = data[d]
        ok = np.asarray(v['drivable'], bool)
        X.append(np.asarray(v['X'], float)[ok])
        y.append(d_t - np.asarray(v['gain'], float)[ok])          # gain = D_source - lap  ->  y = D_target - gain
        drv += [d] * int(ok.sum())
        keys += [k for k, o in zip(v['keys'], ok) if o]
    by_key = {}
    for d in others:
        for k in data[d]['keys']:
            by_key.setdefault(k, []).append(d)
    return {'X': np.vstack(X), 'y': np.concatenate(y), 'driver': drv, 'keys': keys, 'hash': data_hash(data),
            'drivers': others, 'default_s': {target: d_t, **{d: float(data[d]['default_s']) for d in others}},
            'n_rows': {d: len(data[d]['keys']) for d in others}, 'n_drivable': {d: int(np.sum(data[d]['drivable'])) for d in others},
            'drove_key': by_key}


__all__ = ['FastMaternGP', 'TuRBO1T', 'source_data', 'data_hash', 'NOISE_INIT', 'NOISE_BOUNDS', 'RUN_NAME']
