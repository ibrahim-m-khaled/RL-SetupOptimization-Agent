"""Standard black-box optimisers on the setup search (Ibrahim, 7 Dec: "group 1"), for the paper's comparison.

All three use the same start batch (batch 1), seeds, budget (200 driven setups), label rule and bookkeeping as every other arm
(PolicySearch: evals, labels, save / load). None of them sees another driver's laps. The search space is the click index of each
knob, 0 .. n_k = (high - low) / step, value = snap_value(low + i step): always on the AC grid and inside setup.ini.
  cma      CMA-ES (pycma 4.0.0, Hansen): population 8 (= the batch), start mean = the best setup of batch 1 (where every anchored
           arm starts), sigma0 = 1 click (the anchored arms' spread), bounds = the click box, all variables integer (pycma's
           integer handling); fitness = lap time, crash = default label + 5 s (worse than any lap; CMA uses ranks only).
           A proposal that fails the ground-contact gate is redrawn (pycma's documented resampling), never driven. A proposal on an
           already driven setup gets its known label, is not driven again and does not count. Restart (same population, sigma0,
           from the best setup so far, next seed) when pycma's stop criteria fire or 25 generations in a row bring nothing new.
  tpe      Optuna TPE (optuna 4.2.1), library defaults except constant_liar=True (needed to ask 8 at once) and the seed; one
           integer parameter per knob (its click index); batch 1 enters as completed trials. Gate failures and crashes are told
           as the crash fitness, already driven setups as their known label (neither is driven or counted).
  uniform  uniform random click index per knob over the whole box; gate failures and already driven setups are redrawn.
Settings fixed before any run.
"""
import json

import numpy as np

from .setup_policy import PolicyConfig, PolicySearch

CRASH_MARGIN_S = 5.0
MAX_DRAWS = 2000
STALL_GENERATIONS = 25
ARMS = ('cma', 'tpe', 'uniform')


def grid():
    from rlsetup.ac.knobs import KNOBS
    return KNOBS, np.array([int(round((k.high - k.low) / k.step)) for k in KNOBS])


def setup_of_clicks(i):
    from rlsetup.ac.knobs import ACSetup
    knobs, n = grid()
    i = np.clip(np.rint(np.asarray(i, float)), 0, n).astype(int)
    vals = {k.field: ACSetup.snap_value(k, k.low + int(c) * k.step) for k, c in zip(knobs, i)}
    return ACSetup(**vals)


def clicks_of_setup(s):
    knobs, n = grid()
    return np.clip(np.array([int(round((getattr(s, k.field) - k.low) / k.step)) for k in knobs]), 0, n)


class BaselineSearch(PolicySearch):
    def __init__(self, arm, seed, default_label):
        super().__init__(1, 15, seed, PolicyConfig())
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm, self.default_label = arm, float(default_label)
        self.crash_fitness = self.default_label + CRASH_MARGIN_S
        self.es, self.restarts, self.stall = None, 0, 0
        self.told = []                                  # tpe: every (clicks, fitness) told, to rebuild the study on resume

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if not k.startswith('_')}

    def fitness(self, key):
        lab = self.labels[key]
        return self.crash_fitness if lab is None else lab

    # --- proposals -------------------------------------------------------------------------------------------------------
    def _new_es(self):
        import cma
        _, n = grid()
        b = self.best()
        x0 = clicks_of_setup(self._setup(b['key'])).astype(float)
        opts = {'popsize': 8, 'bounds': [[0.] * 15, n.astype(float).tolist()], 'integer_variables': list(range(15)),
                'seed': self.seed + 7919 * self.restarts + 1, 'verbose': -9}
        stds = getattr(self, 'cma_stds', None)        # fair history test only (dcsrl.history_start.cma_stds); None = 1 click
        if stds is not None:
            opts['CMA_stds'] = [float(v) for v in stds]
        self.es = cma.CMAEvolutionStrategy(x0, 1.0, opts)

    def _setup(self, key):
        from rlsetup.ac.knobs import ACSetup
        return ACSetup.from_dict(self.setups[key])

    def _cma_batch(self, feasible_fn):
        if self.es is None or self.es.stop() or self.stall >= STALL_GENERATIONS:
            if self.es is not None:
                self.restarts += 1
            self._new_es()
            self.stall = 0
        X, items, keys, n_infeasible, draws = [], [], {}, 0, 0
        for x in self.es.ask():
            while True:
                draws += 1
                s = setup_of_clicks(x)
                k = s.digest()
                if k in self.labels or feasible_fn(s):
                    break
                self.labels[k], self.setups[k] = None, s.to_dict()        # gate failure: never driven
                n_infeasible += 1
                if draws > MAX_DRAWS:
                    break                                                  # told as a crash
                x = self.es.ask(1)[0]
            X.append(x)
            if k not in self.labels:
                keys.setdefault(k, s)
        new = [{'setup': s, 'source': 'cma'} for k, s in keys.items() if k not in self.labels]
        return X, new, n_infeasible, draws

    def _study(self):
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        knobs, n = grid()
        dists = {k.field: optuna.distributions.IntDistribution(0, int(m)) for k, m in zip(knobs, n)}
        st = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=self.seed + len(self.told),
                                                                                           constant_liar=True))
        for c, f in self.told:
            st.add_trial(optuna.trial.create_trial(params={k.field: int(v) for k, v in zip(knobs, c)}, distributions=dists, value=f))
        return st, knobs, n

    def _tpe_batch(self, feasible_fn):
        st, knobs, n = self._study()
        new, keys, pending, n_infeasible, draws = [], set(), [], 0, 0
        while len(new) < 8 and draws < MAX_DRAWS:
            draws += 1
            t = st.ask()
            c = np.array([t.suggest_int(k.field, 0, int(m)) for k, m in zip(knobs, n)])
            s = setup_of_clicks(c)
            k = s.digest()
            if k in keys:
                pending.append((t, k, c))                   # told once this batch's label is known
                continue
            if k in self.labels:
                st.tell(t, self.fitness(k))
                self.told.append((c.tolist(), self.fitness(k)))
                continue
            if not feasible_fn(s):
                self.labels[k], self.setups[k] = None, s.to_dict()
                n_infeasible += 1
                st.tell(t, self.crash_fitness)
                self.told.append((c.tolist(), self.crash_fitness))
                continue
            keys.add(k)
            pending.append((t, k, c))
            new.append({'setup': s, 'source': 'tpe'})
        return st, pending, new, n_infeasible, draws

    def _uniform_batch(self, feasible_fn):
        _, n = grid()
        new, keys, n_infeasible, draws = [], set(), 0, 0
        while len(new) < 8 and draws < MAX_DRAWS:
            draws += 1
            s = setup_of_clicks(self.rng.integers(0, n + 1))
            k = s.digest()
            if k in self.labels or k in keys:
                continue
            if not feasible_fn(s):
                self.labels[k], self.setups[k] = None, s.to_dict()
                n_infeasible += 1
                continue
            keys.add(k)
            new.append({'setup': s, 'source': 'uniform'})
        return new, n_infeasible, draws

    # --- one batch -------------------------------------------------------------------------------------------------------
    def start(self, setups):
        super().start(setups)
        if self.arm == 'tpe':
            self.told = [(clicks_of_setup(self._setup(e['key'])).tolist(), self.fitness(e['key'])) for e in self.evals]

    def step(self, batch):
        _, feasible_fn, _ = self._rt
        info = {}
        if self.arm == 'cma':
            X, new, n_infeasible, draws = self._cma_batch(feasible_fn)
            self._drive(new, batch)
            fit = [self.fitness(setup_of_clicks(x).digest()) for x in X]
            self.es.tell(X, fit)
            self.stall = 0 if new else self.stall + 1
            info = {'sigma': float(self.es.sigma), 'restarts': self.restarts, 'generation': int(self.es.countiter)}
        elif self.arm == 'tpe':
            st, pending, new, n_infeasible, draws = self._tpe_batch(feasible_fn)
            self._drive(new, batch)
            for t, k, c in pending:
                st.tell(t, self.fitness(k))
                self.told.append((c.tolist(), self.fitness(k)))
        else:
            new, n_infeasible, draws = self._uniform_batch(feasible_fn)
            self._drive(new, batch)
        b = self.best()
        self.log.append({'batch': batch, 'n_new': len(new), 'n_infeasible': n_infeasible, 'n_draws': draws,
                         'new_labels': [self.labels[x['setup'].digest()] for x in new], 'best_s': b and b['label_s'], **info})
        return self.log[-1]

    def save(self, rdir):
        super().save(rdir)
        st = json.loads((rdir / 'state.json').read_text())
        st['config'] = {'arm': self.arm, 'crash_fitness': self.crash_fitness, 'max_draws': MAX_DRAWS,
                        'stall_generations': STALL_GENERATIONS, 'batch': 8,
                        'cma_stds': getattr(self, 'cma_stds', None)}
        (rdir / 'state.json').write_text(json.dumps(st, indent=1, default=float))


__all__ = ['ARMS', 'BaselineSearch', 'setup_of_clicks', 'clicks_of_setup', 'grid']
