"""Setup critic trained on our own OCD laps: (setup, driver style) -> P(drivable), lap gain over the driver's default setup.

Ibrahim, 7 Dec: option C (critic, actor pre-trained against it, fine-tuned on real laps); OCD laps only, no F1Laps in this paper
(the C3 critic trained on F1Laps was style-blind and did not rank our drivers' laps); never trained on the test driver
(leave-one-driver-out), so the critic must generalise across driving styles instead of memorising one driver's setups.

Data: every distinct setup a driver drove in any search run (policy_reg, policy_random, turbo_*) under jad-v2-accept, its label
(None = not drivable: crash, off, or not the driver). Inputs: ACSetup.to_normalized() (15 knobs, the AC box) and the driver's
12 style numbers (style-rl targets_f1v2/style12.json), centred on the median of the 7 target drivers and divided by the file's spread.
Targets: drivable (bool), gain_s = driver's default label (sigma.json mean_s) - label.
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .paths import RUNS, configure

DRIVERS_BY_CAR = {'ac_sf70h_v2': ('attacker_v2', 'real_a_v2', 'wide_v2'),
                  'ac_sf70h_v3': ('attacker_v3', 'real_a_v3', 'wide_v3'),
                  'ac_sf70h_v3_hot': ('attacker_v3', 'real_a_v3', 'wide_v3')}   # test #2: the same drivers, car v3 at 35 C   # Jad's v3 drivers, style-rl ba48d66 agents/monza_v3


def _drivers():
    """The driver set of the active car (DCSRL_CAR); v2's when no car is set, as before car v3."""
    import os
    if not os.environ.get('DCSRL_CAR'):
        return DRIVERS_BY_CAR['ac_sf70h_v2']
    from . import backend as sdb
    return DRIVERS_BY_CAR[sdb.car_preset_name()]


DRIVERS = _drivers()
CRASH_S = -1.0                       # the setup agent's crash reward (setup_policy.PolicyConfig.crash_reward)
TRAIN_PREFIXES = ('policy_', 'turbo_')   # only the original searches train a critic: critic_* / td3_* / global_* runs picked setups
                                         # with other drivers' labels, and the later baselines (cma_*, tpe_*, uniform_*) are kept out so
                                         # the critic's data stays what it was (7 Dec)


def _root(driver):
    """The folder of the driver's ORIGINAL searches (the critic's and the history's source). Under the default label rule this is the
    output folder as before; under 'clean7' it stays the history folder (read only) and labels come from dcsrl.relabel."""
    from . import jobs
    from . import backend as sdb
    return RUNS / 'search' / driver / sdb.car_preset_name() / jobs.HISTORY_PROTOCOL


def _clean7():
    from . import jobs
    return jobs.LABEL_RULE == 'clean7'


def default_label(driver):
    if _clean7():
        from . import relabel
        return relabel.default_label(driver)
    return float(json.loads((_root(driver) / 'sigma.json').read_text())['mean_s'])


def style_z(driver):
    """The driver's 12 style numbers, centred on the median of style12's drivers, divided by its spread."""
    import os
    from rlsetup.style import KEYS
    from .jobs import driver_config
    from .style_critic import driver_style
    cfg = driver_config(driver)
    data = json.loads((Path(os.environ['STYLE_RL_DIR']) / cfg['style_targets'] / 'style12.json').read_text())
    med = np.array([np.median([d[k] for d in data['drivers'].values()]) for k in KEYS])
    spread = np.array([data['spread'][k] for k in KEYS])
    return (driver_style(driver) - med) / spread


def driver_rows(driver):
    """[{key, x (15,), label_s, run}] of every distinct setup the driver drove (first occurrence; labels are deterministic)."""
    configure()
    from rlsetup.ac.knobs import ACSetup
    from . import problem
    from .setup_policy import PolicySearch
    seen = {}
    for d in sorted(_root(driver).glob('*_r?')):
        if not d.name.startswith(TRAIN_PREFIXES):
            continue
        st = json.loads((d / 'state.json').read_text())
        ps = PolicySearch.load(d) if d.name.startswith('policy') else None
        for e in st['evals']:
            k = e['key']
            if k in seen:
                continue
            s = ACSetup.from_dict(ps.setups[k]) if ps else problem.setup_of(e['p'])
            if s.digest() != k:
                raise ValueError(f'{d.name}: setup digest {s.digest()} != eval key {k}')
            lab = e['label_s']
            if _clean7():                    # style-free label of the same setup on the same machine (dcsrl.relabel)
                from . import relabel
                lab = relabel.label_of(driver, k)
            seen[k] = {'key': k, 'x': np.asarray(s.to_normalized(), float), 'label_s': lab, 'run': d.name, 'setup': s.to_dict()}
    return list(seen.values())


def dataset(drivers=DRIVERS):
    """{driver: dict(X (n,15), S (12,), drivable (n,), gain (n,) nan if not drivable, keys, default_s)}."""
    out = {}
    for drv in drivers:
        rows = driver_rows(drv)
        base = default_label(drv)
        lab = np.array([np.nan if r['label_s'] is None else r['label_s'] for r in rows])
        out[drv] = {'X': np.stack([r['x'] for r in rows]), 'S': style_z(drv), 'drivable': ~np.isnan(lab),
                    'gain': base - lab, 'keys': [r['key'] for r in rows], 'runs': [r['run'] for r in rows], 'default_s': base,
                    'setups': [r['setup'] for r in rows]}
    return out


class Critic(nn.Module):
    """MLP (knobs [+ style]) -> (drivable logit, gain in s)."""
    def __init__(self, n_in, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 2))

    def forward(self, z):
        o = self.net(z)
        return o[..., 0], o[..., 1]


def inputs(X, S, use_style):
    X = np.asarray(X, float)
    return np.hstack([X, np.repeat(np.asarray(S, float)[None], len(X), 0)]) if use_style else X


def fit(Z, drivable, gain, seed=0, steps=1500, lr=3e-3, wd=1e-3, gain_scale=0.5, hidden=64):
    torch.manual_seed(seed)
    m = Critic(Z.shape[1], hidden)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    z = torch.as_tensor(Z, dtype=torch.float32)
    y = torch.as_tensor(drivable, dtype=torch.float32)
    ok = torch.as_tensor(drivable, dtype=torch.bool)
    g = torch.as_tensor(np.nan_to_num(gain), dtype=torch.float32)
    pos = float(y.mean())
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / max(pos, 1e-3)))
    for _ in range(steps):
        logit, gp = m(z)
        loss = bce(logit, y) + (((gp - g)[ok] / gain_scale) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return m.eval()


class Ensemble:
    def __init__(self, members, use_style):
        self.members, self.use_style = members, use_style

    @classmethod
    def train(cls, parts, use_style, n=5, **kw):
        """parts: [(X, S, drivable, gain)] of the training drivers."""
        Z = np.vstack([inputs(X, S, use_style) for X, S, _, _ in parts])
        d = np.concatenate([p[2] for p in parts])
        g = np.concatenate([p[3] for p in parts])
        return cls([fit(Z, d, g, seed=i, **kw) for i in range(n)], use_style)

    @torch.no_grad()
    def predict(self, X, S):
        z = torch.as_tensor(inputs(X, S, self.use_style), dtype=torch.float32)
        outs = [m(z) for m in self.members]
        p = torch.stack([torch.sigmoid(o[0]) for o in outs]).mean(0).numpy()
        g = torch.stack([o[1] for o in outs]).mean(0).numpy()
        return p, g

    @torch.no_grad()
    def predict_members(self, X, S):
        """Per member (P(drivable), conditional gain over the default | drivable): two arrays of shape (members, n)."""
        z = torch.as_tensor(inputs(X, S, self.use_style), dtype=torch.float32)
        outs = [m(z) for m in self.members]
        return (torch.stack([torch.sigmoid(o[0]) for o in outs]).numpy(), torch.stack([o[1] for o in outs]).numpy())

    def score(self, X, S):
        """Expected reward of driving the setup, as the setup agent counts it: P gain + (1 - P) crash."""
        p, g = self.predict(X, S)
        return p * g + (1 - p) * CRASH_S


# --- step 1b: adapting to a new driver from his first laps, with or without the symptoms (Ibrahim, 7 Dec) -------------------------
FAIL_CLASSES = ('accepted', 'standard_lap_not_clean', 'out_of_style', 'too_few_clean_starts')


def fail_class(reason, label_s):
    if label_s is not None:
        return 0
    if reason.startswith('standard lap not clean'):
        return 1
    if reason.startswith('standard lap:'):
        return 2
    return 3


def symptoms(driver):
    """{setup key: dict(fail (int), style (12,) z or None, clean_frac or None)} from the jobs of every search run of the driver.
    style = the driver's 12 measured style numbers on the setup's standard lap (None if that lap was not clean), z-scored like style_z."""
    import os
    from rlsetup.style import KEYS
    from .jobs import driver_config
    cfg = driver_config(driver)
    data = json.loads((Path(os.environ['STYLE_RL_DIR']) / cfg['style_targets'] / 'style12.json').read_text())
    med = np.array([np.median([d[k] for d in data['drivers'].values()]) for k in KEYS])
    spread = np.array([data['spread'][k] for k in KEYS])
    out = {}
    for f in sorted(_root(driver).glob('*_r?/jobs/*/result.json')):
        if not f.parents[1].name.startswith(TRAIN_PREFIXES):
            continue
        r = json.loads(f.read_text())
        k = r['setup_digest']
        if k in out:
            continue
        z = r.get('zone')
        out[k] = {'fail': fail_class(r['reason'], r['label_s']), 'label_s': r['label_s'],
                  'style': (np.array([z['numbers'][q] for q in KEYS]) - med) / spread if z and z.get('numbers') else None,
                  'clean_frac': r['starts_clean'] / r['starts_of'] if r.get('starts_of') else None}
    return out


class DriverCritic(nn.Module):
    """knobs + a learned driver embedding -> drivable logit, gain; with aux heads (failure class, measured style, clean share)."""
    def __init__(self, n_knobs=15, n_drivers=3, emb=4, hidden=64, n_style=12):
        super().__init__()
        self.emb = nn.Embedding(n_drivers + 1, emb)          # last row: the new driver
        nn.init.zeros_(self.emb.weight)
        self.body = nn.Sequential(nn.Linear(n_knobs + emb, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.out = nn.Linear(hidden, 2)
        self.aux = nn.Linear(hidden, len(FAIL_CLASSES) + n_style + 1)

    def forward(self, x, d):
        h = self.body(torch.cat([x, self.emb(d)], -1))
        o, a = self.out(h), self.aux(h)
        return o[:, 0], o[:, 1], a


def _tensors(rows):
    """rows: list of dicts with x, d, drivable, gain, fail, style, clean_frac -> torch tensors with masks."""
    t = lambda v, dt=torch.float32: torch.as_tensor(np.asarray(v), dtype=dt)   # noqa: E731
    sty = np.array([r['style'] if r['style'] is not None else np.zeros(12) for r in rows])
    return {'x': t([r['x'] for r in rows]), 'd': t([r['d'] for r in rows], torch.long), 'y': t([r['drivable'] for r in rows]),
            'g': t([0. if np.isnan(r['gain']) else r['gain'] for r in rows]), 'ok': t([r['drivable'] for r in rows], torch.bool),
            'fail': t([r['fail'] for r in rows], torch.long), 'sty': t(sty), 'sty_ok': t([r['style'] is not None for r in rows], torch.bool),
            'cf': t([r['clean_frac'] if r['clean_frac'] is not None else 0. for r in rows]),
            'cf_ok': t([r['clean_frac'] is not None for r in rows], torch.bool), 'w': t([r.get('w', 1.) for r in rows])}


def driver_loss(m, b, use_aux, gain_scale=0.5):
    logit, gp, a = m(b['x'], b['d'])
    w = b['w']
    loss = (nn.functional.binary_cross_entropy_with_logits(logit, b['y'], reduction='none') * w).sum() / w.sum()
    if b['ok'].any():
        loss = loss + ((((gp - b['g']) / gain_scale) ** 2) * w)[b['ok']].sum() / w[b['ok']].sum()
    if use_aux:
        nf = len(FAIL_CLASSES)
        loss = loss + (nn.functional.cross_entropy(a[:, :nf], b['fail'], reduction='none') * w).sum() / w.sum()
        if b['sty_ok'].any():
            loss = loss + ((((a[:, nf:nf + 12] - b['sty']) ** 2).mean(1)) * w)[b['sty_ok']].sum() / w[b['sty_ok']].sum()
        if b['cf_ok'].any():
            loss = loss + ((((torch.sigmoid(a[:, -1]) - b['cf']) ** 2)) * w)[b['cf_ok']].sum() / w[b['cf_ok']].sum()
    return loss
