"""fc_mech.py [threads]: the per-batch mechanism comparison of PLAN_29dec.md section 6, for the original V4 (its replays) and the
frozen-critic variant (as far as it has run). Offline; nothing is fed back. Writes report/mechanism.json and prints a table.
Shadow critic of the new variant: V4's refit rule applied to that search's own earlier batches (base-class method, same seeds)."""
import json
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '2')
sys.path.insert(0, str(Path(__file__).parent))
import fc_core as C                                                   # noqa: E402
import numpy as np                                                    # noqa: E402
import torch                                                          # noqa: E402
from scipy import stats                                               # noqa: E402
from dcsrl.critic_search import CriticSearch, expected_reward         # noqa: E402
from rlsetup.ac.knobs import KNOBS, ACSetup                           # noqa: E402

torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 2)
R, FIELDS = C.R, [k.field for k in KNOBS]
WING = FIELDS.index('wing_rear_deg')


def shadow(r, b):
    """What V4's critic would be after batch b of the frozen-critic search r (trained on that search's own trials only)."""
    f = C.HOME / 'replay' / 'shadow' / f'r{r}_b{b}.pkl'
    if f.exists():
        return pickle.loads(f.read_bytes())
    if b == 1:
        return C.snap(C.rdir_of(r), 1).critic
    s = C.snap(C.rdir_of(r), b)
    s.critic = shadow(r, b - 1)
    CriticSearch._update_critic(s, b)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(s.critic))
    return s.critic


def rho(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(stats.spearmanr(x, y)[0]) if len(x) >= 4 and len(set(x)) >= 4 and len(set(y)) >= 4 else None


def spread(A):
    A = np.asarray(A, float)
    d = np.sqrt(((A[:, None] - A[None]) ** 2).sum(-1))
    return float(d[np.triu_indices(len(A), 1)].mean())


def judge(critic, X, a, valid, gain, reward):
    p, g = critic.predict(X, None)
    s = expected_reward(critic, X, a)
    return {'p': p.tolist(), 'g': g.tolist(), 's': s.tolist(), 'rho_score_reward': rho(s, reward), 'rho_gain_valid': rho(g[valid], gain[valid])}


def batch(where, arm, r, b):
    pre, post = C.snap(where, b - 1), C.snap(where, b)
    ev = [e for e in post.evals if e['batch'] == b]
    X = np.array([ACSetup.from_dict(post.setups[e['key']]).to_normalized() for e in ev], float)
    raw = np.array([[post.setups[e['key']][f] for f in FIELDS] for e in ev], float)
    lab = np.array([np.nan if e['label_s'] is None else e['label_s'] for e in ev])
    valid, anchor = ~np.isnan(lab), pre.best()
    a, gain = R.DEFAULT_LABEL - anchor['label_s'], R.DEFAULT_LABEL - lab
    reward = np.where(valid, anchor['label_s'] - np.nan_to_num(lab), -1.)
    frozen = C.snap(where, 1).critic
    other = frozen if arm == 'V4' else shadow(r, b - 1)
    picks, pool = C.plan(pre)
    assert [x.digest() for x in picks] == [e['key'] for e in ev]
    so = expected_reward(other, pool, a)                              # what the other critic would have taken from the same candidates
    order = np.argsort(-so)
    sel = {tuple(np.round(x, 9)) for x in X}
    lg, clicks = post.log[b - 1], np.array([e['clicks'] for e in ev], float)
    astate = np.array([pre.setups[anchor['key']][f] for f in FIELDS], float)
    step = np.array([k.step for k in KNOBS], float)
    sd = pool.std(0)
    return {'arm': arm, 'repeat': r, 'batch': b, 'keys': [e['key'] for e in ev], 'valid': valid.tolist(), 'gain_ms': (1000 * gain).tolist(),
            'anchor_gain_ms': 1000 * a, 'anchor_rear_wing': astate[WING], 'beat_incumbent': int((lab[valid] < anchor['label_s']).sum()),
            'best_of_batch_minus_incumbent_ms': 1000 * float(np.nanmax(gain) - a) if valid.any() else None,
            'used': judge(pre.critic, X, a, valid, gain, reward), 'other': judge(other, X, a, valid, gain, reward),
            'other_critic_top8_also_picked': sum(tuple(np.round(pool[i], 9)) in sel for i in order[:8]),
            'rear_wing': raw[:, WING].tolist(), 'clicks_moved_from_anchor': ((raw - astate) / step).mean(0).round(3).tolist(),
            'shift_picks_vs_pool_sd': np.where(sd > 0, (X.mean(0) - pool.mean(0)) / np.where(sd > 0, sd, 1), 0).round(3).tolist(),
            'distance_from_anchor_clicks': float(np.sqrt((((raw - astate) / step) ** 2).sum(1)).mean()), 'spread_picks': spread(clicks),
            'spread_pool': spread(pool), 'kl': lg.get('kl'), 'drift_after': lg.get('drift_after'), 'updated': lg.get('updated'),
            'actor_mean_rear_wing_clicks': lg['mean_clicks'][WING]}


def table(rows):
    f = lambda v, d=1: '   –  ' if v is None or (isinstance(v, float) and np.isnan(v)) else f'{v:6.{d}f}'  # noqa: E731
    mean = lambda L: float(np.mean(L)) if len(L) else None  # noqa: E731
    out = {}
    for arm in ('V4', 'FC'):
        for b in range(2, 7):
            Q = [x for x in rows if x['arm'] == arm and x['batch'] == b]
            if not Q:
                continue
            v = np.concatenate([x['valid'] for x in Q])
            g = np.concatenate([x['gain_ms'] for x in Q]) / 1000
            q = {'searches': len(Q), 'valid_pct': 100 * float(v.mean()), 'beat_incumbent': sum(x['beat_incumbent'] for x in Q), 'of': len(v)}
            for who in ('used', 'other'):
                p, gh = np.concatenate([x[who]['p'] for x in Q]), np.concatenate([x[who]['g'] for x in Q])
                q[who] = {'p_pct': 100 * float(p.mean()), 'p_minus_valid': 100 * float(p.mean() - v.mean()), 'brier': float(((p - v) ** 2).mean()),
                          'gain_pred_ms': 1000 * float(gh[v].mean()), 'gain_meas_ms': 1000 * float(g[v].mean()), 'gain_mae_ms': 1000 * float(abs(gh[v] - g[v]).mean()),
                          'rho_score_reward': mean([x[who]['rho_score_reward'] for x in Q if x[who]['rho_score_reward'] is not None]),
                          'rho_gain_valid': mean([x[who]['rho_gain_valid'] for x in Q if x[who]['rho_gain_valid'] is not None])}
            for k in ('anchor_rear_wing', 'other_critic_top8_also_picked', 'distance_from_anchor_clicks', 'spread_picks', 'spread_pool', 'kl', 'drift_after', 'actor_mean_rear_wing_clicks'):
                q[k] = mean([x[k] for x in Q if x[k] is not None])
            q['rear_wing'] = float(np.mean([w for x in Q for w in x['rear_wing']]))
            q['shift_picks_vs_pool_sd'] = dict(zip(FIELDS, np.mean([x['shift_picks_vs_pool_sd'] for x in Q], 0).round(2).tolist()))
            q['clicks_moved_from_anchor'] = dict(zip(FIELDS, np.mean([x['clicks_moved_from_anchor'] for x in Q], 0).round(2).tolist()))
            out[f'{arm}_b{b}'] = q
    print('arm trials | valid%  beat | P% used  other | Brier used other | gain pred / meas ms (used) MAE used other | rank score used other | wing anchor picks | dist  spread | KL drift')
    for k, q in out.items():
        arm, b = k.split('_b')
        b = int(b)
        u, o = q['used'], q['other']
        print(f"{arm} {8 * b - 7:2d}-{8 * b:2d} |{f(q['valid_pct'])} {q['beat_incumbent']:3d}/{q['of']} |{f(u['p_pct'])}{f(o['p_pct'])} |{f(u['brier'], 2)}{f(o['brier'], 2)} |"
              f"{f(u['gain_pred_ms'], 0)}{f(u['gain_meas_ms'], 0)}  {f(u['gain_mae_ms'], 0)}{f(o['gain_mae_ms'], 0)} |{f(u['rho_score_reward'], 2)}{f(o['rho_score_reward'], 2)} |"
              f"{f(q['anchor_rear_wing'])}{f(q['rear_wing'])} |{f(q['distance_from_anchor_clicks'])}{f(q['spread_picks'])} |{f(q['kl'], 2)}{f(q['drift_after'], 2)}")
    return out


if __name__ == '__main__':
    store = C.HOME / 'report' / 'mechanism_rows.json'
    store.parent.mkdir(exist_ok=True)
    rows = json.loads(store.read_text()) if store.exists() else []
    have = {(x['arm'], x['repeat'], x['batch']) for x in rows}
    for r in C.REPEATS:
        for arm, where in (('V4', C.REPLAY / f'r{r}'), ('FC', C.rdir_of(r))):
            for b in range(2, 7):
                if (arm, r, b) not in have and (where / 'snap' / f'after_b{b}.pkl').exists():
                    rows.append(batch(where, arm, r, b))
    store.write_text(json.dumps(rows, default=float))
    res = table(rows)
    (C.HOME / 'report' / 'mechanism.json').write_text(json.dumps(res, indent=1, default=float))
