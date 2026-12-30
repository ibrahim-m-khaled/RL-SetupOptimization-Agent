"""Do V4's online refits make the critic better or worse on Driver D? (PLAN_29dec.md section 6, offline, no driving.)
Test set: every distinct Driver D setup that TuRBO, CMA-ES, TuRBO-T and RL without transfer measured, without the eight start setups and
without any setup of the V4 search whose critic is tested (no critic ever trained on a test row). Critics: the frozen one (start
fine-tune only) and the original V4's after each refit, r0-r9. Also per rear-wing angle, and near the setups V4 was choosing from."""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, str(Path(__file__).parent))
import fc_core as C                                                   # noqa: E402
import numpy as np                                                    # noqa: E402
import torch                                                          # noqa: E402
from scipy import stats                                               # noqa: E402
from rlsetup.ac.knobs import ACSetup                                  # noqa: E402

torch.set_num_threads(1)
R, OTHERS = C.R, ('turbo_restart_r', 'cma_r', 'r6b_xfer_turbo_r', 'r6b_notransfer_rl_r')


def rows():
    where, out = {}, {}
    for d in [*R.baseline_dirs(), *sorted(R.OUT_DIR.glob('*_r*'))]:           # setup of every measured key, from its own job folder
        for f in (d / 'jobs').glob('j*/setup.json'):
            where.setdefault(f.parent.name.split('_')[1], f)
    for d in [*R.baseline_dirs(), *sorted(R.OUT_DIR.glob('*_r*'))]:
        if not d.name.startswith(OTHERS):
            continue
        for e in json.loads((d / 'state.json').read_text())['evals']:
            if e['key'] in R.START_KEYS or e['key'] in out:
                continue
            s = ACSetup.from_dict(json.loads(where[e['key']].read_text()))
            assert s.digest() == e['key']
            out[e['key']] = (np.asarray(s.to_normalized(), float), e['label_s'], s.wing_rear_deg, d.name.rsplit('_r', 1)[0])
    return out


def score(p, g, valid, gain):
    pos, neg = p[valid], p[~valid]
    auc = float((pos[:, None] > neg[None]).mean() + .5 * (pos[:, None] == neg[None]).mean()) if len(pos) and len(neg) else None
    return {'n': len(p), 'valid_share': float(valid.mean()), 'mean_p': float(p.mean()), 'p_bias': float(p.mean() - valid.mean()),
            'brier': float(((p - valid) ** 2).mean()), 'auc': auc, 'gain_bias_s': float((g[valid] - gain[valid]).mean()),
            'gain_mae_s': float(abs(g[valid] - gain[valid]).mean()), 'gain_spearman': float(stats.spearmanr(g[valid], gain[valid])[0])}


if __name__ == '__main__':
    T = rows()
    keys = sorted(T)
    X, lab = np.array([T[k][0] for k in keys]), np.array([np.nan if T[k][1] is None else T[k][1] for k in keys])
    wing, valid = np.array([T[k][2] for k in keys]), ~np.isnan(lab)
    gain = R.DEFAULT_LABEL - lab
    res = {'test_setups': len(keys), 'by_method': {m: int(sum(T[k][3] == m[:-2] for k in keys)) for m in OTHERS}, 'critics': {}}
    fz = C.snap(C.REPLAY / 'r0', 1).critic
    pf, gf = fz.predict(X, None)
    res['critics']['frozen'] = {'all': score(pf, gf, valid, gain)}
    res['by_rear_wing_frozen'] = {int(w): {'n': int((wing == w).sum()), 'valid_share': float(valid[wing == w].mean()), 'mean_p': float(pf[wing == w].mean())}
                                  for w in np.unique(wing) if (wing == w).sum() >= 15}
    per = {b: [] for b in range(2, 7)}
    byw = {b: {} for b in range(2, 7)}
    for r in C.REPEATS:
        mine = {e['key'] for e in C.orig_state(r)['evals']}
        keep = np.array([k not in mine for k in keys])
        for b in range(2, 7):
            p, g = C.snap(C.REPLAY / f'r{r}', b).critic.predict(X, None)
            q = score(p[keep], g[keep], valid[keep], gain[keep])
            f = score(pf[keep], gf[keep], valid[keep], gain[keep])
            per[b].append({'repeat': r, 'online': q, 'frozen_same_rows': f})
            for w in res['by_rear_wing_frozen']:
                byw[b].setdefault(w, []).append(float(p[wing == w].mean()))
    names = ('mean_p', 'p_bias', 'brier', 'auc', 'gain_bias_s', 'gain_mae_s', 'gain_spearman')
    res['online_by_refit'] = {b: {m: {'online_mean': float(np.mean([x['online'][m] for x in L])), 'frozen_mean': float(np.mean([x['frozen_same_rows'][m] for x in L])),
                                      'online_minus_frozen': [round(x['online'][m] - x['frozen_same_rows'][m], 4) for x in L]} for m in names} for b, L in per.items()}
    res['online_mean_p_by_rear_wing'] = {b: {w: float(np.mean(v)) for w, v in d.items()} for b, d in byw.items()}
    (C.HOME / 'report').mkdir(exist_ok=True)
    (C.HOME / 'report/heldout_critics.json').write_text(json.dumps(res, indent=1))
    print('test setups', res['test_setups'], res['by_method'], 'valid %.1f %%' % (100 * valid.mean()))
    print('critic after            ' + '  '.join(f'{m:>13s}' for m in names))
    a = res['critics']['frozen']['all']
    print(f"frozen (start only)     " + '  '.join(f'{a[m]:13.3f}' for m in names))
    for b in range(2, 7):
        print(f'V4 refit after trial {8 * b:2d} ' + '  '.join(f"{res['online_by_refit'][b][m]['online_mean']:13.3f}" for m in names))
    print('better AUC than frozen, of 10 searches:', {8 * b: sum(x > 0 for x in res['online_by_refit'][b]['auc']['online_minus_frozen']) for b in per})
    print('rear wing: setups, measured drivable, frozen critic, V4 critic after 16 / 24 / 48')
    for w, v in res['by_rear_wing_frozen'].items():
        o = res['online_mean_p_by_rear_wing']
        print(f"  {w:2d}: {v['n']:4d}  {100 * v['valid_share']:5.1f} %  {100 * v['mean_p']:5.1f} %  " + ' / '.join(f'{100 * o[b][w]:5.1f}' for b in (2, 3, 6)))
