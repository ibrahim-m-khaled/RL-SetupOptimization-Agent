"""fc_questions.py K: questions 4 to 6 of PLAN_29dec.md section 6 from report/at_K.json. Bootstrap over searches (20,000 draws): the frozen
critic and V4 are drawn together by repeat (matched), TuRBO-T independently. Writes report/questions_K.json."""
import json
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parents[1]
K = sys.argv[1] if len(sys.argv) > 1 else '48'
A = json.loads((H / 'report' / f'at_{K}.json').read_text())
G = A['gain_ms']
FC, V4, TT = 'V4 frozen critic', 'Original V4', 'TuRBO-T'
rs = sorted(G[FC][K], key=int)
col = lambda a, k, r=None: np.array([G[a][k][x] for x in (r or sorted(G[a][k], key=int))])  # noqa: E731
fc, v4, tt = {k: col(FC, k, rs) for k in ('16', K)}, {k: col(V4, k, rs) for k in ('16', K)}, {k: col(TT, k) for k in ('16', K)}
rng = np.random.default_rng(20261229)
i, j = rng.integers(0, len(rs), (20000, len(rs))), rng.integers(0, len(tt[K]), (20000, len(tt[K])))
add = lambda d, ix: d[K][ix].mean(1) - d['16'][ix].mean(1)  # noqa: E731
ci = lambda x: [float(np.percentile(x, q)) for q in (2.5, 97.5)]  # noqa: E731
a_fc, a_v4, a_tt = add(fc, i), add(v4, i), add(tt, j)
pt = {n: float(d[K].mean() - d['16'].mean()) for n, d in (('fc', fc), ('v4', v4), ('tt', tt))}
gap_v4, gap_fc = tt[K][j].mean(1) - v4[K][i].mean(1), tt[K][j].mean(1) - fc[K][i].mean(1)
frac = (a_fc - a_v4) / (a_tt - a_v4)
out = {'K': int(K), 'repeats': len(rs), 'added_after_16_ms': pt,
       'turbo_t_lead_over_v4_ms': [float(tt[K].mean() - v4[K].mean()), *ci(gap_v4)], 'turbo_t_lead_over_frozen_ms': [float(tt[K].mean() - fc[K].mean()), *ci(gap_fc)],
       'lead_change_ms': [float(fc[K].mean() - v4[K].mean()), *ci(fc[K][i].mean(1) - v4[K][i].mean(1))],
       'fraction_of_late_gap_explained': [(pt['fc'] - pt['v4']) / (pt['tt'] - pt['v4']), *ci(frac)], 'draws_with_gap_below_5ms': float((a_tt - a_v4 < 5).mean()),
       'repeats_leading': {'frozen over V4': int((fc[K] > v4[K] + 1e-9).sum()), 'V4 over frozen': int((v4[K] > fc[K] + 1e-9).sum()), 'equal': int((abs(fc[K] - v4[K]) <= 1e-9).sum())}}
(H / 'report' / f'questions_{K}.json').write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
