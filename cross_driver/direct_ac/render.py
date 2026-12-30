"""AC setup files and job list of one batch of the head-to-head (PLAN_28dec.md).   render.py 1 | 2 | confirm   [--home DIR for tests]
Same writer as before (dcsrl.ac.setups.render) with the saved AC default file as template; checked by reproducing last night's files byte for byte.
Order fixed in advance: each arm's eight picks in a seeded random order, driven as pairs (one RL, one TuRBO-T); the first of the pair alternates R B B R B R R B in
batch 1 and is the other way round in batch 2. Confirmation: default, RL's winner and TuRBO-T's winner in a seeded random order.
If both arms pick the same AC setup it is driven once per arm, as separate drives: no measurement is shared."""
if __package__:
    from .env import ROOT
else:
    from env import ROOT
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from dcsrl.ac.setups import render
from rlsetup.ac.knobs import ACSetup
from rlsetup.assetto.car_probe.setups import SetupBounds, ini_dict
OLD = ROOT / 'runs/ac/pc/setups_real_a_best5_27dec'; LAST = ROOT / 'runs/ac_finetune_27dec/setups_acft_27dec'; FIRST = 'RBBRBRRB'
BASE = {(1, 'R'): 231, (1, 'B'): 241, (2, 'R'): 251, (2, 'B'): 261}; ARM = {'R': 'RL', 'B': 'TT'}
sha = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731


def batch_order(b):
    """[(arm, index of the pick)] in driving order."""
    o = {a: np.random.default_rng([20261228, b, k]).permutation(8).tolist() for k, a in enumerate('RB')}
    first = FIRST if b == 1 else FIRST.translate(str.maketrans('RB', 'BR')); out = []
    for i, f in enumerate(first): out += [(f, o[f][i]), ('B' if f == 'R' else 'R', o['B' if f == 'R' else 'R'][i])]
    return out


def confirm_order(): return [['default', 'R', 'B'][i] for i in np.random.default_rng([20261228, 3]).permutation(3)]


def main(which, home):
    out = home / 'setups'; out.mkdir(exist_ok=True); bounds = SetupBounds.load(); template = (OLD / 'dcsrl_00_default.ini').read_bytes().decode(); n = 0
    for f in json.load(open(LAST / 'manifest.json'))['files']:
        t, _ = render(ACSetup.from_dict(f['setup']), template, bounds); assert t.encode() == (LAST / f['file']).read_bytes(), f['file']; n += 1
    print('writer check:', n, 'files of 27 Dec reproduced byte for byte')
    default = json.load(open(LAST / 'manifest.json'))['files'][0]; items = []
    if which in '12':
        b = int(which); P = {a: json.load(open(home / f'picks/{a}{b}.json'))['picks'] for a in 'RB'}
        for a, i in batch_order(b): q = P[a][i]; items.append((f"dcsrl_{BASE[b, a] + i}_real_a_v3_h2h_{ARM[a]}{(b - 1) * 8 + i + 1}_{q['digest'][:8]}", q['setup'], a, q['name'], q['digest']))
    else:
        W = json.load(open(home / 'winners.json'))
        for a in confirm_order():
            if a == 'default': items.append(('dcsrl_271_real_a_v3_h2h_default', default['setup'], a, 'default', default['digest']))
            elif not W[a] or W[a]['selection_gain'] <= 0: print(a, 'found nothing faster than the default: its winner is the default')
            else: q = W[a]; items.append((f"dcsrl_{272 if a == 'R' else 273}_real_a_v3_h2h_win{ARM[a]}_{q['digest'][:8]}", q['setup'], a, q['name'], q['digest']))
    (out / 'dcsrl_00_default.ini').write_bytes(template.encode()); files = []
    for name, st, a, pick, dig in items:
        s = ACSetup.from_dict(st); assert s.snapped().digest() == s.digest() == dig, name
        t, _ = render(s, template, bounds); (out / f'{name}.ini').write_bytes(t.encode()); back = ini_dict(t)
        assert all(float(back[k]['VALUE']) == float(v) for k, v in s.saved_values().items()), name
        assert {k for k in back if back[k] != ini_dict(template)[k]} <= set(s.saved_values()), name
        files.append(dict(stem=name, arm=a, pick=pick, digest=dig, ini_sha256=sha(t.encode()), setup=s.to_dict(), saved_values=s.saved_values()))
    tag = f'b{which}' if which in '12' else 'confirm'
    json.dump(dict(block=tag, default_ini_sha256=sha(template.encode()), files=files), open(home / f'jobs/{tag}_manifest.json', 'w'), indent=1)
    json.dump([dict(name=f['stem'].split('_')[1], stem=f['stem'], out=f['stem'], alts='') for f in files], open(home / f'jobs/{tag}.json', 'w'), indent=1)
    print(tag, len(files), 'setups; order', ' '.join(f"{f['stem'].split('_')[1]}={f['pick']}" for f in files), '| different AC setups', len({f['digest'] for f in files}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('which', choices=['1', '2', 'confirm']); p.add_argument('--home', default=str(ROOT / 'runs/ac_h2h_28dec')); a = p.parse_args(); h = Path(a.home); (h / 'jobs').mkdir(exist_ok=True); main(a.which, h)
