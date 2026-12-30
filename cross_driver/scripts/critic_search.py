"""Option C arms (dcsrl.critic_search): critic_ppo (pre-trained actor + PPO, critic filter) and critic_random (critic filter, no learning).

    set OCD_FIRST_LAP_DIR=<build copy>; set DCSRL_CAR=configs/car_v2.json
    python scripts/critic_search.py run    --driver D --base CKPT --variant critic_ppo|critic_random [--repeat 0] [--budget 200] [--procs 8]
    python scripts/critic_search.py status --driver D --variant V [--repeat 0]

Same start batch, seeds (5000 + 1000 repeat + j), budget and label rule as policy_search.py. The critic is trained on every driver
but D (their policy_* / turbo_* laps) and is fixed; pre-training (critic_ppo only) uses those drivers' drivable setups and the default
as anchors. Output runs/search/<driver>/<car>/<protocol>/<variant>_r<repeat>/.
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from dcsrl.paths import RUNS, configure  # noqa: E402

configure()
import numpy as np                                                   # noqa: E402
from dcsrl import jobs, problem                                       # noqa: E402
from dcsrl import ocd_critic as oc                                    # noqa: E402
from dcsrl import backend as sdb                                      # noqa: E402
from dcsrl.critic_search import HISTORY_PREFIX, VARIANTS, CriticSearch, train_critic  # noqa: E402
from policy_search import PREP, feasible, seed_of, status            # noqa: E402


def run_dir(driver, repeat, variant, hb=False):
    from dcsrl.history_start import PREFIX
    name = (PREFIX if hb else '') + variant          # hb: fair history test (dcsrl.history_start), start from the history best
    return RUNS / 'search' / driver / sdb.car_preset_name() / jobs.STYLE_PROTOCOL / f'{name}_r{repeat}'


def cmd_run(a):
    if a.hb and not VARIANTS[a.variant].history:
        raise SystemExit('--hb is the fair history test: only for critic_ppo_history')
    rdir = run_dir(a.driver, a.repeat, a.variant, a.hb)
    identity = jobs.driver_identity(a.driver, a.base)
    ens, data, h = train_critic(a.driver)
    critic_info = {'trained_on': sorted(data), 'data_hash': h, 'n_setups': {d: int(len(v['X'])) for d, v in data.items()},
                   'inputs': 'knobs only', 'fixed_during_search': not VARIANTS[a.variant].critic_online}
    history = None
    default_s = oc.default_label(a.driver)
    hist_setups = []
    if VARIANTS[a.variant].history and a.hb:        # the history the fair test fixed: all learning-off laps, one session, or local
        from dcsrl.history_start import history_default, history_rows
        hr = history_rows(a.driver)
        default_s = history_default(a.driver)
        lab = np.array([np.nan if r['label_s'] is None else r['label_s'] for r in hr])
        history = (np.stack([r['x'] for r in hr]), ~np.isnan(lab), default_s - lab)
        hist_setups = [r['setup'] for r, l in zip(hr, lab) if not np.isnan(l)]
        critic_info['history'] = {'runs': sorted({r['run'] for r in hr}), 'session': getattr(a, 'session', None),
                                  'local': bool(getattr(a, 'local', False)), 'default_s': default_s,
                                  'n_setups': len(hr), 'n_drivable': int((~np.isnan(lab)).sum())}
    elif VARIANTS[a.variant].history:               # "driver with history": this driver's own earlier learning-off searches only
        own = oc.dataset([a.driver])[a.driver]
        m = np.array([r.startswith(HISTORY_PREFIX) for r in own['runs']])
        history = (own['X'][m], own['drivable'][m], own['gain'][m])
        hist_setups = [s for s, keep, ok in zip(own['setups'], m, own['drivable']) if ok and keep]
        critic_info['history'] = {'runs': sorted({r for r in own['runs'] if r.startswith(HISTORY_PREFIX)}), 'n_setups': int(m.sum()),
                                  'n_drivable': int(own['drivable'][m].sum())}
    meta_path = rdir / 'meta.json'
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta['driver_identity'] != identity or meta['critic']['data_hash'] != h:
            raise SystemExit(f'{rdir} belongs to a different checkpoint, driver profile or critic; use another repeat')
    if (rdir / 'search.pkl').exists():
        search = CriticSearch.load(rdir)
    else:
        others = (np.vstack([v['X'] for v in data.values()]), np.concatenate([v['drivable'] for v in data.values()]),
                  np.concatenate([v['gain'] for v in data.values()]))
        search = CriticSearch(seed_of(a.repeat, 0), VARIANTS[a.variant], ens, critic_info, others, default_s, history)
        anchors = [problem.default_setup().to_dict()] + [s for v in data.values() for s, ok in zip(v['setups'], v['drivable']) if ok]
        anchors += hist_setups
        search.do_pretrain(anchors)
        if search.pretrain_log:
            print('pretrain:', json.dumps(search.pretrain_log[0]), '->', json.dumps(search.pretrain_log[-1]), flush=True)

    def drive(setups):
        j0 = search.n_driven

        def one(i_s):
            i, s = i_s
            j = j0 + i
            out = rdir / 'jobs' / f'j{j:03d}_{s.digest()}_s{seed_of(a.repeat, j)}'
            return jobs.run(a.driver, a.base, s, seed_of(a.repeat, j), out, device=a.device)['label_s']
        with ThreadPoolExecutor(max(1, a.procs)) as ex:
            return list(ex.map(one, enumerate(setups)))

    search.bind(drive, feasible, [0.])
    rdir.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps({'variant': a.variant, 'driver': a.driver, 'base': str(a.base), 'driver_identity': identity,
                                     'device': a.device, 'critic': critic_info}, indent=1))
    if not search.log:
        if a.hb:
            from dcsrl.history_start import preload
            preload(search, a.driver)
        else:
            prep = json.loads(PREP.read_text())
            search.start([(problem.setup_of(s['p']), s['source']) for s in prep['start']])
        search.save(rdir)
        print(f"batch 1: best {search.best()['label_s']:.3f}", flush=True)
    while search.n_driven < a.budget:
        b = len(search.log) + 1
        log = search.step(b)
        search.save(rdir)
        print(f"batch {b}: {log['n_new']} new ({log['n_infeasible']} infeasible skipped), labels "
              f"{[x and round(x, 3) for x in log['new_labels']]}; critic P {[round(x, 2) for x in log.get('critic_p', [])]}; "
              f"anchor {log.get('anchor_s', float('nan')):.3f}; best {log.get('best_s') or float('nan'):.3f}; driven {search.n_driven}", flush=True)
        if log['n_new'] == 0:
            print('no new setup found around the anchor: stop', flush=True)
            break
    status(search)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--driver', required=True)
    r.add_argument('--base', required=True, type=Path)
    r.add_argument('--variant', choices=sorted(VARIANTS), required=True)
    r.add_argument('--repeat', type=int, default=0)
    r.add_argument('--budget', type=int, default=200)
    r.add_argument('--procs', type=int, default=8)
    r.add_argument('--device', default='cpu')
    r.add_argument('--hb', action='store_true', help='fair history test: start from the history best (dcsrl.history_start)')
    r.add_argument('--session', type=int, help='small-history test #1: history = one 48-lap session (implies --hb)')
    r.add_argument('--local', action='store_true', help='with --session: the session as driven again on this machine')
    s = sub.add_parser('status')
    s.add_argument('--driver', required=True)
    s.add_argument('--variant', choices=sorted(VARIANTS), required=True)
    s.add_argument('--repeat', type=int, default=0)
    s.add_argument('--hb', action='store_true')
    s.add_argument('--session', type=int)
    s.add_argument('--local', action='store_true')
    a = ap.parse_args()
    if getattr(a, 'session', None) is not None:        # before dcsrl.history_start is imported (it reads the session once)
        import os
        os.environ['DCSRL_HISTORY_SESSION'] = str(a.session)
        if getattr(a, 'local', False):
            os.environ['DCSRL_HISTORY_LOCAL'] = '1'
        a.hb = True
    if a.cmd == 'run':
        cmd_run(a)
    else:
        status(CriticSearch.load(run_dir(a.driver, a.repeat, a.variant, a.hb)))


if __name__ == '__main__':
    main()
