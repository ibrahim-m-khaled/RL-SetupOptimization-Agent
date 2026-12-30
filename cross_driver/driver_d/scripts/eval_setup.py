#!/usr/bin/env python3
"""Label one AC setup with a frozen driver of this repo (R6b's monza_ac_v2), for driver-conditioned-setup-rl's setup searches.

    PYTHONPATH=<ocd_first_lap-f1>:. .venv/bin/python scripts/eval_setup.py --run runs/mac/D2/monza_ac_v2/seed0 \
        --ckpt runs/mac/D2/monza_ac_v2/seed0/checkpoints/best_monza_ac.zip --setup-json '{...}' --out result.json

Protocol "r6b-clean" (8 Dec 2026), the counterpart of dcsrl's jad-v2-accept without the style gate (this driver has no style):
  - nothing learns: the checkpoint is loaded and driven deterministically (actor mean); its sha256 is written into the result;
  - standard lap: the run's own evaluation start (eval_run_in_m before the line at 0.5 v_qss), eval_laps = 2, lap 2 timed;
  - N_STARTS alternate starts at s0 = (k + 0.5) L / N on Track.path (k = 0..N-1) at the same start-speed rule (0.5 x the QSS
    speed there), eval_laps = 2 from the first line crossing, lap 2 timed;
  - label [s] = mean lap 2 of the clean alternates; reliable when the standard lap is clean and at least MIN_CLEAN of the N alternates
    are clean; otherwise None (not drivable for this driver).
The env is the run's EnvConfig (config.json) with only eval_laps = 2 and the setup of each episode set to --setup-json (an
rlsetup.ac ACSetup dict, snapped and gated by the car config as in training). A setup the car refuses (gate) is not drivable."""
import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PROTOCOL = 'r6b-clean'
N_STARTS = 8
MIN_CLEAN = 7


def episode(env, actor, setup, start_s=None):
    from rlsetup.driving.evaluate import act
    opts = {'evaluation': True, 'setup': setup}
    if start_s is not None:
        opts['start_s'] = float(start_s)
    obs, _ = env.reset(seed=0, options=opts)
    while True:
        a, _ = act(actor, obs, True)
        obs, r, term, trunc, info = env.step(a)
        if term or trunc:
            break
    times = [l['lap_time_s'] for l in info['laps']]
    clean = info['termination'] == 'lap_complete' and len(times) == env.unwrapped.cfg.eval_laps
    return {'clean': bool(clean), 'lap_times_s': times, 'lap2_s': times[1] if clean else None,
            'end': info['termination'], 'truncation': info['truncation'], 'start_s': start_s}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True, help='the driver run folder (its config.json gives the env)')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--setup-json', required=True, help='ACSetup.to_dict() as JSON text, or @file')
    ap.add_argument('--out', required=True)
    ap.add_argument('--starts', type=int, default=N_STARTS)
    ap.add_argument('--min-clean', type=int, default=MIN_CLEAN)
    ap.add_argument('--no-standard-gate', action='store_true',
                    help='22 Dec "loose" label: drive the alternates even when the standard lap is not clean, and judge on the '
                         'alternates alone (use with --min-clean 5); the standard lap is still driven and recorded')
    a = ap.parse_args()
    t0 = time.time()
    from rlsetup.ac import car as ac_car
    import rlsetup.driving                         # registers the AC car and the custom tracks (rlsetup/tracks.py) before Track is bound
    from ocd_lap.track import Track
    ac_car.register(strict=True)
    from rlsetup.ac.knobs import ACSetup
    from rlsetup.driving import qss_profile, corners
    from rlsetup.driving.agent import StagedSAC
    from rlsetup.driving.env import DrivingEnv
    from rlsetup.driving.evaluate import actor_of
    from rlsetup.driving.reference import ReferenceLine
    from rlsetup.driving.train_config import train_config_from_dict
    from rlsetup.provenance import sha256_file
    run, ckpt = Path(a.run), Path(a.ckpt)
    text = Path(a.setup_json[1:]).read_text() if a.setup_json.startswith('@') else a.setup_json
    setup = ACSetup.from_dict(json.loads(text))
    cfg = train_config_from_dict(json.loads((run / 'config.json').read_text()))
    env_cfg = replace(cfg.env, eval_laps=2)
    track = Track(env_cfg.track)
    ref = ReferenceLine.for_track(track, env_cfg.reference)
    qss = qss_profile.for_env(track, env_cfg)
    table = corners.for_env(track, env_cfg, qss, ref)
    env = DrivingEnv(env_cfg, track=track, reference=ref, qss=qss, corners=table)
    model = StagedSAC.load(str(ckpt), device='cpu')
    actor = actor_of(model.policy)
    res = {'protocol': PROTOCOL, 'run': str(run), 'checkpoint': str(ckpt), 'checkpoint_sha256': sha256_file(ckpt),
           'run_config_sha256': sha256_file(run / 'config.json'), 'setup': setup.to_dict(), 'setup_digest': setup.digest(),
           'n_starts': a.starts, 'min_clean': a.min_clean, 'label_s': None}
    try:
        std = episode(env, actor, setup)
        alts = [episode(env, actor, setup, (k + .5) * track.length / a.starts) for k in range(a.starts)] if std['clean'] or a.no_standard_gate else []
    except Exception as e:                          # the car's gate (or a start that cannot settle) refuses this setup
        std, alts = {'clean': False, 'end': f'{type(e).__name__}: {e}'}, []
    clean = [x['lap2_s'] for x in alts if x['clean']]
    res.update(standard=std, starts=alts, starts_clean=len(clean))
    res['standard_gate'] = not a.no_standard_gate
    if not std['clean'] and not a.no_standard_gate:
        res['reason'] = f"standard lap not clean ({std.get('end')})"
    elif len(clean) < a.min_clean:
        res['reason'] = f'{len(clean)}/{a.starts} alternate starts clean'
    else:
        res['label_s'] = float(np.mean(clean))
        res['reason'] = f'{len(clean)}/{a.starts} clean'
    res['wall_s'] = round(time.time() - t0, 1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ('label_s', 'reason', 'wall_s')}))


if __name__ == '__main__':
    main()
