"""One evaluation of a setup by R6b's driver on car v3 (no style), for the pure setup-optimization paper (Ibrahim, 22 Dec 2026).

Ported from the main checkout's dcsrl/r6b_job.py (v2, 8 Dec). The driver is RL-SetupOptimization-Agent's monza_ac_v3_jad run
(R6b's SAC driver on the v3 car), frozen at its 3.4M checkpoint: the fastest R6b (default setup 86.279 s, 8/8 clean) and the one
Ibrahim chose on 22 Dec after the adapt test (scripts/r6b_adapt.py: fine-tuning never beat frozen). It lives in that repository's
own environment, so a job runs its scripts/eval_setup.py with its own venv (subprocess); the checkpoint's sha256 is checked on
every job.

Label rule "r6b-clean", the same numbers as Jad's drivers' rule without the style gate: deterministic, nothing learns; the standard
lap must be clean; 8 alternate starts at (k + 0.5) L / 8, lap 2 timed; label = mean lap 2 of the clean alternates when at least 7
of 8 are clean, else None. dcsrl.jobs.run / driver_identity dispatch here for DRIVER, so every searcher labels R6b the same way.
Run folders stay under jobs.STYLE_PROTOCOL like the other drivers'; each result and meta records PROTOCOL.
"""
import hashlib
import json
import os
import subprocess
from pathlib import Path

DRIVER = 'r6b_v3'
PROTOCOL = 'r6b-clean'
RL_REPO = Path(os.environ.get('RLSETUP_REPO', Path.home() / 'Documents' / 'RL-SetupOptimization-Agent'))
RUN = RL_REPO / 'runs' / 'mac' / 'D2' / 'monza_ac_v3_jad' / 'seed0'
CKPT = RL_REPO / 'runs/mac/D2/monza_ac_v3_jad/frozen/r6b_v3_3400k_run/checkpoints/r6b_v3_3400k.zip'
CKPT_SHA256 = '4426b3d3d1917820299fac838ffe708a989bd76aa10f78dd0a224aa220f53d4e'
OCD_F1 = Path(os.environ.get('RLSETUP_OCD_DIR', Path.home() / 'Desktop' / 'RESEARCH' / 'ocd_first_lap-f1'))
N_STARTS = 8
MIN_CLEAN = 7
_SHA = {}


def sha256(path):
    p = str(Path(path).resolve())
    if p not in _SHA:
        _SHA[p] = hashlib.sha256(Path(p).read_bytes()).hexdigest()
    return _SHA[p]


def driver_identity(ckpt):
    return {'driver': DRIVER, 'base_sha256': sha256(ckpt), 'run_config_sha256': sha256(RUN / 'config.json'), 'protocol': PROTOCOL,
            'car': 'ac_sf70h_v3 (rlsetup.ac replica, run monza_ac_v3_jad)', 'n_starts': N_STARTS, 'min_clean': MIN_CLEAN}


def run(ckpt, setup, seed, out):
    """Run one job (blocking), or return its cached result. `setup`: an rlsetup.ac ACSetup."""
    out = Path(out).resolve()
    res_path = out / 'result.json'
    identity = {**driver_identity(ckpt), 'setup_digest': setup.digest(), 'seed': int(seed)}
    if res_path.exists():
        r = json.loads(res_path.read_text())
        if r.get('job_identity') != identity:
            raise ValueError(f'{res_path} belongs to a different job or checkpoint; use a fresh job directory')
        return r
    out.mkdir(parents=True, exist_ok=True)
    (out / 'setup.json').write_text(json.dumps(setup.to_dict(), sort_keys=True))
    env = dict(os.environ, PYTHONPATH=f'{OCD_F1}:{RL_REPO}', PYTHONWARNINGS='ignore', OMP_NUM_THREADS='1')
    for k in ('VIRTUAL_ENV', 'OCD_FIRST_LAP_DIR', 'DCSRL_CAR', 'DCSRL_INSTALL'):   # R6b's own environment, not the style drivers'
        env.pop(k, None)
    cmd = [str(RL_REPO / '.venv' / 'bin' / 'python'), str(RL_REPO / 'scripts' / 'eval_setup.py'), '--run', str(RUN), '--ckpt', str(ckpt),
           '--setup-json', '@' + str(out / 'setup.json'), '--out', str(out / 'eval.json'), '--starts', str(N_STARTS),
           '--min-clean', str(MIN_CLEAN)]
    with open(out / 'job.log', 'w') as log:
        p = subprocess.run(cmd, cwd=RL_REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
    if p.returncode != 0 or not (out / 'eval.json').exists():
        # like jobs.run (Ibrahim, 13 Dec): a crashed job is not an undrivable setup; raise, write no result, the queue reruns it
        raise RuntimeError(f'R6b job failed (exit {p.returncode}), see {out / "job.log"}')
    r = json.loads((out / 'eval.json').read_text())
    if r['checkpoint_sha256'] != identity['base_sha256'] or r['setup_digest'] != setup.digest():
        raise RuntimeError(f'{out}: the evaluation ran another checkpoint or setup')
    r.update(job_identity=identity, driver=DRIVER, seed=int(seed), protocol=PROTOCOL)
    tmp = res_path.with_suffix('.tmp')
    tmp.write_text(json.dumps(r, indent=1, default=float))
    os.replace(tmp, res_path)
    return r


__all__ = ['DRIVER', 'PROTOCOL', 'CKPT', 'CKPT_SHA256', 'run', 'driver_identity']
