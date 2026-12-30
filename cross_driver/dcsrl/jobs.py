"""One evaluation of a setup by a style driver ("job"), and its label.

Job = fine-tune the driver's base checkpoint (adapted to the v2 car at the default setup) on the setup for K steps with style-rl's
own trainer (scripts/style_drive.py -> drive_train.py, the driver's flags from configs/drivers/<name>.json), then style-rl's own
evaluation at step K of the FINAL policy (no checkpoint selection, as A3's fixed K*):
  - one deterministic flying lap from the standard start (lap 2 timed),
  - when that is clean: deterministic flying laps from N_STARTS other start stations around the lap,
  - Jad's full style-zone report of every clean lap.
Label [s] = mean lap 2 of the alternate laps that are clean and still the requested driver (nearest of Jad's drivers, steering in
the human range). Reliable when the standard lap is clean and inside Jad's paper style gate (distance at most the zone radius,
nearest driver, steering ratio) and at least MIN_CLEAN of the N_STARTS alternate laps are clean and still the driver; otherwise
None. This is Jad's acceptance rule of the v2 drivers (style-rl agents/*_monza_v2/README.md, "Use"): the zone radius is checked on
the standard lap only (jad-v2-accept; jad-paper-v3 also checked it on every alternate lap, and rejected the v2 Attacker's default
setup for two alternate laps at distance 0.721 / 0.724 > 0.72). An alternate lap that is not the driver is left out (like a
crash), not fatal; a broken or mismatched style report is fatal.
Deterministic laps, not A3's stochastic ones: the style driver's exploration noise makes its stochastic laps ~15 s slower
(docs/FINDINGS.md 4).

Per-job choices (docs/PLAN.md): K = 10k steps (A3), actor frozen for the first WARMUP = 5k (the critics learn the setup first), actor lr
3e-6 after that (Jad's re-test value; 20k at 3e-5 broke the driver, Findings 14), fixed style and feet gate at the driver's declared level,
envelope = the base envelope (the driver's knowledge of the car does not change with the setup).
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from math import isfinite
from pathlib import Path
from tempfile import mkdtemp

from .paths import ROOT, configure
from .backend import car_config_digest, car_preset_name
from .style_audit import report_path

K_STEPS = 1                       # Ibrahim 2 Dec: FROZEN driver (evaluation at step 1, before any update; learning starts at 2000). Any fine-tune broke it (Findings 14)
WARMUP = 5_000
ACTOR_LR = 3e-6                  # Jad's re-test value (README of z10)
N_STARTS = 8
JOB_ENVS = 1                      # per job; a batch runs 8 jobs in parallel (after the driver's own n_envs: argparse keeps the last)
JOB_BUFFER = 200_000             # holds the whole 20k-step job (style-rl's default 1M is ~1.3 GB per process)
MIN_CLEAN = 7
DEFAULT_ENVELOPE = None          # None = the car preset's envelope (configs/car_v2.json)
DEFAULT_DEVICE = 'cuda'
HISTORY_PROTOCOL = 'jad-v2-accept'  # Jad's v2 acceptance rule: zone radius on the standard lap; alternates clean and still the driver.
                                    # Every run before 23 Dec 2026 lives in this folder.
# Label rule (Ibrahim, 22 Dec 2026: "style is irrelevant for now"). Unset / 'jad-v2-accept': unchanged behaviour. 'clean7': style-free
# label (label_style_free) for new jobs; new runs go to their own folder CLEAN7_PROTOCOL; the earlier runs stay where they are and are
# read (never written) as history, relabelled style-free by dcsrl.relabel from their stored raw results.
LABEL_RULES = ('jad-v2-accept', 'clean7')
LABEL_RULE = os.environ.get('DCSRL_LABEL_RULE') or 'jad-v2-accept'
if LABEL_RULE not in LABEL_RULES:
    raise RuntimeError(f'DCSRL_LABEL_RULE={LABEL_RULE!r}: expected one of {LABEL_RULES}')
CLEAN7_PROTOCOL = 'clean7-v1'
STYLE_PROTOCOL = HISTORY_PROTOCOL if LABEL_RULE == 'jad-v2-accept' else CLEAN7_PROTOCOL   # the output folder of new runs
# A lap that ended like this is a driving failure. None / 'None' = the env's termination is None, i.e. the lap was truncated: a stall
# or the 900 s evaluation limit (rlsetup/driving/env.py, termination vs truncation); checked on Wide's cma_r0 j064: the car stopped on
# track, full brake, 0.01 m/s (22 Dec). Any other non-clean end (runtime_error, nonfinite, ...) is not a driving fact: 'incomplete'.
PHYSICAL_ENDS = ('off_track', 'wrong_way', 'stall', None, 'None')


def driver_config(name):
    return json.loads((ROOT / 'configs' / 'drivers' / f'{name}.json').read_text())


def style_contract(cfg):
    """The profile declared by Jad's driver flags and target library."""
    flags = cfg['env_flags']

    def value(flag):
        index = len(flags) - 1 - flags[::-1].index(flag)
        return flags[index + 1]

    keys = [key.strip() for key in value('--zone-keys').split(',') if key.strip()]
    return {'target': value('--zone'), 'eps': float(value('--zone-eps')), 'keys': keys, 'targets': cfg['style_targets']}


def driver_identity(driver, base_ckpt):
    """Identify a label's requested driver profile and exact warm-start weights."""
    from . import r6b_job
    if driver == r6b_job.DRIVER:                 # R6b (no style, own repository): dcsrl/r6b_job.py, 22 Dec 2026
        return r6b_job.driver_identity(base_ckpt)
    cfg = json.dumps(driver_config(driver), sort_keys=True).encode()
    with Path(base_ckpt).open('rb') as stream:
        base_sha256 = hashlib.file_digest(stream, 'sha256').hexdigest()
    return {'driver': driver, 'driver_config_sha256': hashlib.sha256(cfg).hexdigest(), 'base_sha256': base_sha256,
            'car': car_preset_name(), 'car_config_sha256': car_config_digest()}


def command(driver, base_ckpt, setup, seed, out, *, k=K_STEPS, warmup=WARMUP, actor_lr=ACTOR_LR, envelope=DEFAULT_ENVELOPE,
            device=DEFAULT_DEVICE, n_starts=N_STARTS, python=None, train_dir=None):
    """(argv, setup_json_path) of one job. `setup` is an ACSetup; it is written to out/setup.json."""
    cfg = driver_config(driver)
    contract = style_contract(cfg)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sj = out / 'setup.json'
    sj.write_text(json.dumps(setup.to_dict(), sort_keys=True, indent=1))
    argv = [python or sys.executable, str(ROOT / 'scripts' / 'style_drive.py'), '--setup-json', str(sj), '--setup-style-audit', '--',
            '--out', str(train_dir or out / 'train'), *(['--envelope', str(envelope)] if envelope else []), '--device', device, '--seed', str(int(seed)),
            '--steps', str(k), '--eval-interval', str(k), '--eval-stochastic', '0', '--reliability-starts', str(n_starts),
            '--init-from', str(base_ckpt), '--init-actor-lr', str(actor_lr), '--online-warmup', str(warmup),
            *cfg['env_flags'], *cfg['train_flags'], '--n-envs', str(JOB_ENVS), '--buffer-size', str(JOB_BUFFER),
            '--zone-start-eps', str(contract['eps']), '--zone-gate-up', '0', '--zone-gate-down', '0']
    return argv, sj


def job_identity(driver, base_ckpt, setup, seed, **kw):
    """The complete identity a stored result must match to be reused (run() raises on any difference). Same keys and
    values as before this helper existed (22 Dec: factored out so reuse can be checked without running a job)."""
    base_ckpt = Path(base_ckpt).resolve()
    envelope = kw.get('envelope', DEFAULT_ENVELOPE)
    if envelope is not None:
        envelope = Path(envelope).resolve()
    return {
        **driver_identity(driver, base_ckpt), 'setup_digest': setup.digest(), 'seed': int(seed),
        'k': kw.get('k', K_STEPS), 'n_starts': kw.get('n_starts', N_STARTS), 'warmup': kw.get('warmup', WARMUP),
        'actor_lr': kw.get('actor_lr', ACTOR_LR), 'envelope': str(envelope) if envelope is not None else None,
        'device': kw.get('device', DEFAULT_DEVICE), 'python': kw.get('python') or sys.executable,
    }


def run(driver, base_ckpt, setup, seed, out, **kw):
    """Run one job (blocking), or return its result if this style protocol produced it."""
    from . import r6b_job
    if driver == r6b_job.DRIVER:                 # R6b: same call for every searcher, its own label rule r6b-clean (no style gate)
        return r6b_job.run(base_ckpt, setup, seed, out)
    out = Path(out).resolve()
    res_path = out / 'result.json'
    result = json.loads(res_path.read_text()) if res_path.exists() else None
    if result is not None and result.get('style_protocol') != STYLE_PROTOCOL:
        raise ValueError(f'{res_path} is from an earlier style protocol; use a fresh job directory')
    base_ckpt = Path(base_ckpt).resolve()
    k = kw.get('k', K_STEPS)
    n_starts = kw.get('n_starts', N_STARTS)
    envelope = kw.get('envelope', DEFAULT_ENVELOPE)
    if envelope is not None:
        envelope = Path(envelope).resolve()
        kw['envelope'] = envelope
    identity = job_identity(driver, base_ckpt, setup, seed, **kw)
    if result is not None:
        if result.get('job_identity') != identity:
            raise ValueError(f'{res_path} belongs to a different job or driver profile; use a fresh job directory')
        return result
    if LABEL_RULE == 'clean7':
        reused = reuse_history_job(out, identity)
        if reused is not None:
            return reused
    configure()
    contract = style_contract(driver_config(driver))
    train_dir = out / 'train'
    if train_dir.exists():
        train_dir = Path(mkdtemp(prefix='train_retry_', dir=out))
    argv, _ = command(driver, base_ckpt, setup, seed, out, train_dir=train_dir, **kw)
    t0 = time.time()
    with open(out / 'job.log', 'w') as log:
        rc = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT,
                            env={**os.environ, 'STYLE_TARGETS': contract['targets']}).returncode
    if rc:
        # Ibrahim, 13 Dec: a crashed label job (out of memory, killed, ...) is not an undrivable setup. Raise and write no result.json,
        # so the search stops (the queue retries it; it resumes from search.pkl) and the job runs again instead of becoming a None label.
        tail = (out / 'job.log').read_text(errors='replace')[-2000:]
        raise RuntimeError(f'label job {out} exited with code {rc}; no result written, rerun the search\n{tail}')
    res = summarise(train_dir, k, n_starts)
    if not rc:
        effective_path = train_dir / 'warm_start_effective.json'
        effective = json.loads(effective_path.read_text()) if effective_path.is_file() else {}
        if effective.get('seed') != int(seed):
            raise RuntimeError(f'{train_dir} does not prove that training used the requested seed {seed}')
        res['warm_start_effective'] = effective
    res.update(driver=driver, seed=int(seed), setup=setup.to_dict(), setup_digest=setup.digest(), base_ckpt=str(base_ckpt),
               returncode=rc, wall_s=round(time.time() - t0, 1), argv=argv, style_protocol=STYLE_PROTOCOL, style_contract=contract,
               job_identity=identity)
    res['label_s'], res['reason'] = active_label(res)
    if LABEL_RULE == 'clean7':
        res['label_rule'], res['failure'] = 'clean7', failure_category(res)
        res['label_s_jad'], res['reason_jad'] = label(res)            # the old rule's label, for reference only
    tmp = res_path.with_suffix('.tmp')
    tmp.write_text(json.dumps(res, indent=1, sort_keys=True, default=str))
    os.replace(tmp, res_path)
    if os.environ.get('DCSRL_KEEP_CHECKPOINTS') != '1':
        # Ibrahim, 7 Dec: the per-job driver copies (train/checkpoints/*.zip, ~7.4 MB each, up to 5 per job) are bit-identical to
        # the frozen base driver (K_STEPS = 1; checked: actor max |diff| 0) and filled the disk (61 GB). The label, symptoms and lap
        # traces stay in result.json, train/laps and train/*.npz; reruns read result.json only.
        for f in (train_dir / 'checkpoints').glob('*.zip'):
            f.unlink()
    return res


def reuse_history_job(out, identity):
    """clean7 only: the same job (same relative path, complete identity incl. seed) already driven in the history folder on this
    machine -> its raw result relabelled style-free, written to `out` (the history file is only read). Labels are deterministic
    (frozen driver, K_STEPS = 1), so an identical job need not be driven again. None when there is no identical job."""
    parts = Path(out).parts
    if CLEAN7_PROTOCOL not in parts:
        return None
    i = len(parts) - 1 - parts[::-1].index(CLEAN7_PROTOCOL)
    src = Path(*parts[:i], HISTORY_PROTOCOL, *parts[i + 1:]) / 'result.json'
    if not src.is_file():
        return None
    old = json.loads(src.read_text())
    if old.get('job_identity') != identity or old.get('style_protocol') != HISTORY_PROTOCOL or old.get('returncode', 0):
        return None
    res = dict(old)
    res['label_s_jad'], res['reason_jad'] = old.get('label_s'), old.get('reason')
    res['label_s'], res['reason'] = label_style_free(old)
    res.update(label_rule='clean7', failure=failure_category(old), style_protocol=CLEAN7_PROTOCOL, reused_from=str(src))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = (out / 'result.json').with_suffix('.tmp')
    tmp.write_text(json.dumps(res, indent=1, sort_keys=True, default=str))
    os.replace(tmp, out / 'result.json')
    return res


def summarise(train_dir, k, n_starts):
    """Read the standard lap and alternate style reports from the exact evaluation step."""
    train_dir = Path(train_dir)
    p = train_dir / 'evals.jsonl'
    recs = [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []
    rec = next((r for r in reversed(recs) if r.get('step') == k), None)
    if rec is None:
        return {'evaluated': False, 'n_evals': len(recs)}
    rel = (rec.get('reliability') or {}).get('monza') or {}
    audit = report_path(train_dir, k)
    starts = json.loads(audit.read_text()).get('monza', []) if audit.is_file() else []
    zone = rec.get('zone')
    return {'evaluated': True, 'step': rec['step'], 'det_clean': rec.get('det_clean'), 'det_end': rec.get('det_end'),
            'det_lap2_s': rec.get('det_lap2_s'), 'starts_of': len(starts), 'starts_clean': rel.get('clean', 0),
            'starts_lap2_s': rel.get('lap2_s', []), 'starts_ends': rel.get('ends', []), 'n_starts': n_starts,
            'zone': zone, 'zone_D': (zone or {}).get('D_zone'), 'starts': starts,
            'smooth': rec.get('smooth'), 'eval_wall_s': rec.get('eval_wall_s')}


def finite_number(value):
    return type(value) in (int, float) and isfinite(value)


OUT_OF_STYLE = ('nearest style is', 'steering-angle ratio failed', "outside Jad's style zone")


def style_failure(zone, expected, check_radius=True):
    if not isinstance(zone, dict):
        return 'missing style report'
    if zone.get('keys') != expected['keys'] or zone.get('eps') != expected['eps']:
        return 'style report uses a different profile'
    numbers = zone.get('numbers')
    if not isinstance(numbers, dict) or not all(finite_number(numbers.get(key)) for key in expected['keys']):
        return 'missing or invalid active style numbers'
    if not finite_number(zone.get('D_zone')) or not finite_number(zone.get('angle_ratio')):
        return 'missing or invalid style distance or steering ratio'
    if zone.get('nearest') != expected['target']:
        return f"nearest style is {zone.get('nearest')!r}, expected {expected['target']!r}"
    if zone.get('ratio_ok') is not True:
        return 'steering-angle ratio failed'
    if check_radius and zone.get('inside_paper') is not True:
        return f"outside Jad's style zone (D {zone['D_zone']})"
    return None


def label_style_free(res, min_clean=MIN_CLEAN):
    """(label [s] or None, reason) with every style check removed (Ibrahim, 22 Dec 2026: style is irrelevant for now).
    Same rule as label() otherwise: standard lap clean, all alternate starts recorded, >= min_clean of them clean;
    label = mean lap 2 of the clean alternates. Works on existing results: the job records every start even when style fails."""
    if res.get('returncode', 0):
        return None, f"training failed (exit code {res['returncode']})"
    if not res.get('evaluated'):
        return None, 'no evaluation at step K (crash or infeasible setup)'
    if res.get('det_clean') is not True:
        return None, f"standard lap not clean ({res.get('det_end')})"
    starts = res.get('starts', [])
    if [s.get('index') for s in starts] != list(range(res['n_starts'])):
        return None, f"alternate-start audit incomplete ({len(starts)}/{res['n_starts']} records)"
    laps = [s['lap2_s'] for s in starts if s.get('clean') is True and finite_number(s.get('lap2_s')) and s['lap2_s'] > 0]
    if len(laps) < min_clean:
        return None, f"{len(laps)}/{res['n_starts']} starts clean"
    return sum(laps) / len(laps), f"{len(laps)}/{res['n_starts']} clean"


def failure_category(res, min_clean=MIN_CLEAN):
    """'valid' | 'physical' | 'incomplete' under the style-free rule (22 Dec, review: tell infrastructure apart from driving).
    physical: the standard lap or enough alternate starts ended off track, wrong way or truncated (stall / time limit).
    incomplete: no evaluation, missing start records, or laps that ended any other way (runtime error, nonfinite, ...) such that the
    clean count could have reached min_clean had those laps run. A crashed job (exit code != 0) never gets this far: run() raises and writes no result."""
    lab, _ = label_style_free(res, min_clean)
    if lab is not None:
        return 'valid'
    if res.get('returncode', 0) or not res.get('evaluated'):
        return 'incomplete'
    if res.get('det_clean') is not True:
        return 'physical' if res.get('det_end') in PHYSICAL_ENDS else 'incomplete'
    starts = res.get('starts', [])
    if [s.get('index') for s in starts] != list(range(res['n_starts'])):
        return 'incomplete'
    clean = sum(1 for s in starts if s.get('clean') is True and finite_number(s.get('lap2_s')) and s['lap2_s'] > 0)
    unknown = sum(1 for s in starts if s.get('clean') is not True and s.get('end') not in PHYSICAL_ENDS)
    return 'incomplete' if clean + unknown >= min_clean else 'physical'


def active_label(res, min_clean=MIN_CLEAN):
    """(label, reason) under LABEL_RULE."""
    return label_style_free(res, min_clean) if LABEL_RULE == 'clean7' else label(res, min_clean)


def label(res, min_clean=MIN_CLEAN):
    """(label [s] or None, reason)."""
    if res.get('returncode', 0):
        return None, f"training failed (exit code {res['returncode']})"
    if not res.get('evaluated'):
        return None, 'no evaluation at step K (crash or infeasible setup)'
    if res.get('det_clean') is not True:
        return None, f"standard lap not clean ({res.get('det_end')})"
    standard_time = res.get('det_lap2_s')
    if not finite_number(standard_time) or standard_time <= 0:
        return None, 'standard lap: missing or invalid lap time'
    expected = res.get('style_contract')
    if expected is None:
        return None, 'missing expected style profile'
    failure = style_failure(res.get('zone'), expected)
    if failure:
        return None, f'standard lap: {failure}'
    starts = res.get('starts', [])
    n_starts = res['n_starts']
    if [s.get('index') for s in starts] != list(range(n_starts)):
        return None, f'alternate-start audit incomplete ({len(starts)}/{n_starts} records)'
    laps, out_of_style = [], []
    for start in starts:
        if start.get('clean') is False:
            continue
        name = f"alternate start {start['index'] + 1}"
        if start.get('clean') is not True:
            return None, f'{name}: missing completion status'
        lap = start.get('lap2_s')
        if not finite_number(lap) or lap <= 0:
            return None, f'{name}: missing or invalid lap time'
        failure = style_failure(start.get('zone'), expected, check_radius=False)
        if failure and failure.startswith(OUT_OF_STYLE):
            out_of_style.append(f"{start['index'] + 1}: {failure}")
            continue
        if failure:
            return None, f'{name}: {failure}'
        laps.append(lap)
    note = f" (out of style: {'; '.join(out_of_style)})" if out_of_style else ''
    if len(laps) < min_clean:
        return None, f'{len(laps)}/{n_starts} starts clean and still the driver{note}'
    return sum(laps) / len(laps), f'{len(laps)}/{n_starts} clean and still the driver{note}'
