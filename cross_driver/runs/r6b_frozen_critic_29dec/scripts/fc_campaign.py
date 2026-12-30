"""Persistent runner of the ten V4_FROZEN_CRITIC searches (REQUEST_29dec.md, PLAN_29dec.md). Safe to start again at any time: every
finished simulator job and every finished batch is on disk, and a lock allows one runner only.

The ten repeats advance together, one batch of eight at a time (trials 17-24 of all ten, then 25-32, 33-40, 41-48), on eight simulator
slots, the number the original runs used. A search never waits for another one's outcome and never sees it: its next eight setups are
fixed by its own state (original step() on a copy, written to plans/ with the critic's predictions BEFORE anything is driven); the
same step() then runs for real on the measured labels. Labels are deterministic, so the schedule cannot change a result."""
import fcntl
import json
import os
import subprocess
import sys
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import fc_core as C                                                   # noqa: E402
import freeze as F                                                    # noqa: E402

SLOTS, BUDGETS, TRIES, HANG_S = 8, (24, 32, 40, 48), 3, 3600
LOG, EVENTS, PLANS, STOP = C.HOME / 'logs/campaign.log', C.HOME / 'monitor/events', C.HOME / 'plans', C.HOME / 'STOP'
JOBS = C.HOME / 'logs/jobs.jsonl'


if os.environ.get('FC_MOCK'):                                # rehearsal: a fake driver instead of the simulator, one job fails once
    import random

    def _mock(driver, ckpt, setup, seed, out):
        out = Path(out)
        if (out / 'result.json').exists():
            return json.loads((out / 'result.json').read_text())
        out.mkdir(parents=True, exist_ok=True)
        time.sleep(random.uniform(.05, float(os.environ['FC_MOCK'])))
        if int(setup.digest(), 16) % 11 == 0 and not (out / 'failed_once').exists():
            (out / 'failed_once').write_text('x')
            raise RuntimeError('mock crash')
        r = {'label_s': C.R.mock_label(setup), 'wall_s': 1.}
        (out / 'result.json').write_text(json.dumps(r))
        return r
    C.jobs.run = _mock


def say(m):
    with open(LOG, 'a') as f:
        f.write(f"[{time.strftime('%d %H:%M:%S')}] {m}\n")


def event(name, text):
    EVENTS.mkdir(parents=True, exist_ok=True)
    p = EVENTS / name
    if not p.exists():
        p.write_text(f"{time.strftime('%F %T')} {text}\n")
        say(f'EVENT {name}: {text}')


def put(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    tmp.replace(path)


def job_dir(r, j, key):
    return C.rdir_of(r) / 'jobs' / f'j{j:03d}_{key}_s{C.R.seed_of(r, j)}'


def drive_one(r, j, key, setup):
    t0, there = time.time(), (job_dir(r, j, key) / 'result.json').exists()
    res = C.jobs.run(C.R.DRIVER, C.R.CKPT, setup, C.R.seed_of(r, j), job_dir(r, j, key))
    if there:                                                # finished before a restart: read back, not driven again
        return res['label_s']
    with open(JOBS, 'a') as f:
        f.write(json.dumps({'r': r, 'j': j, 'key': key, 'label_s': res['label_s'], 'wall_s': res.get('wall_s'), 'start': t0, 'end': time.time()}) + '\n')
    return res['label_s']


def own_evaluators():
    """Pids of simulator processes writing into this experiment's search folder (started by a runner of this experiment)."""
    out = subprocess.run(['pgrep', '-f', f'eval_setup.py.*{C.SEARCH}/'], capture_output=True, text=True).stdout.split()
    return [int(x) for x in out]


def finalise(r, budget, cache, driven, owner, planned):
    s, rdir = C.CriticSearch.load(C.rdir_of(r)), C.rdir_of(r)
    asked = []

    def drive(setups):
        labs = []
        for i, x in enumerate(setups):
            k, j = x.digest(), s.n_driven + i
            asked.append(k)
            if k in cache:
                labs.append(cache[k][0])
                s.r6b_cache_hits[k] = cache[k][1]
            elif owner[k] != r:                              # picked by two searches in this wave, driven once
                labs.append(driven[k])
                s.r6b_cache_hits[k] = f'{C.VARIANT}_r{owner[k]}'
            else:                                            # its own finished job, read back with the identity check
                labs.append(C.jobs.run(C.R.DRIVER, C.R.CKPT, x, C.R.seed_of(r, j), job_dir(r, j, k))['label_s'])
        return labs
    s.bind(drive, C.R.feasible, [0.])
    with C.snapshots(rdir / 'snap'):
        C.R.run_search(s, rdir, None, budget=budget, log=lambda m: say(f'r{r} {m}'))
    if asked != planned:
        raise RuntimeError(f'r{r}: the real step asked for other setups than the plan')
    codes = C.check_search(r, budget)
    if codes:
        raise RuntimeError(f'r{r} at {budget}: ' + '; '.join(codes))


def wave(budget, blocked):
    b, cache = budget // 8, C.label_cache()
    todo, plans, queue, owner = {}, {}, [], {}
    for r in C.REPEATS:
        if r in blocked:
            continue
        s = C.CriticSearch.load(C.rdir_of(r))
        if s.n_driven >= budget:
            continue
        if s.n_driven != budget - 8:
            raise RuntimeError(f'r{r} has {s.n_driven} evaluations before the batch that ends at {budget}')
        t0 = time.time()
        setups, pool = C.plan(s)
        keys = [x.digest() for x in setups]
        X = C.np.array([x.to_normalized() for x in setups])
        p, g = s.critic.predict(X, None)
        plans[r] = {'keys': keys, 'plan_s': round(time.time() - t0, 2), 'pool': len(pool), 'critic_sha256': C.critic_sha(s.critic),
                    'critic_p': p.tolist(), 'critic_gain_over_default': g.tolist(), 'anchor_key': s.best()['key'], 'anchor_s': s.best()['label_s'],
                    'setups': [x.to_dict() for x in setups], 'label_known': [k in cache for k in keys]}
        todo[r] = keys
        for i, (k, x) in enumerate(zip(keys, setups)):
            if k not in cache and k not in owner:
                owner[k] = r
                queue.append((r, s.n_driven + i, k, x))
    if not todo:
        return
    pf = PLANS / f'batch{b}.json'
    if pf.exists():                                          # restarted in the middle of a wave: the plan may not change
        old = json.loads(pf.read_text())['searches']
        if any(old[str(r)]['keys'] != plans[r]['keys'] for r in plans if str(r) in old):
            raise RuntimeError(f'batch {b}: the plan after the restart differs from the saved one')
    else:
        put(pf, {'written': time.strftime('%F %T'), 'note': 'written before any setup of this batch was driven', 'searches': plans})
    say(f'batch {b} (up to {budget}): {len(todo)} searches, {sum(map(len, todo.values()))} picks, {len(queue)} to drive')
    driven, tries, started, live = {}, {}, {}, {}

    def ready(r):
        return all(k in cache or k in driven for k in todo[r])

    def close():
        for r in [r for r in todo if ready(r)]:
            keys = todo.pop(r)
            finalise(r, budget, cache, driven, owner, keys)
            n = sum(1 for q in C.REPEATS if C.n_evals(q) >= budget)
            say(f'r{r} finished batch {b} ({n} of 10)')
            if budget == 48 and n == 1:
                event('first_repeat_48', f'r{r} is the first complete search')
            if n == 5:
                analyse(budget)
                event(f'five_repeats_{budget}', 'five repeats are complete')
    close()
    with ThreadPoolExecutor(SLOTS) as ex:
        def submit(q):
            f = ex.submit(timed, q)
            live[f] = q

        def timed(q):
            started[q[2]] = time.time()
            return drive_one(*q)
        for q in queue:
            submit(q)
        while live:
            fin, _ = wait(list(live), timeout=30, return_when=FIRST_COMPLETED)
            for f in fin:
                q = live.pop(f)
                if f.cancelled():
                    continue
                try:
                    driven[q[2]] = f.result()
                except Exception as e:                       # a crashed job is not an undrivable setup: drive it again
                    tries[q[2]] = tries.get(q[2], 0) + 1
                    say(f'JOB FAILED r{q[0]} j{q[1]} {q[2]} try {tries[q[2]]}: {e}')
                    if tries[q[2]] < TRIES and not STOP.exists():
                        submit(q)
                    else:
                        event(f'ALERT_job_r{q[0]}_j{q[1]}', f'failed {tries[q[2]]} times: {e}')
            close()
            put(C.HOME / 'monitor/status.json', {'time': time.strftime('%F %T'), 'pid': os.getpid(), 'batch': b, 'up_to': budget,
                'driven': len(driven), 'to_drive': len(queue), 'waiting_searches': sorted(todo), 'failures': tries,
                'evaluations': {str(r): C.n_evals(r) for r in C.REPEATS}})
            if STOP.exists():
                for f in list(live):
                    if f.cancel():
                        live.pop(f)
            for q in list(live.values()):                    # a hung simulator process of this runner: end it, the job is tried again
                if q[2] in started and q[2] not in driven and time.time() - started[q[2]] > HANG_S:
                    pid = subprocess.run(['pgrep', '-f', str(job_dir(*q[:3]))], capture_output=True, text=True).stdout.split()
                    say(f'job r{q[0]} j{q[1]} running for more than an hour, ending its simulator {pid}')
                    for x in pid:
                        os.kill(int(x), 15)
                    started[q[2]] = time.time()
    if STOP.exists():
        say('STOP file: stopped between jobs')
        sys.exit(0)
    for r in todo:                                           # a job that failed three times blocks only its own search
        blocked.add(r)
        event(f'ALERT_blocked_r{r}', f'r{r} cannot finish the batch that ends at {budget}')
    analyse(budget)
    event(f'complete_{budget}', f'{sum(C.n_evals(r) >= budget for r in C.REPEATS)} of 10 searches have {budget} evaluations')


def analyse(budget):
    p = subprocess.run([sys.executable, '-B', str(C.SCRIPTS / 'fc_analyse.py'), str(budget)], capture_output=True, text=True, cwd=C.ROOT)
    say(f'analysis at {budget}: exit {p.returncode} {p.stderr.strip()[-300:]}')


def main():
    lock = open(C.HOME / 'monitor/campaign.lock', 'a+')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit('a runner is already at work')
    bad = F.changed()
    if bad:
        event('ALERT_files_changed', f'not started, frozen files differ: {bad}')
        raise SystemExit(1)
    for pid in own_evaluators():                             # left over from a runner that died; their jobs run again below
        say(f'ending leftover simulator process {pid}')
        os.kill(pid, 15)
    (C.HOME / 'monitor/runner.pid').write_text(str(os.getpid()))
    say(f'=== runner start, pid {os.getpid()}')
    blocked = set()
    for budget in BUDGETS:
        wave(budget, blocked)
    if not blocked:
        event('all_48', 'all ten searches are complete')
    say('=== runner end')


if __name__ == '__main__':
    try:
        main()
    except SystemExit:
        raise
    except BaseException as e:
        say('RUNNER ERROR ' + traceback.format_exc())
        event(f"ALERT_runner_{time.strftime('%d%H%M%S')}", repr(e))
        raise
