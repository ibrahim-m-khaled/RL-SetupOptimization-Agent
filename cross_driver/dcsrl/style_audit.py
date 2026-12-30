"""Collect Jad's full Lap 2 style report for each setup-job alternate start."""
import json


def audit_starts(evaluator, model, env, n_starts, seed):
    """Use the pinned evaluator's stations and seeds once, retaining unsuccessful starts."""
    reliability = {'of': 0, 'clean': 0, 'lap2_s': [], 'ends': []}
    starts = []
    for i, station in enumerate(evaluator.varied_starts(float(env.unwrapped.course.L), n_starts)):
        start_seed = int(seed) + 100 + i
        row = {'index': i, 'station_m': station, 'seed': start_seed}
        try:
            lap = evaluator.flying_lap(model, env, deterministic=True, seed=start_seed, start_s=station, trace=True)
        except RuntimeError as exc:
            starts.append({**row, 'clean': False, 'end': 'runtime_error', 'error': str(exc)})
            continue
        reliability['of'] += 1
        reliability['ends'].append(lap.termination)
        row.update(clean=lap.clean, end=lap.termination, lap2_s=lap.lap2_s)
        if lap.clean:
            reliability['clean'] += 1
            reliability['lap2_s'].append(lap.lap2_s)
            row['zone'] = evaluator.zone_report(lap, env)
        starts.append(row)
    return reliability, starts


def report_path(train_dir, step):
    return train_dir / f'style_starts_step_{step}.json'


def install():
    """Collect alternate-start traces inside the trainer's existing evaluations."""
    from style_rl.drive import evaluate, train

    class AuditedEvalCallback(train.EvalCallback):
        def evaluate(self, n):
            audits = {}

            def reliability(model, env, n_starts, seed=0):
                result, starts = audit_starts(evaluate, model, env, n_starts, seed)
                audits[env.unwrapped.course.name] = starts
                return result

            original = train.reliability
            train.reliability = reliability
            try:
                super().evaluate(n)
            finally:
                train.reliability = original
            path = report_path(self.run.out, n)
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(audits, indent=1))
            tmp.replace(path)

    train.EvalCallback = AuditedEvalCallback
