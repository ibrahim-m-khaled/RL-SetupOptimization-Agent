"""Keep the current trainer's seed, replay capacity and update count on a fresh SAC start."""
import json
from functools import wraps
from os import PathLike
from pathlib import Path


def record_effective(model, cfg):
    n_envs = model.n_envs
    capacity = model.replay_buffer.buffer_size * n_envs
    effective = dict(seed=model.seed, buffer_size=model.buffer_size, replay_capacity=capacity,
                     gradient_steps=model.gradient_steps, n_envs=n_envs)
    expected = dict(seed=cfg.seed, buffer_size=cfg.buffer_size,
                    replay_capacity=max(cfg.buffer_size // cfg.n_envs, 1) * cfg.n_envs,
                    gradient_steps=cfg.gradient_steps, n_envs=cfg.n_envs)
    if effective != expected:
        raise RuntimeError(f'Warm-start settings differ from the trainer config. Expected {expected}, loaded {effective}.')
    path = Path(cfg.out) / 'warm_start_effective.json'
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(effective, indent=2) + '\n')
    tmp.replace(path)
    print(f'[style_drive] Effective warm-start settings {json.dumps(effective)}', flush=True)


def with_training_settings(run, agent):
    """Wrap the upstream run after it has parsed all command-line and preset values."""
    @wraps(run)
    def wrapped(cfg, resume=False, log=print):
        if not cfg.init_from or (resume and (Path(cfg.out) / 'checkpoints' / 'last.zip').exists()):
            return run(cfg, resume=resume, log=log)

        checkpoint = Path(cfg.init_from).resolve()
        model_class = agent.StagedSAC
        original_descriptor = vars(model_class).get('load')
        original_load = model_class.load
        original_widened = agent.load_widened

        def load(cls, path, env=None, **kwargs):
            if not isinstance(path, (str, PathLike)) or Path(path).resolve() != checkpoint:
                return original_load(path, env=env, **kwargs)
            if env is None:
                # Widening loads an archival model only to copy weights into the existing target.
                kwargs.update(seed=cfg.seed, buffer_size=1)
                return original_load(path, **kwargs)
            kwargs.update(seed=cfg.seed, buffer_size=cfg.buffer_size, gradient_steps=cfg.gradient_steps)
            model = original_load(path, env=env, **kwargs)
            record_effective(model, cfg)
            return model

        def load_widened(path, model, **kwargs):
            model = original_widened(path, model, **kwargs)
            if Path(path).resolve() == checkpoint:
                model.set_random_seed(cfg.seed)
                record_effective(model, cfg)
            return model

        model_class.load = classmethod(load)
        agent.load_widened = load_widened
        try:
            return run(cfg, resume=resume, log=log)
        finally:
            agent.load_widened = original_widened
            if original_descriptor is None:
                del model_class.load
            else:
                model_class.load = original_descriptor

    return wrapped


def install():
    from style_rl.drive import train
    train.run = with_training_settings(train.run, train.ag)
