"""Install the knob backend in style-rl's subprocess workers.

style-rl runs n_envs > 1 in SubprocVecEnv workers (spawn on Windows). A worker is a fresh interpreter: it does not run
scripts/style_drive.py, so `dcsrl.backend.install()` is not called there and `make_backend('ocdlap:ac_sf70h_knobs')` would fail.
The fix: a .pth file in this repo's .venv (written by scripts/bootstrap.py) runs `run()` at every interpreter start; it does
nothing unless DCSRL_INSTALL=1, which style_drive.py sets for its own process and so for every worker it spawns. The setup
(STYLE_AC_SETUP) and the AC car config (RLSETUP_AC_CONFIG) reach the workers the same way, as environment variables.
"""
import os
import sys

PTH_NAME = 'dcsrl_autoinstall.pth'


def pth_line(root):
    """The one line of the .pth file (a .pth line that starts with `import` is executed at interpreter start)."""
    return (f"import os, sys; os.environ.get('DCSRL_INSTALL') == '1' and (sys.path.insert(0, {str(root)!r}) "
            f"or __import__('dcsrl.autoinstall', fromlist=['run']).run())")


def run():
    try:
        # A .pth runs while `site` is still processing the venv's own site-packages; with --system-site-packages the base
        # environment's (numpy, torch, ...) comes after it. Add it now so the install can import them.
        import site
        import sysconfig
        base = sysconfig.get_paths(vars={'base': sys.base_prefix, 'platbase': sys.base_prefix})['purelib']
        if base not in sys.path:
            site.addsitedir(base)
        from dcsrl import backend
        backend.install()
    except Exception as e:                                  # noqa: BLE001  a worker that cannot install must say why, not die silently
        print(f'[dcsrl.autoinstall] knob backend NOT installed in pid {os.getpid()}: {e!r}', file=sys.stderr, flush=True)
        raise


def write_pth(root):
    """Write the .pth into THIS interpreter's own site-packages (sysconfig purelib: the repo's .venv, never the base environment a
    --system-site-packages venv also sees); returns its path. Refuses to write outside a venv."""
    import sysconfig
    if sys.prefix == sys.base_prefix:
        raise RuntimeError('run bootstrap with the repo .venv python: the worker hook is only written into a venv')
    target = os.path.join(sysconfig.get_paths()['purelib'], PTH_NAME)
    with open(target, 'w') as f:
        f.write(pth_line(root) + '\n')
    return target
