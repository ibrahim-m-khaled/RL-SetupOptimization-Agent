"""fc_replay.py 0 1 2 ...: replay the original searches from their saved labels and compare every number (no driving)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import fc_core as C                                                   # noqa: E402
ctx = C.context()
for r in map(int, sys.argv[1:]):
    v = C.replay_original(r, ctx)
    (C.HOME / 'verify' / f'replay_r{r}.json').write_text(json.dumps(v, indent=1))
    bad = [k for k, x in v.items() if x is False]
    print(f"replay r{r}: {v['verdict']} {bad or ''} {v['seconds']} s", flush=True)
