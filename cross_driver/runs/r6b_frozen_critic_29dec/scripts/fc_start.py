"""fc_start.py 0 1 ...: V4_FROZEN_CRITIC up to evaluation 16 from the original labels, then the equivalence checks (no driving)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import fc_core as C                                                   # noqa: E402
ctx = C.context()
for r in map(int, sys.argv[1:]):
    v = C.start_frozen(r, ctx)
    (C.HOME / 'verify' / f'equiv_r{r}.json').write_text(json.dumps(v, indent=1))
    bad = [k for k, x in v.items() if x is False]
    print(f"r{r}: {v['verdict']} {bad or ''} pool {v['pool']}, next 8 shared with the original {v['next_picks_shared_with_original']}, "
          f"critic {v['critic_sha256'][:12]}, {v['seconds']} s", flush=True)
