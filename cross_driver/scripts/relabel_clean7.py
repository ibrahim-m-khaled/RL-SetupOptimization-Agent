"""Build a driver's style-free relabel table on its own machine (dcsrl.relabel) and the clean7 run folder's sigma.json.

    python scripts/relabel_clean7.py --driver attacker_v3 --machine mac        (Mac)
    python scripts/relabel_clean7.py --driver real_a_v3 --machine pc           (PC; same for wide_v3)

Writes runs/v3/relabel_clean7/<driver>.json (commit it with git add -f so the other machine can read it) and
runs/search/<driver>/<car>/clean7-v1/sigma.json: the history folder's sigma.json with mean_s = the style-free default label
(sigma_seed_s, driver identity and device unchanged; TuRBO reads it). Nothing in the history folder is written.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dcsrl.paths import RUNS, configure  # noqa: E402

configure()
from dcsrl import jobs, relabel  # noqa: E402
from dcsrl import backend as sdb  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--driver', required=True, choices=sorted(relabel.MACHINE_OF))
    ap.add_argument('--machine', required=True, choices=('mac', 'pc'))
    a = ap.parse_args()
    t = relabel.build(a.driver, a.machine)
    relabel.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    out = relabel.TABLE_DIR / f'{a.driver}.json'
    out.write_text(json.dumps(t, indent=0, sort_keys=True))
    print(f"{a.driver}: {t['n_results_scanned']} results scanned, {t['n_setups']} setups, categories {t['categories']}, "
          f"other identities {t['n_other_identity']}, determinism conflicts {t['n_conflicts']}; "
          f"default style-free {t['default_s']:.4f} (Jad rule {t['default_s_jad']:.4f}) -> {out}")
    src = relabel.history_root(a.driver) / 'sigma.json'
    dst = RUNS / 'search' / a.driver / sdb.car_preset_name() / jobs.CLEAN7_PROTOCOL / 'sigma.json'
    sig = json.loads(src.read_text())
    sig.update(mean_s=t['default_s'], mean_s_jad=sig['mean_s'], label_rule='clean7', derived_from=str(src.relative_to(RUNS)))
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and json.loads(dst.read_text()).get('mean_s') != t['default_s']:
        raise SystemExit(f'{dst} exists with a different default label; not overwritten')
    dst.write_text(json.dumps(sig, indent=1))
    print(f'{dst}: mean_s {sig["mean_s"]:.4f}')


if __name__ == '__main__':
    main()
