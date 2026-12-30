"""Paired AC time gain of a setup vs the driver's AC default (Ibrahim's rule, 19 Dec 2026): on the starts that are clean in both drives,
lap-2 time of the setup minus lap-2 time of the default, start by start. Compared with the OCD gain (own_label_s minus the bundle's OCD
default label): the transfer counts when the AC gain has the same sign as the OCD gain. Clean-start counts are reported, not judged.

    python scripts/ac_paired.py [--out runs/ac/ac_paired.json]
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRIVE = ROOT / 'runs/ac/pc/drive'
MANIFESTS = sorted((ROOT / 'runs/ac/pc').glob('setups*/manifest.json'))


def per_start(label):
    d = json.loads(Path(label).read_text())
    out = {'standard': d['det_lap2_s'] if d.get('det_clean') else None}
    for s in d.get('starts', []):
        out[f"alt{s['index']}"] = s.get('lap2_s') if s.get('clean') else None
    return d, out


def own_labels():
    lab = {}
    for m in MANIFESTS:
        for f in json.loads(m.read_text()).get('files', []):
            if f.get('own_label_s') is not None:
                lab[f['setup_id']] = f['own_label_s']
    return lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--drivers', nargs='+', default=['real_a_v3', 'attacker_v3', 'wide_v3'])
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    lab = own_labels()
    rows = []
    for drv in a.drivers:
        dd = DRIVE / drv / 'dcsrl_00_default' / 'label.json'
        if not dd.exists():
            continue
        dj, dps = per_start(dd)
        # OCD default on the machine the searches ran on (search sigma.json): Real A and Wide searched on the PC, Attacker on the Mac.
        # (Until 20 Dec this used the AC bundle's label job, a Mac lap, which mixed machines for Real A / Wide: up to 0.1 s.)
        ocd_def = json.loads((ROOT / 'runs/search' / drv / 'ac_sf70h_v3/jad-v2-accept/sigma.json').read_text())['mean_s']
        for sd in sorted((DRIVE / drv).iterdir()):
            sid = sd.name
            if sid == 'dcsrl_00_default' or sid not in lab and sid.removesuffix('_mapped') not in lab or not (sd / 'label.json').exists():
                continue
            sj, sps = per_start(sd / 'label.json')
            pairs = {k: sps[k] - dps[k] for k in sps if sps[k] is not None and dps.get(k) is not None}
            own = lab.get(sid, lab.get(sid.removesuffix('_mapped')))
            g = sum(pairs.values()) / len(pairs) if pairs else None
            r = {'driver': drv, 'setup_id': sid, 'mapped': sid.endswith('_mapped'), 'clean': sum(v is not None for v in sps.values()),
                 'starts': len(sps), 'default_clean': sum(v is not None for v in dps.values()), 'ac_label_s': sj.get('label_s'),
                 'ac_default_label_s': dj.get('label_s'), 'pairs': len(pairs), 'ac_gain_s': g,
                 'faster_on': sum(v < 0 for v in pairs.values()), 'per_start_s': pairs, 'ocd_gain_s': own - ocd_def,
                 'same_sign': None if g is None else (g < 0) == (own - ocd_def < 0)}
            rows.append(r)
            gs = 'n/a' if g is None else f'{g:+.3f}'
            print(f"{drv:12s} {sid[:58]:58s} clean {r['clean']}/{r['starts']}  pairs {r['pairs']}  AC {gs:>7s}  faster {r['faster_on']}/{r['pairs']}"
                  f"  OCD {r['ocd_gain_s']:+.3f}  same sign {r['same_sign']}")
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    main()
