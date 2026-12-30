"""A track's road shape for car v3 (Monza by default; Barcelona: request 006 with --sources, --bundle, --frame), from the game's own packets (no game change): elevation, grade, vertical curvature and bank per metre of
the course's centre-line station.

  elevation  z_road = world_position_z - cgHeight of every packet (AC Gym's world_position_z is the height; cgHeight the CoG above the
             road), median per 1 m station, gaps interpolated, smoothed with a 21 m moving average (closed lap); grade = dz/ds,
             vertical curvature = d2z/ds2 of that
  bank       roll (world, left side down +) minus the body's roll on its suspension: ((travel_L - travel_R) + (load_L - load_R) / k_tyre)
             / track width, front and rear averaged (SuspensionTravel and tyres_load, k_tyre = AC's tyre rate at 25.64 psi, track 1.66 /
             1.55 m). The sign of the body term is the one that makes request 004's ladders (the same corners at 8 speeds) agree: spread
             0.5-2.7 mrad against 1.8-4.7 with the other sign. Median per 1 m station, gaps interpolated, 11 m moving average.
Sources: request 003 (the two laps and the probe runs), request 004 (corner ladders, probe runs) and request 005 (two survey laps, corner ladders), every packet that carries the keys.
Stations: the packet's position in the OCD frame (runs/ac/pc/align/frame.json) matched to the bundle's centre line.
Output: an .npz with s_m, z_m, grade, zpp_1pm, bank_rad, coverage (packets per station), the centre line xy (OCD frame) for the station
lookup, and a provenance string.

    PYTHONPATH=.:external/style-rl:external/RL-SetupOptimization-Agent OCD_FIRST_LAP_DIR=... python scripts/build_road_v3.py \
        --out configs/road_monza_v3.npz
"""
import argparse
import glob
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dcsrl.paths import configure  # noqa: E402

configure()
from dcsrl.ac.frame import Frame  # noqa: E402
from dcsrl.ac.runtime import Bundle  # noqa: E402

TF, TR = 1.66, 1.55
KF, KR = 304568.0 + 8.64 * 10102.0, 371998.0 + 8.64 * 12809.0
SOURCES = ('runs/ac/requests/003_ride_height_tyre_radius/laps/*/standard_try1_packets.jsonl.gz',
           'runs/ac/requests/003_ride_height_tyre_radius/probe/*_v35.json',
           'runs/ac/requests/004_cornering_ride_height/probe/*_v*.json',
           'runs/ac/requests/005_road_corners_aero_heights/survey/*.jsonl.gz',
           'runs/ac/requests/005_road_corners_aero_heights/probe/*_v*.json')


def packets(path):
    if path.endswith('.jsonl.gz'):
        for line in gzip.open(path, 'rt'):
            yield json.loads(line)
    else:
        yield from json.load(open(path)).get('trace', [])


def body_roll(r):
    tr, L = r['SuspensionTravel'], r['tyres_load']
    f = ((tr[0] - tr[1]) + (L[0] - L[1]) / KF) / TF
    b = ((tr[2] - tr[3]) + (L[2] - L[3]) / KR) / TR
    return 0.5 * (f + b)


def smooth_closed(x, n):
    k = np.ones(n) / n
    pad = np.r_[x[-n:], x, x[:n]]
    return np.convolve(pad, k, mode='same')[n:-n]


def fill_closed(s, v, L):
    ok = np.isfinite(v)
    return np.interp(s, np.r_[s[ok] - L, s[ok], s[ok] + L], np.r_[v[ok], v[ok], v[ok]])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--sources', nargs='+', default=list(SOURCES), help='glob patterns of packet files (default: Monza, requests 003-005)')
    ap.add_argument('--bundle', default='runs/ac/bundles/attacker_v2/bundle')
    ap.add_argument('--frame', default='runs/ac/pc/align/frame.json')
    a = ap.parse_args()
    c = Bundle(a.bundle).course
    fr = Frame.load(a.frame)
    n = int(round(c.L))
    zs = [[] for _ in range(n)]
    bs = [[] for _ in range(n)]
    files = sorted(f for pat in a.sources for f in glob.glob(str(ROOT / pat)))
    used = 0
    for f in files:
        for r in packets(f):
            if r.get('world_position_x') is None or r.get('roll') is None or not r.get('SuspensionTravel') or not r.get('tyres_load'):
                continue
            if (r.get('numberOfTyresOut') or 0) >= 1 or (r.get('speed') or 0.0) < 5.0:
                continue
            xy = fr.to_ocd([float(r['world_position_x']), float(r['world_position_y'])])
            q = c.match_centre(float(xy[0]), float(xy[1]))
            i = int(q['progress_m']) % n
            if r.get('cgHeight') is not None:
                zs[i].append(float(r['world_position_z']) - float(r['cgHeight']))
            bs[i].append(float(r['roll']) - body_roll(r))
            used += 1
    s = np.arange(n, dtype=float)
    cov = np.array([len(b) for b in bs])
    z = fill_closed(s, np.array([np.median(v) if v else np.nan for v in zs]), float(n))
    bank = fill_closed(s, np.array([np.median(v) if v else np.nan for v in bs]), float(n))
    z = smooth_closed(z, 21)
    bank = smooth_closed(bank, 11)
    grade = np.gradient(z, 1.0)
    zpp = smooth_closed(np.gradient(grade, 1.0), 5)
    xy = np.array([c.center_xy[int(round(v / c.ds)) % len(c.center_xy)] for v in s]) if hasattr(c, 'center_xy') else None
    prov = (f'scripts/build_road_v3.py: {used} game packets from {len(files)} files ({", ".join(a.sources)}; course {a.bundle}, frame {a.frame}); stations with data '
            f'{(cov > 0).mean() * 100:.1f} %; z smoothed 21 m, bank 11 m, zpp 5 m more')
    np.savez(a.out, s_m=s, z_m=z, grade=grade, zpp_1pm=zpp, bank_rad=bank, coverage=cov, centre_xy=xy, provenance=np.array(prov))
    print(prov)
    print(f'elevation {z.min():.2f} .. {z.max():.2f} m, grade {grade.min() * 100:+.2f} .. {grade.max() * 100:+.2f} %, '
          f'vertical curvature {zpp.min():+.4f} .. {zpp.max():+.4f} 1/m, bank {np.degrees(bank.min()):+.2f} .. {np.degrees(bank.max()):+.2f} deg')


if __name__ == '__main__':
    main()
