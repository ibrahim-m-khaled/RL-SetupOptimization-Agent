"""IQP min-curvature lines on 'Monza_AC' (Jad's AC-derived Monza, rlsetup/tracks.py) for R6b on Jad's rules (Ibrahim, 9 Dec 2026).

Same construction as R6b's Monza line (scripts/sha_line_setup.py min_curv_line, iterate=True: tph.iqp_handler as TUM's 'mincurv_iqp'),
on the custom track's centre line. Width allowance: R6b's line was w3.0 for the 2.0 m wide body footprint (0.5 m allowance past the body
on each side); with Jad's wheel rule (OFFTRACK_WHEELS_JAD, 1.6 m wide) the same allowance is w2.6. Reports, per width: footprint fit and
min clearance (Jad's wheel rectangle and the car's body), and the QSS lap on the line (v2 car, AC default setup).

    PYTHONPATH=<ocd_first_lap-f1>:. .venv/bin/python scripts/monza_ac_line.py [--widths 2.6 2.2 3.0] [--write 2.6]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
OUT = ROOT / 'docs/results/monza_ac_line'


def min_curv_line(w_veh, track):
    import trajectory_planning_helpers as tph
    from ocd_lap.track import PLANNING, closed_path
    center = track.center_raw.copy()
    cx, cy, A, normals = tph.calc_splines.calc_splines(track.center[:, 1:])
    n = len(center)
    lengths = tph.calc_spline_lengths.calc_spline_lengths(coeffs_x=cx, coeffs_y=cy)
    psi, kappa, dkappa = tph.calc_head_curv_an.calc_head_curv_an(coeffs_x=cx, coeffs_y=cy, ind_spls=np.arange(n), t_spls=np.zeros(n),
                                                                 calc_dcurv=True)
    alpha, ref, normals = tph.iqp_handler.iqp_handler(
        reftrack=center.copy(), normvectors=normals, A=A, spline_len=lengths, psi=psi, kappa=kappa, dkappa=dkappa,
        kappa_bound=PLANNING['kappa_bound'], w_veh=w_veh, print_debug=False, plot_debug=False, stepsize_interp=3., iters_min=3,
        curv_error_allowed=.01)[:3]
    xy = tph.create_raceline.create_raceline(ref[:, :2], normals, alpha, stepsize_interp=PLANNING['spacing_m'])[0]
    return closed_path(xy)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--widths', type=float, nargs='+', default=[2.6, 2.2, 3.0])
    ap.add_argument('--write', type=float, default=None, help='write line_iqp_w<W>.csv for this width')
    a = ap.parse_args()
    import rlsetup.driving                                   # registers the AC car and Monza_AC
    from ocd_lap import cars
    from ocd_lap.track import Track
    from rlsetup.ac.knobs import ACSetup
    from rlsetup.ac.qss import lap_time
    from rlsetup.driving.config import OFFTRACK_WHEELS_JAD
    from sha_line_setup import footprint_check
    track = Track('Monza_AC')
    body = cars.get('ac_sf70h').footprint
    res = {}
    for w in a.widths:
        line = min_curv_line(w, track)
        fw = footprint_check(line, track, OFFTRACK_WHEELS_JAD)
        fb = footprint_check(line, track, body)
        q = lap_time(ACSetup(), track, path=line)['lap_time_s']
        res[f'iqp_w{w:g}'] = dict(length_m=float(line[-1, 0]), qss_default_s=q, wheels_fit=fw['fit_fraction'],
                                  wheels_min_clearance_m=fw['min_clearance_m'], body_fit=fb['fit_fraction'], body_min_clearance_m=fb['min_clearance_m'])
        print(f"w{w:g}: length {line[-1, 0]:.1f} m, QSS {q:.3f} s, wheels fit {fw['fit_fraction']:.3f} (min clearance {fw['min_clearance_m']:+.2f} m), "
              f"body fit {fb['fit_fraction']:.3f} ({fb['min_clearance_m']:+.2f} m)", flush=True)
        if a.write is not None and abs(w - a.write) < 1e-9:
            OUT.mkdir(parents=True, exist_ok=True)
            np.savetxt(OUT / f'line_iqp_w{w:g}.csv', line[:-1, 1:], delimiter=',', header='x_m,y_m', fmt='%.6f')
    q_path = lap_time(ACSetup(), track)['lap_time_s']
    res['safe (Track.path)'] = dict(length_m=float(track.length), qss_default_s=q_path)
    print(f'Track.path: QSS {q_path:.3f} s')
    (OUT / 'lines.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
