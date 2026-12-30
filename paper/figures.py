"""Draw Figs. 2-4 of the paper from the files in this repository.

    python paper/figures.py          # writes paper/figures/{driver_d,drivers_abc,ac_confirmation}.pdf

The values come from paper/reproduce.py, which runs first and must match the paper; the figures are drawn only if it does.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import numpy as np                                    # noqa: E402
from matplotlib import pyplot as plt                  # noqa: E402
from scipy.stats import t                             # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reproduce as R                                 # noqa: E402  (runs every check)

OUT = Path(__file__).resolve().parent / 'figures'
DRIVERS = ('attacker', 'real_a', 'wide')


def data():
    """The plotted values: Driver D gain curves (ms), Drivers A-C gains (s) and the AC confirmation laps (s)."""
    curves = {a: np.array([[R.gain_d(ev, k) for k in range(8, 49)] for ev in R.EV[a]]) for a in ('Agent', 'TuRBO-T', 'No transfer', 'TuRBO', 'CMA-ES')}
    v2 = {}
    for key, m in (('critic_ppo', 'Earlier agent'), ('TuRBO', 'TuRBO'), ('TuRBO-T', 'TuRBO-T'), ('local', 'Local policy')):
        for d in DRIVERS:
            v2[key, d] = {k: [g for dd, g in R.g2[m][k] if dd == d + '_v2'] for k in (48, 200)}
    v3 = {}
    sessions = lambda d: sorted({n.split('|')[1] for n in R.S2['runs'] if n.startswith(d + '_v3|')}, key=lambda s: int(s[1:]))   # noqa: E731
    for d in DRIVERS:
        for key in ('V4', 'TuRBO', 'CMA'):
            v3[key, d] = [R.S2['runs'][f'{d}_v3|{s}|{key}']['g48'] for s in sessions(d)]
        v3['TuRBO-T', d] = [R.tt[f'{d}_v3|{s}']['g48'] for s in sessions(d)]
    return curves, v2, v3, dict(R.fresh)


ink, grid, blue, orange, teal, grey, purple = '#162a3e', '#d5dde2', '#155a9b', '#b5430a', '#027365', '#5b5678', '#8B4986'
plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 8, 'axes.linewidth': .55, 'axes.edgecolor': ink,
                     'xtick.color': ink, 'ytick.color': ink, 'text.color': ink, 'axes.labelcolor': ink, 'pdf.fonttype': 42,
                     'xtick.major.width': .6, 'ytick.major.width': .6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'axes.titlesize': 8,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.axisbelow': True, 'axes.labelpad': 2, 'legend.frameon': False})


def driver_d(curves):
    """Fig. 2: mean gain for Driver D over ten runs; bands are interquartile ranges."""
    fig, axs = plt.subplots(1, 2, sharey=True, figsize=(3.48, 1.83))
    x = np.arange(8, 49)
    styles = {'Agent': ('Agent', blue, '-', 'o'), 'TuRBO-T': ('TuRBO-T', orange, '--', 'D'), 'No transfer': ('No transfer', '#73757c', ':', 'v'),
              'TuRBO': ('TuRBO', grey, '--', 's'), 'CMA-ES': ('CMA-ES', teal, ':', '^')}
    for a, title, methods in zip(axs, ['(a) Transfer from A–C to D', '(b) Baselines for D'],
                                 [('Agent', 'TuRBO-T', 'No transfer'), ('Agent', 'TuRBO', 'CMA-ES')]):
        a.set_title(title, fontsize=8.3, pad=22)
        a.axvline(16, color=ink, lw=.6, ls=':', zorder=0)
        for k, method in enumerate(methods):
            label, c, ls, mark = styles[method]
            v = curves[method]
            if method in ('Agent', 'TuRBO-T'):
                a.fill_between(x, *np.percentile(v, [25, 75], axis=0), color=c, alpha=.14, linewidth=0, step='post')
            a.step(x, v.mean(0), where='post', color=c, lw=1.15, ls=ls, label=label, marker=mark, ms=3.1, markevery=[8, 16, 24, 32, 40],
                   clip_on=False, zorder=5 - k)
        a.set(xticks=range(8, 49, 8), xlim=(8, 48.6), ylim=(0, 234), yticks=range(0, 221, 50))
        a.tick_params(labelsize=7.3, pad=1.4)
        a.grid(axis='y', color=grid, lw=.45)
        handles, labels = a.get_legend_handles_labels()
        for j, part in enumerate([slice(0, 2), slice(2, 3)]):
            leg = a.legend(handles[part], labels[part], loc='lower center', bbox_to_anchor=(.5, 1.135 - j * .12), ncol=2, fontsize=7.3,
                           columnspacing=.85, handlelength=1.65, handletextpad=.38, borderaxespad=0, borderpad=0)
            if j == 0:
                a.add_artist(leg)
    axs[0].set_ylabel('Mean gain (ms)', fontsize=8)
    fig.text(.55, .017, 'Evaluations including eight shared setups', ha='center', va='bottom', fontsize=8)
    fig.subplots_adjust(left=.137, right=.97, top=.747, bottom=.18, wspace=.14)
    return fig


def drivers_abc(v2, v3):
    """Fig. 3: (a, b) original car from default, three searches per method and driver; (c) revised car, five sessions per driver."""
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 1.75))
    titles = ['(a) From default, 48 trials', '(b) From default, 200 trials', '(c) From the best optimized setup']
    methods = [('critic_ppo', blue, 'o'), ('TuRBO', grey, 's'), ('TuRBO-T', orange, 'D'), ('CMA', teal, '^'), ('local', purple, 'v')]
    for n, (a, budget, title) in enumerate(zip(axs, [48, 200, 48], titles)):
        a.set_title(title, loc='left', pad=4, fontsize=7.7 if n == 2 else 8)
        a.grid(axis='y', lw=.5, color=grid)
        for j, (key, c, mark) in enumerate(methods):
            if (n < 2 and key == 'CMA') or (n == 2 and key == 'local'):
                continue
            j = 3 if key == 'local' else j
            v = [v3['V4' if key == 'critic_ppo' else key, d] if n == 2 else v2[key, d][budget] for d in DRIVERS]
            for i, vals in enumerate(v):
                x = i + .185 * (j - 1.5)
                a.plot(x + np.linspace(-.049, .049, len(vals)), vals, ls='', marker=mark, ms=2.9, mfc='white', mec=c, mew=.68, clip_on=False, zorder=3)
                a.plot([x - .078, x + .078], [np.mean(vals)] * 2, color=c, lw=1.9, solid_capstyle='butt', zorder=4)
        a.set_xticks([0, 1, 2], ['Driver A', 'Driver B', 'Driver C'])
        a.tick_params(axis='x', length=0)
        a.set_xlim(-.51, 2.51)
        a.set_ylim((-.024, 1.43) if n < 2 else (-.007, .43))
        a.set_yticks([0, .4, .8, 1.2] if n < 2 else [0, .1, .2, .3, .4])
    axs[0].set_ylabel('Gain (s)')
    axs[2].set_ylabel('Additional gain (s)', labelpad=1.5)
    fig.legend([plt.Line2D([], [], color=c, marker=m, ms=4, mfc='white', mew=.82, lw=1.6) for c, m in [(blue, 'o'), (grey, 's'), (orange, 'D'), (purple, 'v'), (teal, '^')]],
               ['Agent (earlier version in a and b)', 'TuRBO', 'TuRBO-T', 'Local policy (a, b)', 'CMA-ES (c)'], loc='lower center', bbox_to_anchor=(.5, -.025),
               ncol=5, handletextpad=.42, columnspacing=1.25, handlelength=1.75)
    fig.subplots_adjust(left=.069, right=.988, top=.86, bottom=.295, wspace=.36)
    return fig


def ac_confirmation(laps):
    """Fig. 4: paired lap-time gains in the fresh AC confirmation (drives 271-273), with paired 95 % t-intervals."""
    fig, a = plt.subplots(figsize=(3.48, 1.55))
    a.axvline(0, color=ink, lw=.75)
    a.grid(axis='x', color=grid, lw=.53)
    for y, (ref, method, c, mark) in enumerate([('B', 'R', teal, 's'), ('default', 'B', orange, 'D'), ('default', 'R', blue, 'o')]):
        dif = np.array(sorted((laps[ref][k] - laps[method][k]) * 1e3 for k in laps[ref].keys() & laps[method].keys()))
        m = dif.mean()
        h = t.ppf(.975, len(dif) - 1) * dif.std(ddof=1) / np.sqrt(len(dif))
        a.plot(dif, y + .17 + np.linspace(-.06, .06, len(dif)), mark, ms=2.8, mfc='white', mec=c, mew=.62)
        a.errorbar(m, y - .11, xerr=h, color=c, fmt=mark, ms=4.4, capsize=2, elinewidth=1.25)
    a.set_yticks([0, 1, 2], ['Agent vs. TuRBO-T', 'TuRBO-T vs. default', 'Agent vs. default'])
    a.spines['left'].set_visible(False)
    a.tick_params(axis='y', length=0)
    a.set(xlim=(-460, 1090), ylim=(-.45, 2.57), xlabel='Paired lap-time gain (ms)', xticks=[-400, 0, 400, 800])
    fig.subplots_adjust(left=.324, right=.99, bottom=.265, top=.99)
    return fig


if __name__ == '__main__':
    if R.report():
        sys.exit('reproduce.py found numbers that differ from the paper; figures not drawn')
    curves, v2, v3, laps = data()
    OUT.mkdir(exist_ok=True)
    for name, fig in (('driver_d', driver_d(curves)), ('drivers_abc', drivers_abc(v2, v3)), ('ac_confirmation', ac_confirmation(laps))):
        fig.savefig(OUT / f'{name}.pdf')
        plt.close(fig)
        print('wrote', OUT / f'{name}.pdf')
