"""fc_figure.py K: the two report figures from the saved search records (report only, changes no result).
fig_convergence: (a) mean best-so-far gain, transfer methods; (b) the same for the baselines; (c) frozen minus original V4 per matched repeat.
fig_critic: per batch, what the ranking critic predicted and what the drives gave (drivability; gain on valid setups)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import matplotlib                                                     # noqa: E402
matplotlib.use('Agg')
import numpy as np                                                    # noqa: E402
from matplotlib import pyplot as plt                                  # noqa: E402
import fc_analyse as A                                                # noqa: E402

C, K = A.C, int(sys.argv[1]) if len(sys.argv) > 1 else 48
OUT = C.HOME / 'report'
INK, GRID = '#162a3e', '#d5dde2'
STY = {A.V4: ('RL (critic refitted)', '#155a9b', '-', 'o'), A.FC: ('RL, frozen critic', '#b04ae0', '-', 's'), 'TuRBO-T': ('TuRBO-T', '#b5430a', '--', 'D'),
       'RL without transfer': ('RL without transfer', '#7a7f87', ':', 'v'), 'TuRBO': ('TuRBO', '#b88700', '-.', 's'), 'CMA-ES': ('CMA-ES', '#00875f', ':', '^')}
plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 8, 'axes.linewidth': .55, 'axes.edgecolor': INK, 'xtick.color': INK,
                     'ytick.color': INK, 'text.color': INK, 'axes.labelcolor': INK, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})


def curves():
    out = {}
    for a, f in A.ARMS.items():
        L = [A.labels(f(r)) for r in C.REPEATS if (f(r) / 'state.json').exists()]
        L = [x for x in L if len(x) >= K]
        if L:
            out[a] = np.array([[A.gain(x, k) for k in range(8, K + 1)] for x in L])
    return out


def convergence(cv):
    x = np.arange(8, K + 1)
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.5), gridspec_kw={'width_ratios': (1, 1, .82)})
    n_fc = len(cv[A.FC])
    for a, arms, title in ((ax[0], (A.V4, A.FC, 'TuRBO-T', 'RL without transfer'), '(a) Transfer from A–C to D'), (ax[1], (A.V4, A.FC, 'TuRBO', 'CMA-ES'), '(b) Baselines for D')):
        for m in arms:
            if m not in cv:
                continue
            nm, c, ls, mk = STY[m]
            if m in (A.V4, A.FC) and a is ax[0]:
                a.fill_between(x, *np.percentile(cv[m], [25, 75], axis=0), color=c, alpha=.12, linewidth=0, step='post')
            a.step(x, cv[m].mean(0), where='post', color=c, lw=1.4, ls=ls, marker=mk, ms=3.6, markevery=[i for i in (8, 16, 24, 32, 40) if i <= K - 8],
                   label=nm + (f' (n = {n_fc})' if m == A.FC and n_fc < 10 else ''), clip_on=False)
        a.axvline(16, color=INK, lw=.6, ls=':', zorder=0)
        a.set(xticks=range(8, K + 1, 8), xlim=(8, K + .5), ylim=(0, 234), yticks=range(0, 201, 50), xlabel='Evaluations (first eight shared)')
        a.set_title(title, loc='left', fontsize=8.2, pad=26)
        a.grid(axis='y', color=GRID, lw=.5)
        a.legend(loc='lower left', bbox_to_anchor=(-.03, 1.0), ncol=2, fontsize=6.9, columnspacing=.9, handletextpad=.4, borderaxespad=0, frameon=False, handlelength=2.1)
    ax[0].set_ylabel('Mean gain over the default (ms)')
    a, ks = ax[2], [k for k in (24, 32, 40, 48) if k <= K]
    a.axhline(0, color=INK, lw=.7)
    for i, k in enumerate(ks):
        q = A.paired(*({r: A.gain(A.labels(A.ARMS[m](r)), k) for r in C.REPEATS if (A.ARMS[m](r) / 'state.json').exists() and len(A.labels(A.ARMS[m](r))) >= k} for m in (A.FC, A.V4)))
        d = np.array(q['diffs'])
        a.plot(i - .16 + np.linspace(-.09, .09, len(d)), d, ls='', marker='o', ms=2.9, mfc='white', mec='#b04ae0', mew=.7, clip_on=False)
        a.errorbar(i + .16, q['mean'], yerr=[[q['mean'] - q['lo']], [q['hi'] - q['mean']]], color='#b04ae0', fmt='s', ms=4, capsize=2, elinewidth=1.2)
    a.set(xticks=range(len(ks)), xlim=(-.5, len(ks) - .5), xlabel='Evaluations', ylabel='Frozen minus refitted (ms)')
    a.set_xticklabels([str(k) for k in ks])
    a.grid(axis='y', color=GRID, lw=.5)
    a.set_title('(c) Matched repeats', loc='left', fontsize=8.2, pad=26)
    a.text(0, 1.02, 'Circles: repeats. Squares: mean, 95 % interval', transform=a.transAxes, fontsize=6.4, va='bottom')
    fig.subplots_adjust(left=.066, right=.985, top=.775, bottom=.155, wspace=.3)
    for e in ('pdf', 'png'):
        fig.savefig(OUT / f'fig_convergence_{K}.{e}', dpi=220)
    plt.close(fig)


def critic():
    m = json.loads((OUT / 'mechanism.json').read_text())
    bs = [b for b in range(2, 7) if 8 * b <= K]
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.15))
    for a, (pk, mk, title, yl) in zip(ax, (('p_pct', 'valid_pct', '(a) Drivable share of the picks', 'Share of picks (%)'), ('gain_pred_ms', 'gain_meas_ms', '(b) Gain of the drivable picks over the default', 'Mean gain (ms)'))):
        for arm, c, off, nm in (('V4', '#155a9b', -.07, 'RL (critic refitted)'), ('FC', '#b04ae0', .07, 'RL, frozen critic')):
            X = [b for b in bs if f'{arm}_b{b}' in m]
            pred = [m[f'{arm}_b{b}']['used'][pk] for b in X]
            meas = [m[f'{arm}_b{b}'][mk] if mk == 'valid_pct' else m[f'{arm}_b{b}']['used'][mk] for b in X]
            x = np.array(X) + off
            a.plot(x, pred, color=c, lw=1.1, ls='--', marker='o', ms=4, mfc='white', mew=.9, label=nm + ', predicted', clip_on=False)
            a.plot(x, meas, color=c, lw=1.4, marker='o', ms=4, label=nm + ', measured', clip_on=False)
        a.set_xticks(bs, [f'{8 * b - 7}–{8 * b}' for b in bs])
        a.set(xlabel='Trials', ylabel=yl)
        a.set_title(title, loc='left', fontsize=8.2, pad=6)
        a.grid(axis='y', color=GRID, lw=.5)
    ax[0].set_ylim(0, 104)
    for a in ax:
        a.set_xlim(1.75, max(bs) + .25)
    ax[1].axhline(0, color=INK, lw=.7)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(.5, -.01), columnspacing=1.4, handlelength=2.4)
    fig.subplots_adjust(left=.07, right=.985, top=.9, bottom=.3, wspace=.2)
    for e in ('pdf', 'png'):
        fig.savefig(OUT / f'fig_critic_{K}.{e}', dpi=220)
    plt.close(fig)


if __name__ == '__main__':
    convergence(curves())
    if (OUT / 'mechanism.json').exists():
        critic()
