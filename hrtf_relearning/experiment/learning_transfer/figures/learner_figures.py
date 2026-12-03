"""Learner vs non-learner figures for learning_transfer (paper + screening).

Two figures, both built from the repo's own curve code (group_learning), so the
numbers are exactly the ones the learner rule uses:

1. learner_curves.{png,svg}  -- 2 x 2: learners (top) / non-learners (bottom),
   elevation gain (left) / polar error (right). Individual post-training curves
   (day 1 = baseline A, last day = FINAL_DAY rule) plus group mean +- SEM.
2. learner_scatter.{png,svg} -- change in gain vs change in polar error, day-1
   baseline -> final day, one point per participant, the two thresholds drawn.

Who is shown: every participant whose 'learner' column in the block-order CSV is
'yes' or 'no' (finished participants). Who counts as a learner is decided by
group_learning.learner_change() -- the rule settled 2026-12-02 -- and any
disagreement with the CSV column is printed, so the CSV can be corrected.

Run from the repo root:  python -m hrtf_relearning.experiment.learning_transfer.figures.learner_figures
Figures go to ANALYSIS_RESULTS_DIR / 'learning_curves'.
"""
import csv

import numpy
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from hrtf_relearning.experiment.learning_transfer.figures import group_learning as gl
from hrtf_relearning.utils import paths

OUT_DIR = paths.ANALYSIS_RESULTS_DIR / 'learning_curves'
COLOURS = {True: '#1b6ca8', False: '#c94f2e'}          # learner / non-learner
LABELS = {True: 'Learners', False: 'Non-learners'}
PANELS = (('gain', 'Elevation gain', (0, 1.0)), ('polar', 'Polar error [°]', (0, 27)))
SHOW = False


def finished_participants(path=gl.BLOCK_ORDER_CSV):
    """Ids with learner == 'yes' or 'no' in the block-order CSV, in row order."""
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    return [r['subject'].strip() for r in rows if r.get('learner', '').strip() in ('yes', 'no')], \
        {r['subject'].strip(): r.get('learner', '').strip() for r in rows}


def collect():
    """{sid: {'series': subject_series, 'd_gain', 'd_polar', 'learner'}} for all finished ids."""
    ids, csv_label = finished_participants()
    data = {}
    for sid in ids:
        d_gain, d_polar, learner = gl.learner_change(sid)
        data[sid] = {'series': gl.subject_series(sid, tests='post'),
                     'd_gain': d_gain, 'd_polar': d_polar, 'learner': learner}
        if (csv_label[sid] == 'yes') != learner:
            print(f'  [!] {sid}: rule says {"learner" if learner else "non-learner"}, '
                  f'CSV says {csv_label[sid]!r} -- update the CSV')
    return data


def _style(fs=7):
    plt.rcParams.update({'font.size': fs, 'axes.spines.right': False, 'axes.spines.top': False,
                         'xtick.direction': 'in', 'ytick.direction': 'in', 'axes.linewidth': 0.7})


def curves_figure(data, show=SHOW):
    _style()
    fig, axes = plt.subplots(2, 2, figsize=(17 / 2.54, 13 / 2.54), dpi=264,
                             constrained_layout=True)
    max_day = int(max(d['series']['days'].max() for d in data.values()))
    for row, group in enumerate((True, False)):
        ids = [sid for sid, d in data.items() if d['learner'] == group]
        colour = COLOURS[group]
        for col, (name, label, ylim) in enumerate(PANELS):
            axis = axes[row, col]
            for sid in ids:
                s = data[sid]['series']
                axis.plot(s['days'], s[name], 'o-', color=colour, alpha=0.45, lw=0.8, ms=2)
            # ids at the line ends, nudged apart
            ends = sorted((data[s]['series'][name][-1], data[s]['series']['days'][-1], s)
                          for s in ids)
            last = -numpy.inf
            for y, x, sid in ends:
                y = max(y, last + (0.03 if name == 'gain' else 0.75))
                last = y
                axis.annotate(sid, (x, y), xytext=(4, 0), textcoords='offset points',
                              fontsize=5, color=colour, va='center')
            series = [data[s]['series'] for s in ids]
            days, means, sems, counts = gl.group_mean(series, name)
            ok = numpy.isfinite(means)
            axis.errorbar(days[ok], means[ok], yerr=sems[ok], fmt='o-', color='k', ms=3.5,
                          lw=1.6, capsize=1.8, zorder=5, label='mean ± SEM')
            for x, n in zip(days[ok], counts[ok]):
                axis.text(x, ylim[0] + 0.03 * (ylim[1] - ylim[0]), f'n={int(n)}',
                          ha='center', fontsize=5, color='0.4')
            axis.set_xticks(range(1, max_day + 1))
            axis.set_xlim(0.6, max_day + 0.7)
            axis.set_ylim(*ylim)
            axis.set_ylabel(label)
            axis.grid(axis='y', color='0.93', lw=0.5)
            if row == 1:
                axis.set_xlabel('Day')
            if col == 0:
                axis.set_title(f'{LABELS[group]} (n={len(ids)})', loc='left', fontsize=7.5,
                               color=colour, fontweight='bold')
    axes[0, 0].legend(frameon=False, fontsize=5.5, loc='upper left')
    fig.text(0.5, -0.02,
             'Day 1 = baseline A; days 2… = post-training tests; last day = '
             f"FINAL_DAY '{gl.FINAL_DAY}'. Learner: gain +{gl.LEARNER_THRESHOLD['gain']:.2f} "
             f"or polar error −{gl.LEARNER_THRESHOLD['polar']:.1f}°, the other measure not worse.",
             ha='center', fontsize=5.5, color='0.4')
    if show:
        plt.show()
    return fig


def scatter_figure(data, show=SHOW):
    _style()
    fig, axis = plt.subplots(figsize=(9 / 2.54, 8 / 2.54), dpi=264, constrained_layout=True)
    for sid, d in data.items():
        c = COLOURS[d['learner']]
        axis.plot(d['d_gain'], d['d_polar'], 'o', color=c, ms=4)
        axis.annotate(sid, (d['d_gain'], d['d_polar']), xytext=(3, 2),
                      textcoords='offset points', fontsize=5.3, color=c)
    axis.axhline(0, color='0.6', lw=0.6)
    axis.axvline(0, color='0.6', lw=0.6)
    axis.axvline(gl.LEARNER_THRESHOLD['gain'], color=COLOURS[True], lw=0.8, ls='--')
    axis.axhline(gl.LEARNER_THRESHOLD['polar'], color=COLOURS[True], lw=0.8, ls='--')
    axis.set_xlabel('Δ elevation gain (baseline → final day)')
    axis.set_ylabel('Δ polar error [°] (improvement ↑)')
    axis.legend(handles=[Line2D([], [], color=COLOURS[g], marker='o', ls='None', label=LABELS[g])
                         for g in (True, False)], frameon=False, fontsize=5.5, loc='lower right')
    if show:
        plt.show()
    return fig


if __name__ == '__main__':
    data = collect()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, fig in (('learner_curves', curves_figure(data)),
                      ('learner_scatter', scatter_figure(data))):
        for ext in ('png', 'svg'):
            fig.savefig(OUT_DIR / f'{name}.{ext}', bbox_inches='tight')
    print(f'\nlearners: {sorted(s for s, d in data.items() if d["learner"])}')
    print(f'saved to {OUT_DIR}')
