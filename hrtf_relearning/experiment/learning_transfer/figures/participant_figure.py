"""
participant_figure.py — one participant's learning curve and 2x2 transfer,
drawn in colour against the completed reference group (learning_figures.SUBJECT_IDS).

  top row     learning curve, elevation gain | polar error. Filled = post-training
              test (day 1 = baseline A of the 2x2, final day = best post-training
              test, as in learning_figures); open = next-morning pre-training test.
              Where the 2x2 ran at the start of the first training day (new
              schedule, ME/DG on), baseline A is also drawn as day 2's pre-test.
              'ear' = free field own ears, 'own' = own HRTF through AR.
  bottom row  2x2 cells, day 1 (left) vs final battery (right), same metrics.
              The participant's change per cell (up = improvement) is printed
              under each cell; the shaded band on the change is not drawn here —
              compare against learning_figures.NOISE_BAND (EG .25, PE 5.9 deg).

Nothing is recomputed: series and cells come from group_learning.subject_series
and learning_figures.transfer_cells, so the numbers match the group screens.
Saved to data/results/<id>/plots/<id>_learning_transfer.{png,svg}.
"""
import numpy
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from hrtf_relearning.experiment.learning_transfer.figures import group_learning as gl
from hrtf_relearning.experiment.learning_transfer.figures import learning_figures as lf
from hrtf_relearning.utils import paths

SUBJECT_ID = 'ME'
COLOUR = '#c94f2e'
SHOW = False


def figure(subject_id=SUBJECT_ID, group_ids=lf.SUBJECT_IDS, colour=COLOUR, show=SHOW):
    group_ids = [g for g in group_ids if g != subject_id]
    group = [s for s in (gl.subject_series(g, tests='post') for g in group_ids) if s['complete']]
    group_cells = [c for c in (lf.transfer_cells(g) for g in group_ids) if c['complete']]
    post = gl.subject_series(subject_id, tests='post')
    pre = gl.subject_series(subject_id, tests='pre')
    cells = lf.transfer_cells(subject_id)
    # New schedule (2026-11-09): the 2x2 baselines open the first training day,
    # so baseline A is also that day's pre-training test -- drawn twice: as the
    # day-1 baseline and as the open pre-test of day 2 (no overnight link).
    same_day_baseline = (len(post['dates']) > 1 and
                         post['dates'][0].split()[0] == post['dates'][1].split()[0])
    max_day = int(max([post['days'].max()] + [s['days'].max() for s in group]))

    lf._style()
    fig, axes = plt.subplots(2, 2, figsize=(17.5 / 2.54, 13 / 2.54),
                             constrained_layout=True, dpi=264)

    # --- learning curve ---------------------------------------------------------
    for axis, (name, label) in zip(axes[0], lf.PANELS):
        lf._references(axis, group, name)
        for x, prefix, marker in ((lf.DOME_X, 'dome', 'o'), (lf.OWN_X, 'own', 'D')):
            v = post[f'{prefix}_{name}']
            if numpy.isfinite(v):
                axis.plot([x], [v], marker=marker, ms=3.4, markerfacecolor='none',
                          markeredgecolor=colour, mew=1.1, ls='None', zorder=6)
        for s in group:
            lf._trace(axis, s, name, lf.GREY, lw=0.8, ms=2.0, alpha=1.0, zorder=1)
        lf._mean(axis, group, name, zorder=4)
        lf._trace(axis, post, name, colour, lw=1.6, ms=3.6, alpha=1.0, zorder=6)
        late = pre['days'] > 1
        pre_days, pre_vals = list(pre['days'][late]), list(pre[name][late])
        if same_day_baseline and 2 not in pre_days:
            pre_days, pre_vals = [2.0] + pre_days, [post[name][0]] + pre_vals
        post_at = dict(zip(post['days'], post[name]))
        for d, v in zip(pre_days, pre_vals):
            axis.plot([d - lf.PRE_DX], [v], 'o', ms=3.4, markerfacecolor='white',
                      markeredgecolor=colour, mew=1.1, zorder=7)
            if d - 1 in post_at and not (same_day_baseline and d == 2):
                axis.plot([d - 1, d - lf.PRE_DX], [post_at[d - 1], v], ':', color=colour,
                          lw=1.0, zorder=5)
            if d in post_at:
                axis.plot([d - lf.PRE_DX, d], [v, post_at[d]], '-', color=colour,
                          lw=0.7, alpha=0.5, zorder=5)
        lf._frame(axis, name, max_day)
        axis.set_ylabel(label)
    axes[0][1].legend(handles=[
        Line2D([], [], color=colour, marker='o', ms=3.6, lw=1.6,
               label=f'{subject_id}, after training'),
        Line2D([], [], color=colour, marker='o', ms=3.4, markerfacecolor='white', ls=':',
               lw=1.0, label=f'{subject_id}, next day before training'),
        Line2D([], [], color='0', marker='o', ms=3.4, lw=1.3,
               label=f'group mean ± SEM (n={len(group)})'),
        Line2D([], [], color=lf.GREY, marker='o', ms=2.0, lw=0.8, label='group, individual')],
        frameon=False, fontsize=6, loc='lower right', handletextpad=0.4, labelspacing=0.25)

    # --- transfer ---------------------------------------------------------------
    dx = 0.2
    for axis, (name, label) in zip(axes[1], lf.PANELS):
        for i, cell in enumerate(lf.CELLS):
            for c in group_cells:
                a, b = c['day1'][name].get(cell), c['final'][name].get(cell)
                if a is not None and b is not None:
                    axis.plot([i - dx, i + dx], [a, b], '-', color=lf.GREY, lw=0.8, zorder=1)
                    axis.plot([i - dx, i + dx], [a, b], 'o', ms=2.0, color=lf.GREY, zorder=1)
            m1 = lf._cell_mean([c['day1'][name].get(cell, numpy.nan) for c in group_cells])
            m2 = lf._cell_mean([c['final'][name].get(cell, numpy.nan) for c in group_cells])
            if numpy.isfinite(m1[0]) and numpy.isfinite(m2[0]):
                axis.plot([i - dx, i + dx], [m1[0], m2[0]], '-', color='0', lw=1.3, zorder=3)
            for x, (m, e, n) in ((i - dx, m1), (i + dx, m2)):
                if numpy.isfinite(m):
                    axis.errorbar([x], [m], yerr=[e] if numpy.isfinite(e) else None, fmt='o',
                                  ms=3.4, color='0', elinewidth=0.8, capsize=1.6, zorder=4)
            a, b = cells['day1'][name].get(cell), cells['final'][name].get(cell)
            if a is not None and b is not None:
                axis.plot([i - dx, i + dx], [a, b], '-', color=colour, lw=1.6, zorder=5)
            for x, v in ((i - dx, a), (i + dx, b)):
                if v is not None:
                    axis.plot([x], [v], 'o', ms=3.6, color=colour, zorder=6)
        lf._cell_axis(axis, label)
        if name == 'gain':
            low = min([0.0] + [v for c in group_cells + [cells] for d in (c['day1'], c['final'])
                               for v in d[name].values() if numpy.isfinite(v)])
            axis.set_ylim(min(0.0, low - 0.04), 1.02)
        else:
            axis.set_ylim(0, None)
        for y in axis.get_yticks():
            axis.axhline(y, color='0.93', lw=0.5, zorder=-1)
        fmt = '{:+.2f}' if name == 'gain' else '{:+.1f}°'
        for i, cell in enumerate(lf.CELLS):
            ch = cells['change'][name].get(cell)
            if ch is not None:
                axis.annotate(fmt.format(ch), (i, 0), xycoords=('data', 'axes fraction'),
                              xytext=(0, 3), textcoords='offset points', ha='center',
                              fontsize=5.5, color=colour)
    axes[1][0].legend(handles=[
        Line2D([], [], color=colour, marker='o', ms=3.6, lw=1.6, label=subject_id),
        Line2D([], [], color='0', marker='o', ms=3.4, lw=1.3,
               label=f'group mean ± SEM (n={len(group_cells)})'),
        Line2D([], [], color=lf.GREY, marker='o', ms=2.0, lw=0.8, label='group, individual')],
        frameon=False, fontsize=6, loc='upper left', handletextpad=0.4, labelspacing=0.25)

    for axis, letter in zip(axes.flat, 'ABCD'):
        axis.annotate(letter, xy=(-0.16, 1.0), xycoords='axes fraction', fontsize=8,
                      weight='bold')
    fig.suptitle(f"{subject_id} — {post['hrir']} ({post['stim']}), trained field "
                 f"{post['trained_field']}", fontsize=8)
    lf._transfer_footnote(fig, 'top: day 1 = baseline A, final day = best post-training test · '
                               'bottom: each cell day 1 (left) vs final 2x2 (right); '
                               f'numbers = {subject_id} change, up = improvement '
                               '(noise band EG ±.25, PE ±5.9°)')
    if show:
        plt.show(block=False)
    return fig, post, pre, cells


if __name__ == '__main__':
    import sys
    SUBJECT_ID = sys.argv[1] if len(sys.argv) > 1 else SUBJECT_ID
    fig, post, pre, cells = figure(SUBJECT_ID)
    out = paths.RESULTS_DIR / SUBJECT_ID / 'plots'
    out.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'svg'):
        fig.savefig(out / f'{SUBJECT_ID}_learning_transfer.{ext}', bbox_inches='tight')
    print('post', post['dates'], numpy.round(post['gain'], 2), numpy.round(post['polar'], 1))
    print('pre ', pre['dates'], numpy.round(pre['gain'], 2), numpy.round(pre['polar'], 1))
    print('own', round(post['own_gain'], 2), round(post['own_polar'], 1),
          'ear', round(post['dome_gain'], 2), round(post['dome_polar'], 1))
    for name in ('gain', 'polar'):
        print(name, {c: round(float(v), 2) for c, v in cells['change'][name].items()})
    print('saved to', out)
