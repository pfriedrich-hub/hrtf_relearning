"""
gap.py -- Exp 2 training: the relative gap, the gate, the masker and the target draw.

Pure logic, no hardware: Training_AR calls into this module through its Exp 2
hooks (step 2c), and everything here can be tested offline (__main__ below).
See design.md, "Gap" and "Training".

Terms (design.md):
  relative elevation   target elevation minus head elevation, as the tracker sees it
  gap (relative)       +12...+42 deg of relative elevation: gating and masker
  gated                the target is rendered through the gated filter (no
                       energy above the cutoff) and the masker is audible

THE GATE RULE. pyBinSim renders the filter NEAREST to the relative direction, so
what matters is the elevation of the filter that would be played, not the
continuous relative elevation: at +11 deg the nearest filter is +12.5, a gap
filter. The gate therefore closes whenever the filter that would be rendered
lies in the gap (or the relative elevation is beyond the set's last filter),
so a gap filter is never played ungated. Hysteresis only ever lengthens
gating: once closed, the gate opens again only after the relative elevation
has moved HYSTERESIS_DEG past the edge of the gated cells. Without it, tracker
jitter at an edge (the boundary between the +8.3 and +12.5 cells lies at
+10.4) would switch filter and masker back and forth several times a second.

ONE DECISION, TWO CHANNELS. Each tracker update sends the cue / gated key to
pyBinSim channel 0 (the target) and the masker-on / masker-off key to channel 1
(the masker, which pulses with the target as the second channel of every pulse
file). Order (gate_messages): entering the gap the masker goes on before the
gated filter, leaving it the cue filter comes back before the masker goes off,
so if the two messages straddle an audio block the worst case is one block of
masker over a trained cue -- never the low-pass unmasked.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Parameters (design.md). Starting points, to be confirmed on the rig.
# ---------------------------------------------------------------------------
GAP = (12.0, 42.0)                 # deg, relative elevation
EL_STEP = 25.0 / 6.0               # deg, filter grid (synth_cue.ELEVATIONS)
SET_EL_RANGE = (-50.0, 50.0)       # deg, elevations that have filters
HYSTERESIS_DEG = 2.0               # deg, gate opens only this far past the gated cells

FIELD_AZ = (-35.0, 35.0)           # deg, training (and test) field, world
FIELD_EL = (-50.0, 50.0)
MAX_OFFSET_EL = 50.0               # deg, |target - start marker| in elevation
MIN_DIST_DEG = 20.0                # deg, between successive targets (Exp 1 rule, was 30)
TARGET_WINDOW_DEG = 4.0            # deg, Training_AR TARGET_SIZE_START: no target inside it at onset

# Masker (design.md, working values 2026-11-02): white noise from the start of
# the gated filter's roll-off, +12 dB re the cue-band energy the gate removes,
# diotic, pulsing with the target.
MASKER_DB = 12.0
MASKER_HP_ORDER = 8

# pyBinSim filter keys: the "custom" triple of the 15-value key (hrir2mat
# writes it as 0 0 0 for every Exp 1 filter).
CUSTOM_CUE = (0, 0, 0)             # channel 0, cue set (= the Exp 1 key)
CUSTOM_GATED = (1, 0, 0)           # channel 0, gated set (same az/el)
CUSTOM_MASKER_ON = (2, 0, 0)       # channel 1, pass-through, no reverb
CUSTOM_MASKER_OFF = (3, 0, 0)      # channel 1, all-zero filter
TARGET_CHANNEL, MASKER_CHANNEL = 0, 1

MARKER_FILE = Path(__file__).with_name('canvas_markers.json')


# ---------------------------------------------------------------------------
# the gate
# ---------------------------------------------------------------------------

def grid_elevations(step=EL_STEP, el_range=SET_EL_RANGE):
    n = int(round((el_range[1] - el_range[0]) / step)) + 1
    return numpy.linspace(el_range[0], el_range[1], n)


def snap(el, grid=None):
    """Elevation of the filter pyBinSim would render for relative elevation `el`."""
    grid = grid_elevations() if grid is None else numpy.asarray(grid)
    return float(grid[int(numpy.argmin(numpy.abs(grid - float(el))))])


def gated_cells(gap=GAP, grid=None):
    """Continuous relative-elevation interval whose nearest filter lies in the gap."""
    grid = grid_elevations() if grid is None else numpy.asarray(grid)
    inside = grid[(grid > gap[0]) & (grid < gap[1])]
    half = numpy.diff(grid).mean() / 2
    return float(inside.min() - half), float(inside.max() + half)


class Gate:
    """Gate state for one trial. update() once per tracker sample.

    Closed (gated) when the filter that would be rendered is in the gap, or the
    relative elevation is beyond the set's last filter cell. Opens again only
    when the relative elevation is `hysteresis` deg outside the gated region.
    """

    def __init__(self, gap=GAP, grid=None, hysteresis=HYSTERESIS_DEG):
        self.gap = tuple(gap)
        self.grid = grid_elevations() if grid is None else numpy.asarray(grid, dtype=float)
        self.hysteresis = float(hysteresis)
        self.cells = gated_cells(self.gap, self.grid)
        half = numpy.diff(self.grid).mean() / 2
        self.limits = (float(self.grid.min() - half), float(self.grid.max() + half))
        self.gated = False
        self.events = []            # (t, gated, relative elevation) at every change

    def would_gate(self, rel_el):
        """Gate rule without hysteresis (also used by the target draw)."""
        rendered = snap(rel_el, self.grid)
        beyond = not (self.limits[0] <= rel_el <= self.limits[1])
        return (self.gap[0] < rendered < self.gap[1]) or beyond

    def update(self, rel_el, t=None):
        rel_el = float(rel_el)
        if self.would_gate(rel_el):
            new = True
        elif self.gated:
            h = self.hysteresis
            near_gap = self.cells[0] - h < rel_el < self.cells[1] + h
            near_limit = rel_el < self.limits[0] + h or rel_el > self.limits[1] - h
            new = near_gap or near_limit
        else:
            new = False
        if new != self.gated:
            self.events.append((t, new, rel_el))
            self.gated = new
        return self.gated


def filter_key(az, el, custom):
    """15-value pyBinSim key, as Training_AR sends it (source position = az, el)."""
    return [0, 0, 0, 0, 0, 0, 0, 0, 0, float(az), float(el), 0, *[float(c) for c in custom]]


def gate_messages(az, el, gated, was_gated):
    """The /pyBinSim_ds_Filter messages for one tracker update, in sending order.

    Each item: (channel, key). Entering the gap the masker goes on first, leaving
    it the cue filter comes back first (see module docstring).
    """
    target = (TARGET_CHANNEL, filter_key(az, el, CUSTOM_GATED if gated else CUSTOM_CUE))
    masker = (MASKER_CHANNEL, filter_key(0, 0, CUSTOM_MASKER_ON if gated else CUSTOM_MASKER_OFF))
    if gated and not was_gated:
        return [masker, target]
    if was_gated and not gated:
        return [target, masker]
    return [target]


# ---------------------------------------------------------------------------
# masker
# ---------------------------------------------------------------------------

def masker_segment(n_samples, samplerate, edge_hz, rms, rng=None):
    """Diotic white noise high-passed at edge_hz, scaled to `rms` (per channel), (n, 2)."""
    from scipy.signal import butter, sosfiltfilt
    rng = numpy.random.default_rng() if rng is None else rng
    sos = butter(MASKER_HP_ORDER, edge_hz, 'highpass', fs=samplerate, output='sos')
    pad = int(0.02 * samplerate)                       # keep the filter's edge effects out
    x = sosfiltfilt(sos, rng.standard_normal(n_samples + 2 * pad))[pad:pad + n_samples]
    x *= rms / max(numpy.sqrt(numpy.mean(x ** 2)), 1e-12)
    return numpy.column_stack([x, x])


def masker_rms_ratio(cue_irs, samplerate, cutoff_hz, source_fn, n_tokens=20, rng=None):
    """Masker rms per unit source rms: the cue-band energy the gate removes, +MASKER_DB.

    cue_irs: (directions, taps, 2) at az 0 over the gap elevations, as rendered
    before pyBinSim's normalisation (which scales cue, gated and masker alike).
    source_fn(): one source token (the training pulse), 1-D.
    Removed energy = the cue-rendered target above the gated cutoff (8th-order
    high-pass), during the bursts, both ears -- the definition used for the
    listening examples Paul set the +12 dB on (2026-11-02). Not cue minus
    gated: the two sets differ in phase below the cutoff too, so their
    difference is not the removed band.
    """
    from scipy.signal import butter, fftconvolve, sosfiltfilt
    rng = numpy.random.default_rng(0) if rng is None else rng
    sos = butter(MASKER_HP_ORDER, cutoff_hz, 'highpass', fs=samplerate, output='sos')
    ratios = []
    for _ in range(n_tokens):
        s = numpy.asarray(source_fn(), dtype=float)
        i = int(rng.integers(len(cue_irs)))
        cue = numpy.column_stack([fftconvolve(s, cue_irs[i][:, ch]) for ch in (0, 1)])
        hf = sosfiltfilt(sos, cue, axis=0)
        on = numpy.abs(hf).sum(1) > 1e-6 * numpy.abs(hf).max()
        s_on = numpy.abs(s) > 1e-6 * numpy.abs(s).max()
        ratios.append(numpy.sqrt(numpy.mean(hf[on] ** 2)) / numpy.sqrt(numpy.mean(s[s_on] ** 2)))
    return float(numpy.mean(ratios) * 10 ** (MASKER_DB / 20))


# ---------------------------------------------------------------------------
# start markers and the target draw
# ---------------------------------------------------------------------------

def load_markers(path=MARKER_FILE):
    """Start markers: name -> dict(colour, az, el, p). Directions as measured on the rig."""
    markers = json.loads(Path(path).read_text())['markers']
    p = numpy.array([m['p'] for m in markers.values()], dtype=float)
    if p.sum() <= 0:
        raise ValueError(f'{path}: marker probabilities sum to 0')
    for m, pi in zip(markers.values(), p / p.sum()):
        m['p'] = float(pi)
    return markers


def _dist(a, b):
    daz = (a[0] - b[0] + 180) % 360 - 180
    return float(numpy.hypot(daz, a[1] - b[1]))


def allowed_targets(sources_azel, marker, gate=None, prev_target=None,
                    min_dist=MIN_DIST_DEG, field_az=FIELD_AZ, field_el=FIELD_EL,
                    max_offset_el=MAX_OFFSET_EL, window=TARGET_WINDOW_DEG):
    """Boolean mask over grid sources (az in -180..180, el) allowed from `marker`.

    (a) inside the training field; (b) onset offset = target - marker not gated
    (the trial must start under a trained cue) and |offset el| <= max_offset_el;
    (c) not inside the target window at onset; (d) >= min_dist from the previous
    target (Exp 1 rule). Crossing the gap on the way is allowed.
    """
    gate = Gate() if gate is None else gate
    az, el = sources_azel[:, 0], sources_azel[:, 1]
    ok = (az >= field_az[0]) & (az <= field_az[1]) & (el >= field_el[0]) & (el <= field_el[1])
    off_el = el - marker['el']
    ok &= numpy.abs(off_el) <= max_offset_el
    ok &= numpy.array([not gate.would_gate(o) for o in off_el])
    ok &= numpy.array([_dist((a, e), (marker['az'], marker['el'])) > window for a, e in zip(az, el)])
    if prev_target is not None and min_dist:
        ok &= numpy.array([_dist((a, e), prev_target) >= min_dist for a, e in zip(az, el)])
    return ok


def draw_trial(sources_azel, markers, prev_target=None, rng=None, **kwargs):
    """Draw (marker name, target (az, el)) for one training trial.

    Marker by its probability, target uniform over the allowed grid sources.
    If the previous-target distance rules out everything, it is dropped for
    this trial (logged) rather than stalling the game.
    """
    rng = numpy.random.default_rng() if rng is None else rng
    names = list(markers)
    name = names[int(rng.choice(len(names), p=[markers[n]['p'] for n in names]))]
    ok = allowed_targets(sources_azel, markers[name], prev_target=prev_target, **kwargs)
    if not ok.any():
        logger.warning('no target >= min_dist from the previous one from marker %s; '
                       'dropping the min_dist rule for this trial', name)
        ok = allowed_targets(sources_azel, markers[name], prev_target=None, **kwargs)
    i = int(rng.choice(numpy.flatnonzero(ok)))
    return name, (float(sources_azel[i, 0]), float(sources_azel[i, 1]))


# ---------------------------------------------------------------------------
# offline checks
# ---------------------------------------------------------------------------

def _grid_sources(az_range=(-50, 50)):
    els = grid_elevations()
    azs = numpy.linspace(az_range[0], az_range[1], int(round((az_range[1] - az_range[0]) / EL_STEP)) + 1)
    return numpy.array([(a, e) for a in azs for e in els])


def check_gate(n_traj=2000, seed=0):
    """Random head trajectories: is a gap filter ever rendered ungated?"""
    rng = numpy.random.default_rng(seed)
    violations, switches, gated_frac = 0, [], []
    for _ in range(n_traj):
        g = Gate()
        start, end = rng.uniform(-60, 60, 2)
        t = numpy.linspace(0, 1, 200)
        rel = start + (end - start) * t + rng.normal(0, 0.4, t.size)       # movement + tracker jitter
        rel += 3 * numpy.sin(2 * numpy.pi * rng.uniform(0.5, 3) * t)       # overshoot / wobble
        for r in rel:
            gated = g.update(r)
            rendered = snap(r)
            if (GAP[0] < rendered < GAP[1]) and not gated:
                violations += 1
        switches.append(len(g.events))
        gated_frac.append(numpy.mean([g.would_gate(r) for r in rel]))
    return dict(violations=violations, mean_switches=float(numpy.mean(switches)),
                max_switches=int(numpy.max(switches)))


def check_draw(markers, n=20000, seed=1):
    """Per marker: range of target elevations, of gap destinations, share of crossings."""
    rng = numpy.random.default_rng(seed)
    src = _grid_sources()
    out = {name: [] for name in markers}
    prev = None
    for _ in range(n):
        name, tgt = draw_trial(src, markers, prev_target=prev, rng=rng)
        out[name].append(tgt)
        prev = tgt
    report = {}
    cells = gated_cells()
    for name, t in out.items():
        t = numpy.array(t); m = markers[name]
        off = t[:, 1] - m['el']
        world_gap = (t[:, 1] > GAP[0]) & (t[:, 1] < GAP[1])
        crossing = off > cells[1]                                  # passes through the gated cells
        report[name] = dict(n=len(t), el=(float(t[:, 1].min()), float(t[:, 1].max())),
                            gap_destinations=(sorted(set(numpy.round(t[world_gap, 1], 1))) or None),
                            crossings=float(crossing.mean()),
                            crossing_targets=(sorted(set(numpy.round(t[crossing, 1], 1))) or None))
    return report


if __name__ == '__main__':
    print('gated cells (relative el):', gated_cells(), '| gap filters:',
          grid_elevations()[(grid_elevations() > GAP[0]) & (grid_elevations() < GAP[1])].round(1))
    print('gate check:', check_gate())
    for name, r in check_draw(load_markers()).items():
        print(name, r)
