"""
synth_cue.py -- the Exp 2 cue set: what a listener hears in training and test.

Built per participant from the az=0 arc of their own SOFA (design.md, "Cue"):

  base    the listener's own n_keep=4 cepstral envelope, per ear, averaged over
          elevation (mean of log spectra, as envelope_dtf does for Exp 1's
          untrained ear). One spectral shape per ear, identical at every
          elevation, so the set carries no elevation cue of the listener's own.
  cue     base x ONE Gaussian notch, the same at both ears. The centre is
          log-linear in elevation and anchored to the listener's own N1:

              fc(el) = N1(0 deg) * 2 ** (NOTCH_OFFSET_OCT + NOTCH_SLOPE * el)

          N1 is the lowest own notch track that spans 0 deg, mean of the two
          ears (log). The width is constant in octaves; the shape is the
          crossfade of hrtf.modify.synth_spectral_features, so the depth is
          exact at the centre.
  gated   base x low-pass. The stopband starts CUTOFF_BELOW_OCT below the
          lowest notch centre in the set and the gain falls along a raised
          cosine (in dB) over TRANSITION_OCT below it. Played in training while
          the head-relative elevation is in the gap (gap.py, step 2). The room
          reverb is added later by hrir2mat and stays as it is (design.md).

Both arcs are made minimum phase, delayed to the onset of the listener's own
frontal HRIR, and expanded to the azimuth field with the head radius the native
SOFA was built with (expand_from_midline, itd 'phase'), as the Exp 1 composites:

    data/hrtf/sofa/<ID>/<ID>_ld_cue.sofa
    data/hrtf/sofa/<ID>/<ID>_ld_gated.sofa

QC figure and listening examples go to data/results/linear_decoder/<ID>/synth_cue/.

Not here: the pyBinSim database with one normalisation for cue + gated (step 2),
probe filters (step 3; notch_centre() is valid beyond the set's range for them).
"""
from __future__ import annotations

import datetime
import logging
from pathlib import Path

import numpy
import slab

from hrtf_relearning.hrtf.modify import edge_shift
from hrtf_relearning.hrtf.modify.synth_spectral_features import (
    minimum_phase_from_magnitude, find_ir_onsets)
from hrtf_relearning.hrtf.processing.envelope import envelope_spectrum, ENVELOPE_BAND
from hrtf_relearning.hrtf.processing.midline import (midline_arc, expand_from_midline,
                                                      qc_midline, format_qc, _itd_us)
from hrtf_relearning.hrtf.record.fit_head_radius import fit_from_sofa
from hrtf_relearning.utils import paths

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Parameters (design.md, "Cue" and "Gap"). Every value here is a starting point.
# ---------------------------------------------------------------------------
ELEVATIONS = numpy.linspace(-50.0, 50.0, 25)   # deg, step 25/6 = 4.17 deg: Exp 1's grid
                                               #   (its +-37.5 arc) extended to +-50; the
                                               #   expansion uses the same step in azimuth
AZ_RANGE = (-50, 50)              # deg, azimuth field of the expanded set
ENV_N_KEEP = 4                    # cepstral coefficients of the base envelope

NOTCH_OFFSET_OCT = 0.3            # notch centre at 0 deg, octaves above own N1 (JP: +0.29)
NOTCH_SLOPE = 0.0082              # oct/deg, fixed (pilot sets: 7.2 -> 11.0 kHz over +-37.5)
NOTCH_FWHM_OCT = 0.11             # full width at half depth, octaves
NOTCH_DEPTH_DB = 15.0

CUTOFF_BELOW_OCT = 0.25           # gated: stopband starts this far below the lowest centre
TRANSITION_OCT = 0.25             # gated: raised-cosine roll-off below the cutoff (1/6 oct
                                  #   cannot reach 60 dB within the 512-tap IR: -53 dB measured)
STOPBAND_DB = 80.0                # gated: design floor (requirement: >= 60 dB after truncation)

N1_BAND = (4000.0, 16000.0)       # band searched for own notch tracks
N_DESIGN = 4096                   # FFT length the magnitudes are designed on
TAIL_ROOM = 32                    # samples left empty at the end: the expansion delays the
                                  #   far ear by up to ~23 samples (478 us at 50 deg), circularly
TAIL_FADE = 64                    # samples, half-Hann fade at the end of each IR
NATIVE_FIT_MAX_RESIDUAL_US = 5.0  # head-radius recovery from the native SOFA (as Exp 1)

RESULTS_DIR = paths.RESULTS_DIR / 'linear_decoder'


# ---------------------------------------------------------------------------
# the listener's own HRTF
# ---------------------------------------------------------------------------

def own_sofa_path(subject_id):
    return paths.SOFA_DIR / subject_id / f'{subject_id}.sofa'


def own_arc(subject_id):
    """az=0 arc of the listener's own SOFA."""
    return midline_arc(slab.HRTF(str(own_sofa_path(subject_id))))


def own_head_radius(subject_id):
    """Radius the native SOFA was built with, so the cue set's ITD/ILD match it."""
    fit = fit_from_sofa(own_sofa_path(subject_id))
    if fit['at_bound'] or fit['residual_us'] > NATIVE_FIT_MAX_RESIDUAL_US:
        raise ValueError(f"could not recover the head radius from {subject_id}.sofa "
                         f"(radius {fit['head_radius']:.4f} m, residual {fit['residual_us']:.1f} us"
                         f"{', at bound' if fit['at_bound'] else ''}) -- pass head_radius= to build()")
    return float(fit['head_radius'])


def own_notch_tracks(arc, ear):
    """Own notch tracks along the arc (edge_shift.track_notches), low to high.

    Kept: >= 5 detected directions spanning >= 20 deg, at least half of them
    >= 3 dB deep. Each track: elevations, centre frequencies, log-linear fit.
    """
    el = numpy.asarray(arc.sources.vertical_polar[:, 1], dtype=float)
    data = numpy.stack([numpy.asarray(arc[i].data, dtype=float) for i in range(arc.n_sources)])
    found = edge_shift.track_notches(data, float(arc.samplerate),
                                     numpy.column_stack([numpy.zeros_like(el), el]),
                                     ear, az_bin=0.0, band=N1_BAND)[0.0]
    tracks = []
    for points in found:
        t_el = numpy.array([el[i] for i, _ in points])
        t_cf = numpy.array([d['f_hz'] for _, d in points])
        depth = numpy.array([d.get('depth_db') or 0.0 for _, d in points])
        if len(points) < 5 or numpy.ptp(t_el) < 20 or numpy.mean(depth >= 3) < 0.5:
            continue
        fit = numpy.polyfit(t_el, numpy.log2(t_cf), 1)
        tracks.append(dict(el=t_el, cf=t_cf, depth=float(depth.mean()),
                           f0=float(2 ** numpy.polyval(fit, 0.0)), slope=float(fit[0])))
    return sorted(tracks, key=lambda t: numpy.mean(numpy.log2(t['cf'])))


def own_n1(arc):
    """N1 at 0 deg: lowest own track spanning 0 deg, per ear and averaged (log)."""
    out = {'tracks': {}}
    for ear, name in ((0, 'left'), (1, 'right')):
        tracks = own_notch_tracks(arc, ear)
        out['tracks'][name] = tracks
        spanning = [t for t in tracks if t['el'].min() <= 0.0 <= t['el'].max()]
        if not spanning:
            listed = ', '.join(f"{t['f0']:.0f} Hz ({t['el'].min():.0f}..{t['el'].max():.0f} deg)"
                               for t in tracks) or 'none'
            raise ValueError(f'no own notch track spans 0 deg on the {name} ear '
                             f'(tracks: {listed}) -- pass n1_hz= to build()')
        out[name] = spanning[0]['f0']
        out[f'{name}_slope'] = spanning[0]['slope']
    out['n1_hz'] = float(2 ** numpy.mean(numpy.log2([out['left'], out['right']])))
    return out


# ---------------------------------------------------------------------------
# magnitudes
# ---------------------------------------------------------------------------

def notch_centre(elevation, n1_hz, offset_oct=NOTCH_OFFSET_OCT, slope=NOTCH_SLOPE):
    """Notch centre (Hz) at elevation(s) in deg. Valid outside the set's range (probes)."""
    return n1_hz * 2.0 ** (offset_oct + slope * numpy.asarray(elevation, dtype=float))


def notch_gain(freqs, centre_hz, fwhm_oct=NOTCH_FWHM_OCT, depth_db=NOTCH_DEPTH_DB):
    """Linear gain of one Gaussian notch (log-frequency axis), exact depth at the centre."""
    sigma = fwhm_oct / (2.0 * numpy.sqrt(2.0 * numpy.log(2.0)))
    f = numpy.maximum(numpy.asarray(freqs, dtype=float), 1.0)
    w = numpy.exp(-0.5 * ((numpy.log2(f) - numpy.log2(centre_hz)) / sigma) ** 2)
    return 1.0 - w * (1.0 - 10.0 ** (-depth_db / 20.0))


def lowpass_gain(freqs, cutoff_hz, transition_oct=TRANSITION_OCT, stopband_db=STOPBAND_DB):
    """0 dB below cutoff * 2**-transition, raised cosine (dB) down to -stopband_db at the cutoff."""
    f = numpy.maximum(numpy.asarray(freqs, dtype=float), 1.0)
    f_pass = cutoff_hz * 2.0 ** -transition_oct
    x = numpy.clip(numpy.log2(f / f_pass) / transition_oct, 0.0, 1.0)
    return 10.0 ** (-stopband_db * (0.5 - 0.5 * numpy.cos(numpy.pi * x)) / 20.0)


def base_magnitude(arc, n_fft=N_DESIGN):
    """Own envelope per ear, mean of log spectra over the arc's elevations.

    Returns freqs (n_fft//2+1,) and the linear magnitude (n_bins, 2).
    """
    n = arc[0].data.shape[0]
    fs = float(arc.samplerate)
    f_ir = numpy.fft.rfftfreq(n, 1.0 / fs)
    logs = []
    for i in range(arc.n_sources):
        mag = numpy.abs(numpy.fft.rfft(numpy.asarray(arc[i].data, dtype=float), axis=0))
        env = envelope_spectrum(mag, n_keep=ENV_N_KEEP, freqs=f_ir, band=ENVELOPE_BAND)
        logs.append(numpy.log(numpy.maximum(env, numpy.finfo(float).tiny)))
    mean_log = numpy.mean(logs, axis=0)                                   # (n_bins_ir, 2)
    freqs = numpy.fft.rfftfreq(n_fft, 1.0 / fs)
    base = numpy.column_stack([numpy.exp(numpy.interp(freqs, f_ir, mean_log[:, ch]))
                               for ch in range(2)])
    return freqs, base


def ir_from_magnitude(mag, n_taps, delay):
    """Minimum-phase IR (n_taps, 2) per ear from a one-sided magnitude, delayed by `delay`.

    The interaural phase of the arc does not reach the listener: the azimuth
    expansion (itd 'phase') imposes the head model's ITD at every direction,
    az=0 included, so the expanded set's ITDs equal the native set's (checked
    in checks()). Minimum phase per ear keeps the magnitudes exact and the IRs
    short enough for the gated filter's stopband.
    """
    ir = numpy.fft.irfft(minimum_phase_from_magnitude(mag), axis=0)[:n_taps - delay - TAIL_ROOM]
    fade = numpy.ones(len(ir))
    fade[-TAIL_FADE:] = 0.5 + 0.5 * numpy.cos(numpy.linspace(0, numpy.pi, TAIL_FADE))
    out = numpy.zeros((n_taps, mag.shape[1]))
    out[delay:delay + len(ir)] = ir * fade[:, None]
    return share_phase(out)


def share_phase(ir):
    """Give both ears ONE phase on the IR's own n_taps grid, keeping each ear's magnitude.

    Per-ear minimum phase gives the ears slightly different group delays
    wherever their envelopes differ (PF: 55 us by the phase-slope ITD measure,
    while the expansion's GCC-PHAT midline zeroing reads ~0 -- the two
    estimators disagree because the delay differs with frequency). With one
    phase the interaural phase is exactly 0 at every frequency of the grid
    pyBinSim and the ITD measures use, so every estimator reads 0 and the
    expansion adds the model's ITD on top. Done on the final grid, no
    truncation afterwards, so it is exact. The shared phase is the circular
    mean of the two ears' phases.
    """
    n = ir.shape[0]
    spec = numpy.fft.rfft(ir, axis=0)
    unit = spec / numpy.maximum(numpy.abs(spec), numpy.finfo(float).tiny)
    phase = numpy.angle(unit.sum(axis=1))
    out = numpy.fft.irfft(numpy.abs(spec) * numpy.exp(1j * phase)[:, None], n=n, axis=0)
    return out


def make_arc(irs, elevations, samplerate, name):
    arc = slab.HRTF(data=numpy.asarray(irs, dtype=float),
                    sources=numpy.column_stack([numpy.zeros(len(elevations)),
                                                numpy.asarray(elevations, dtype=float),
                                                numpy.full(len(elevations), 1.4)]),
                    samplerate=samplerate, datatype='FIR')
    arc.name = name
    return arc


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------

def design(subject_id, offset_oct=NOTCH_OFFSET_OCT, n1_hz=None, elevations=ELEVATIONS):
    """Everything up to the two arcs (no files written)."""
    native = own_arc(subject_id)
    n1 = own_n1(native) if n1_hz is None else {'n1_hz': float(n1_hz), 'tracks': {}}
    if n1_hz is None:
        n1['tracks'] = n1['tracks']
    else:   # still collect tracks for the QC figure
        n1['tracks'] = {name: own_notch_tracks(native, ear) for ear, name in ((0, 'left'), (1, 'right'))}
    fs = float(native.samplerate)
    n_taps = native[0].data.shape[0]
    front = int(numpy.argmin(numpy.abs(native.sources.vertical_polar[:, 1])))
    delay = int(find_ir_onsets(numpy.asarray(native[front].data, dtype=float)).min())

    freqs, base = base_magnitude(native)
    centres = notch_centre(elevations, n1['n1_hz'], offset_oct)
    cutoff = float(centres.min() * 2.0 ** -CUTOFF_BELOW_OCT)
    lp = lowpass_gain(freqs, cutoff)

    def arcs_at(els, tag):
        cue = [ir_from_magnitude(base * notch_gain(freqs, fc)[:, None], n_taps, delay)
               for fc in notch_centre(els, n1['n1_hz'], offset_oct)]
        gated = [ir_from_magnitude(base * lp[:, None], n_taps, delay)] * len(els)
        return (make_arc(cue, els, fs, f'{subject_id}_ld_cue{tag}'),
                make_arc(gated, els, fs, f'{subject_id}_ld_gated{tag}'))

    cue_arc, gated_arc = arcs_at(numpy.asarray(elevations, dtype=float), '_midline')
    native_els = numpy.asarray(native.sources.vertical_polar[:, 1], dtype=float)
    qc_cue, qc_gated = arcs_at(native_els, '_qc')       # same directions as native, for qc_midline
    params = {
        'condition': 'linear_decoder_cue',
        'subject_id': subject_id,
        'built': datetime.datetime.now().isoformat(timespec='seconds'),
        'chain': 'own arc -> n_keep envelope, log-mean over elevation -> x notch (cue) | '
                 'x low-pass (gated) -> minimum phase + own onset delay -> expand_from_midline',
        'env_n_keep': ENV_N_KEEP, 'n1_hz': n1['n1_hz'],
        'n1_left_hz': n1.get('left'), 'n1_right_hz': n1.get('right'),
        'n1_from': 'own tracks' if n1_hz is None else 'given',
        'notch_offset_oct': float(offset_oct), 'notch_slope_oct_per_deg': NOTCH_SLOPE,
        'notch_fwhm_oct': NOTCH_FWHM_OCT, 'notch_depth_db': NOTCH_DEPTH_DB,
        'notch_hz_min': float(centres.min()), 'notch_hz_max': float(centres.max()),
        'cutoff_hz': cutoff, 'cutoff_below_oct': CUTOFF_BELOW_OCT,
        'transition_oct': TRANSITION_OCT, 'stopband_db': STOPBAND_DB,
        'elevations': [float(e) for e in elevations], 'az_range': list(AZ_RANGE),
        'onset_delay_samples': delay, 'samplerate': fs, 'n_taps': n_taps,
    }
    return dict(subject_id=subject_id, native=native, n1=n1, freqs=freqs, base=base,
                lowpass=lp, cue_arc=cue_arc, gated_arc=gated_arc, qc_cue=qc_cue,
                qc_gated=qc_gated, params=params)


def build(subject_id, offset_oct=NOTCH_OFFSET_OCT, n1_hz=None, head_radius=None,
          sofa_dir=None, write=True):
    """Design, check, expand and write <ID>_ld_cue.sofa and <ID>_ld_gated.sofa."""
    result = design(subject_id, offset_oct=offset_oct, n1_hz=n1_hz)
    radius = own_head_radius(subject_id) if head_radius is None else float(head_radius)
    result['params']['head_radius'] = radius
    for key in ('cue', 'gated', 'qc_cue', 'qc_gated'):
        arc = result[f'{key}_arc'] if key in ('cue', 'gated') else result[key]
        result[f'{key}_full' if key.startswith('qc') else key] = expand_from_midline(
            arc, az_range=AZ_RANGE, head_radius=radius)
    result['native_full'] = slab.HRTF(str(own_sofa_path(subject_id)))
    result['checks'] = checks(result)
    result['paths'] = {}
    if write:
        sofa_dir = Path(sofa_dir) if sofa_dir else paths.SOFA_DIR / subject_id
        for key in ('cue', 'gated'):
            path = sofa_dir / f'{subject_id}_ld_{key}.sofa'
            existed = path.exists()
            result[key].write_sofa(str(path))
            edge_shift.embed_modification_params(path, {**result['params'], 'set': key,
                                                       'checks': result['checks']})
            result['paths'][key] = path
            print(f"{'replaced' if existed else 'wrote'} {path.name} "
                  f"({result[key].n_sources} directions)")
    return result


# ---------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------

def _spectra_db(arc, n_fft=N_DESIGN):
    data = numpy.stack([numpy.asarray(arc[i].data, dtype=float) for i in range(arc.n_sources)])
    return 20 * numpy.log10(numpy.abs(numpy.fft.rfft(data, n_fft, axis=1)) + 1e-12)   # (dir, bin, ear)


def checks(result, verbose=True):
    """Measured from the built IRs (after minimum phase, delay and truncation)."""
    p, freqs = result['params'], result['freqs']
    els = numpy.asarray(p['elevations'])
    cue = _spectra_db(result['cue_arc'])
    gated = _spectra_db(result['gated_arc'])
    base = 20 * numpy.log10(result['base'])
    band = (freqs > 3000) & (freqs < 16000)

    rel = cue - base[None]                               # notch alone, per direction and ear
    fc_meas = freqs[band][numpy.argmin(rel[:, band, :], axis=1)]        # (dir, ear)
    fc_spec = notch_centre(els, p['n1_hz'], p['notch_offset_oct'])
    centre_err = numpy.abs(numpy.log2(fc_meas / fc_spec[:, None]))
    depth = -rel[:, band, :].min(axis=1)
    outside = numpy.abs(numpy.log2(numpy.maximum(freqs, 1.0)[None, :] / fc_spec[:, None])) > 0.5
    outside &= ((freqs > 500) & (freqs < 18000))[None, :]
    base_dev = numpy.abs(numpy.where(outside[..., None], rel, 0.0)).max()

    above = freqs >= p['cutoff_hz']
    passband = freqs < p['cutoff_hz'] * 2 ** -p['transition_oct']
    stop = (gated[0, above, :].max(axis=0) - gated[0, passband & (freqs > 100), :].max(axis=0))
    e = numpy.sum(10 ** (gated[0] / 10), axis=0)
    stop_energy = 10 * numpy.log10(numpy.sum(10 ** (gated[0, above] / 10), axis=0) / e)

    def level(arc):
        return numpy.array([10 * numpy.log10(numpy.sum(numpy.asarray(arc[i].data, float) ** 2, axis=0))
                            for i in range(arc.n_sources)])
    lv_cue, lv_gated = level(result['cue_arc']), level(result['gated_arc'])
    lv_native = level(result['native'])

    # what the listener hears: the expanded sets. qc_cue / qc_gated are the same
    # sets built at the native elevations, so they can be compared direction by direction.
    native_mid = midline_arc(result['native_full'])
    qc = {key: qc_midline(native_mid, midline_arc(result[f'{key}_full']), raise_on_fail=False)
          for key in ('qc_cue', 'qc_gated')}
    itd_native = _itd_us(result['native_full'])
    itd_diff = max(float(numpy.abs(_itd_us(result[f'{key}_full']) - itd_native).max())
                   for key in ('qc_cue', 'qc_gated'))
    g_full = _spectra_db(result['gated'])
    f_all = numpy.fft.rfftfreq(N_DESIGN, 1.0 / p['samplerate'])
    stop_all = float((g_full[:, f_all >= p['cutoff_hz'], :].max(axis=1)
                      - g_full[:, (f_all < p['cutoff_hz'] * 2 ** -p['transition_oct']) & (f_all > 100), :].max(axis=1)).max())
    out = {
        'notch_centre_err_oct_max': float(centre_err.max()),
        'notch_depth_db_min': float(depth.min()), 'notch_depth_db_max': float(depth.max()),
        'base_dev_outside_notch_db_max': float(base_dev),
        'elevation_sd_gated_db_max': float(gated.std(axis=0).max()),
        'gated_stopband_peak_re_passband_db': [float(x) for x in stop],
        'gated_energy_above_cutoff_db': [float(x) for x in stop_energy],
        'level_cue_db': [float(lv_cue[:, 0].mean()), float(lv_cue[:, 1].mean())],
        'level_cue_range_db': float(numpy.ptp(lv_cue)),
        'level_gated_re_cue_db': [float(x) for x in (lv_gated.mean(0) - lv_cue.mean(0))],
        'level_native_db': [float(lv_native[:, 0].mean()), float(lv_native[:, 1].mean())],
        'midline_ild_db_cue': float((lv_cue[:, 0] - lv_cue[:, 1]).mean()),
        'midline_ild_db_native': float((lv_native[:, 0] - lv_native[:, 1]).mean()),
        'itd_diff_us_max_all_directions': itd_diff,
        'gated_stopband_peak_db_all_directions': stop_all,
    }
    if verbose:
        print(f"{p['subject_id']}: own N1 at 0 deg {p['n1_hz']:.0f} Hz "
              f"(L {p['n1_left_hz'] or float('nan'):.0f}, R {p['n1_right_hz'] or float('nan'):.0f}; {p['n1_from']})")
        print(f"  notch {p['notch_hz_min']:.0f} -> {p['notch_hz_max']:.0f} Hz over "
              f"{els.min():.0f}..{els.max():.0f} deg ({p['notch_offset_oct']:+.2f} oct re N1 at 0 deg, "
              f"{p['notch_slope_oct_per_deg'] * 1000:.1f} milli-oct/deg, {p['notch_depth_db']:.0f} dB, "
              f"FWHM {p['notch_fwhm_oct']} oct)")
        print(f"  measured: centre error <= {out['notch_centre_err_oct_max']:.3f} oct, depth "
              f"{out['notch_depth_db_min']:.1f}-{out['notch_depth_db_max']:.1f} dB, base outside "
              f"+-0.5 oct of the notch within {out['base_dev_outside_notch_db_max']:.2f} dB")
        print(f"  gated: cutoff {p['cutoff_hz']:.0f} Hz, stopband peak "
              f"{max(out['gated_stopband_peak_re_passband_db']):.1f} dB re passband, energy above cutoff "
              f"{max(out['gated_energy_above_cutoff_db']):.1f} dB, level re cue "
              f"{out['level_gated_re_cue_db'][0]:+.1f} / {out['level_gated_re_cue_db'][1]:+.1f} dB (L/R)")
        print(f"  level: cue {out['level_cue_db'][0]:.1f} / {out['level_cue_db'][1]:.1f} dB "
              f"(range over elevation {out['level_cue_range_db']:.2f} dB), own "
              f"{out['level_native_db'][0]:.1f} / {out['level_native_db'][1]:.1f} dB; midline ILD cue "
              f"{out['midline_ild_db_cue']:+.2f} dB vs own {out['midline_ild_db_native']:+.2f} dB")
        print(f"  expanded sets: ITD vs own <= {itd_diff:.2f} us over all directions; gated stopband "
              f"peak over all directions {stop_all:.1f} dB re passband")
        for key, report in qc.items():
            print(f'  qc_midline, expanded {key[3:]} set vs own (az 0, own elevations):'); print('    ' + format_qc(report).replace('\n', '\n    '))
    out['qc_midline'] = {key[3:]: format_qc(r) for key, r in qc.items()}
    return out


# ---------------------------------------------------------------------------
# QC figure and listening examples
# ---------------------------------------------------------------------------

def results_dir(subject_id):
    d = RESULTS_DIR / subject_id / 'synth_cue'
    d.mkdir(parents=True, exist_ok=True)
    return d


def qc_figure(result, out_dir=None, gap=(12.5, 42.5)):
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mt
    p, freqs = result['params'], result['freqs']
    sid = p['subject_id']
    els = numpy.asarray(p['elevations'])
    cue = _spectra_db(result['cue_arc']); gated = _spectra_db(result['gated_arc'])
    native = result['native']; n_els = native.sources.vertical_polar[:, 1]
    own = _spectra_db(native)
    base = 20 * numpy.log10(result['base'])
    band = (freqs >= 3000) & (freqs <= 16000)
    khz = mt.FuncFormatter(lambda v, _: f'{v:g}')

    fig, ax = plt.subplots(2, 2, figsize=(13, 9.5))
    a = ax[0, 0]
    im = a.pcolormesh(freqs[band] / 1000, els, (cue - base[None])[:, band, 0], cmap='RdBu_r',
                      vmin=-18, vmax=18, shading='nearest', rasterized=True)
    for g in gap:
        a.axhline(g, color='k', lw=0.8, ls='--')
    a.text(15.5, numpy.mean(gap), 'gap', ha='right', va='center', fontsize=9)
    a.set_xscale('log'); a.xaxis.set_major_formatter(khz); a.xaxis.set_minor_formatter(mt.NullFormatter())
    a.set_xticks([3, 4, 6, 8, 10, 12, 16]); a.set_xlabel('Frequency (kHz)'); a.set_ylabel('Elevation (deg)')
    a.set_title('a  cue set, left ear, re base (right ear identical)', loc='left', fontsize=10)
    fig.colorbar(im, ax=a, label='dB')

    a = ax[0, 1]
    for name, mk in (('left', 'o'), ('right', 's')):
        for t in result['n1']['tracks'].get(name, []):
            a.plot(t['el'], t['cf'] / 1000, mk, ms=3.5, color='0.55')
    a.plot([], [], 'o', color='0.55', label='own notch tracks (o left, s right)')
    a.plot(els, notch_centre(els, p['n1_hz'], p['notch_offset_oct']) / 1000, '-', color='#6250d6',
           lw=2.5, label=f"synthetic notch (N1 {p['n1_hz']:.0f} Hz {p['notch_offset_oct']:+.2f} oct)")
    a.axhline(p['cutoff_hz'] / 1000, color='#c0632b', lw=1.2, ls=':', label=f"gated cutoff {p['cutoff_hz']:.0f} Hz")
    a.axvspan(*gap, color='0.9', zorder=0, label='gap (relative)')
    a.set_yscale('log'); a.yaxis.set_major_formatter(khz); a.yaxis.set_minor_formatter(mt.NullFormatter())
    a.set_yticks([4, 5, 6, 8, 10, 12, 16]); a.set_ylim(4, 16.5); a.set_xlim(-52, 52)
    a.set_xlabel('Elevation (deg)'); a.set_ylabel('Notch centre (kHz)')
    a.set_title('b  synthetic notch over own notch tracks', loc='left', fontsize=10); a.legend(fontsize=8, loc='upper left')

    a = ax[1, 0]
    i0 = int(numpy.argmin(numpy.abs(n_els))); j0 = int(numpy.argmin(numpy.abs(els)))
    keep = (freqs >= 200) & (freqs <= 20000)
    a.plot(freqs[keep] / 1000, own[i0, keep, 0], color='0.6', lw=1, label='own HRIR, 0 deg')
    a.plot(freqs[keep] / 1000, base[keep, 0], color='k', lw=1.5, label='base (own envelope, elevation mean)')
    a.plot(freqs[keep] / 1000, cue[j0, keep, 0], color='#6250d6', lw=1.2, label='cue, 0 deg')
    a.plot(freqs[keep] / 1000, gated[0, keep, 0], color='#c0632b', lw=1.2, label='gated')
    a.axvline(p['cutoff_hz'] / 1000, color='#c0632b', ls=':', lw=1)
    a.set_xscale('log'); a.xaxis.set_major_formatter(khz); a.xaxis.set_minor_formatter(mt.NullFormatter())
    a.set_xticks([0.2, 0.5, 1, 2, 4, 8, 16]); a.set_ylim(base[keep, 0].max() - 100, base[keep, 0].max() + 15)
    a.set_xlabel('Frequency (kHz)'); a.set_ylabel('dB'); a.legend(fontsize=8, loc='lower left')
    a.set_title('c  left ear at 0 deg', loc='left', fontsize=10)

    a = ax[1, 1]
    def level(arc):
        return numpy.array([10 * numpy.log10(numpy.sum(numpy.asarray(arc[i].data, float) ** 2, axis=0))
                            for i in range(arc.n_sources)])
    for arc, e, col, lab in ((native, n_els, '0.55', 'own'), (result['cue_arc'], els, '#6250d6', 'cue'),
                             (result['gated_arc'], els, '#c0632b', 'gated')):
        lv = level(arc)
        a.plot(e, lv[:, 0], '-o', ms=3, color=col, label=f'{lab} left'); a.plot(e, lv[:, 1], '--', color=col, label=f'{lab} right')
    a.axvspan(*gap, color='0.9', zorder=0)
    a.set_xlabel('Elevation (deg)'); a.set_ylabel('Broadband energy (dB, arbitrary ref)')
    a.set_title('d  level per elevation (before pyBinSim normalisation)', loc='left', fontsize=10); a.legend(fontsize=8, ncol=3)

    c = result.get('checks', {})
    fig.suptitle(f"{sid}: Exp 2 cue set -- notch {p['notch_hz_min']:.0f}-{p['notch_hz_max']:.0f} Hz, "
                 f"{p['notch_slope_oct_per_deg'] * 1000:.1f} milli-oct/deg, {p['notch_depth_db']:.0f} dB, "
                 f"FWHM {p['notch_fwhm_oct']} oct; gated stopband {max(c.get('gated_stopband_peak_re_passband_db', [numpy.nan])):.0f} dB "
                 f"at az 0, {c.get('gated_stopband_peak_db_all_directions', numpy.nan):.0f} dB over all directions",
                 x=0.01, ha='left', fontsize=11)
    fig.tight_layout()
    out_dir = Path(out_dir) if out_dir else results_dir(sid)
    path = out_dir / f'{sid}_synth_cue_qc.png'
    fig.savefig(path, dpi=150); plt.close(fig)
    print(f'wrote {path}')
    return path


def listening_examples(result, out_dir=None, level=70, rms_tilt=3, wav_rate=48000, seed=1):
    """Ripple stimulus (Exp 1 settings) through static HRIRs at az 0, headphone EQ not applied.

    <ID>_cue_sweep.wav    cue set, -50 -> +50 deg in 10 deg steps
    <ID>_own_sweep.wav    own HRTF, -37.5 -> +37.5 deg (its whole arc), same steps where possible
    <ID>_gated.wav        gated filter, 5 presentations
    One scale factor for all three files, so their loudness can be compared.
    """
    from hrtf_relearning.experiment.localization.localization_helpers.stimulus import make_rippled_pinknoise
    from scipy.signal import fftconvolve
    p = result['params']; sid = p['subject_id']; fs = int(p['samplerate'])
    slab.set_default_samplerate(fs)
    rng = numpy.random.default_rng(seed)
    gap = numpy.zeros((int(0.35 * fs), 2))

    def present(arc, targets):
        els = numpy.asarray(arc.sources.vertical_polar[:, 1], dtype=float)
        parts = []
        for t in targets:
            i = int(numpy.argmin(numpy.abs(els - t)))
            stim, _ = make_rippled_pinknoise(level=level, rms_tilt=rms_tilt, seed=int(rng.integers(1 << 30)))
            ir = numpy.asarray(arc[i].data, dtype=float)
            parts += [numpy.column_stack([fftconvolve(stim.data[:, 0], ir[:, ch]) for ch in (0, 1)]), gap]
        return numpy.concatenate(parts)

    sweeps = {'cue_sweep': present(result['cue_arc'], numpy.arange(-50, 51, 10)),
              'own_sweep': present(result['native'], numpy.arange(-37.5, 37.6, 12.5)),
              'gated': present(result['gated_arc'], [0] * 5)}
    peak = max(numpy.abs(x).max() for x in sweeps.values())
    out_dir = Path(out_dir) if out_dir else results_dir(sid)
    written = []
    for name, x in sweeps.items():
        snd = slab.Sound(0.5 * x / peak, samplerate=fs).resample(wav_rate)
        path = out_dir / f'{sid}_{name}.wav'
        snd.write(str(path)); written.append(path)
        print(f'wrote {path}')
    return written


# %% build the cue set for one listener, then QC figure + listening examples ------
if __name__ == '__main__':
    SUBJECT_ID = 'PF'
    result = build(SUBJECT_ID)
    qc_figure(result)
    listening_examples(result)
