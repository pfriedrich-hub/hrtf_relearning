"""
binsim_db.py -- one pyBinSim database for Exp 2 training: cue set, gated set, masker channel.

The cue set is built exactly as every Exp 1 database is (hrtf2binsim: headphone
filter, reverb, ONE normalisation factor for the whole set). The gated set and
the masker filters are then added to the same MAT file with the SAME factor, so
switching between cue and gated never changes level for any reason other than
the removed band, and the masker sits at the level it was designed for.

Rows added (pyBinSim key = 15 values; the last three are "custom", see gap.py):

  DS  az, el, custom (1,0,0)    gated filter for every direction of the cue set
  DS  0, 0,   custom (2,0,0)    masker ON: a pass-through (unit impulse at the cue
                                set's onset, both ears) x the normalisation factor
  DS  0, 0,   custom (3,0,0)    masker OFF: all zeros
  LR  0, 0,   custom (2,0,0)    no reverb for the masker channel: all zeros

The training settings file is switched to maxChannels 2 (channel 0 = target,
channel 1 = masker, the second channel of every pulse file). The test settings
are left as hrtf2binsim wrote them.

Also writes <name>_ld_database.json next to the MAT: keys, factor, onset,
masker edge and level ratio -- what Training_AR's Exp 2 hooks read.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy
import slab
from scipy.io import loadmat, savemat

from hrtf_relearning.experiment.linear_decoder import gap, synth_cue
from hrtf_relearning.hrtf.binsim.hrtf2binsim import hrtf2binsim
from hrtf_relearning.hrtf.binsim.hrir2mat import read_level_info
from hrtf_relearning.hrtf.modify.edge_shift import read_modification_params
from hrtf_relearning.hrtf.modify.synth_spectral_features import find_ir_onsets
from hrtf_relearning.utils import paths

logger = logging.getLogger(__name__)

TRAINING_STIM_LEVEL = 77          # dB, Training_AR _write_stimulus pinknoise level
PULSE_S = 0.15                    # s, Training_AR PULSE_MAX_BURST (for the level ratio)


def names(subject_id):
    return f'{subject_id}_ld_cue', f'{subject_id}_ld_gated'


def hrir_settings(subject_id, hp='DT990', reverb=True, drr=20, convolution='cuda',
                  storage='cuda', target_samplerate=None):
    """hrtf2binsim settings for the Exp 2 training database (binaural, as Exp 1 otherwise)."""
    cue, _ = names(subject_id)
    return dict(name=cue, subject_id=subject_id, ear=None, reverb=reverb, drr=drr,
                hp_filter=True, hp=hp, convolution=convolution, storage=storage,
                target_samplerate=target_samplerate)


def _rows_from_mat(mat_path):
    """Existing rows as plain tuples, in write_filters' layout."""
    f = loadmat(mat_path)['filters']
    rows = []
    for i in range(f.shape[1]):
        r = f[0, i]
        rows.append((str(numpy.squeeze(r['type'])),
                     numpy.asarray(r['listenerOrientation'], numpy.float32).ravel(),
                     numpy.asarray(r['listenerPosition'], numpy.float32).ravel(),
                     numpy.asarray(r['sourceOrientation'], numpy.float32).ravel(),
                     numpy.asarray(r['sourcePosition'], numpy.float32).ravel(),
                     numpy.asarray(r['custom'], numpy.float32).ravel(),
                     numpy.asarray(r['filter'], numpy.float32)))
    return rows


def _write_rows(rows, mat_path):
    dtype = numpy.dtype([('type', 'U2'), ('listenerOrientation', 'O'), ('listenerPosition', 'O'),
                         ('sourceOrientation', 'O'), ('sourcePosition', 'O'), ('custom', 'O'),
                         ('filter', 'O')])
    out = numpy.zeros((1, len(rows)), dtype=dtype)
    for i, r in enumerate(rows):
        for name, value in zip(dtype.names, r):
            out[0, i][name] = value
    savemat(mat_path, {'filters': out}, do_compression=True)


def _training_source(samplerate, rng):
    """One training pulse as Training_AR writes it (ripple, rms_tilt 3), 1-D."""
    from hrtf_relearning.experiment.localization.localization_helpers.stimulus import (
        draw_ripple_shape, apply_spectral_shape)
    slab.set_default_samplerate(samplerate)
    coeffs, _ = draw_ripple_shape(rms_tilt=3.0, rms_cue=0.0)
    s = apply_spectral_shape(slab.Sound.pinknoise(PULSE_S, level=TRAINING_STIM_LEVEL), coeffs)
    return s.ramp(duration=0.005).data[:, 0]


def build(subject_id, overwrite=True, **settings):
    """Build <ID>_ld_cue in data/hrtf/binsim/ with the gated and masker rows added."""
    cue_name, gated_name = names(subject_id)
    hs = hrir_settings(subject_id, **settings)
    cue = hrtf2binsim(hs, overwrite=overwrite, build=True)          # the Exp 1 way
    gated = hrtf2binsim(dict(hs, name=gated_name), build=False)     # same in-memory chain
    gated.name = gated_name
    vp_c, vp_g = cue.sources.vertical_polar, gated.sources.vertical_polar
    if vp_c.shape != vp_g.shape or not numpy.allclose(vp_c, vp_g):
        raise ValueError(f'{cue_name} and {gated_name} do not have the same directions')

    base_dir = paths.BINSIM_DIR / cue.name
    mat_path = base_dir / f'{cue.name}_filters.mat'
    info = read_level_info(cue.name)
    g = float(info['norm_gain'])
    rows = _rows_from_mat(mat_path)
    n_ds = sum(r[0] == 'DS' for r in rows)
    lr = [r for r in rows if r[0] == 'LR']
    z3 = numpy.zeros(3, numpy.float32)

    # gated filters: same directions, custom (1,0,0), same factor
    for i in range(gated.n_sources):
        az, el, _ = vp_g[i]
        rows.append(('DS', z3, z3, z3, numpy.array([az, el, 0.0], numpy.float32),
                     numpy.array(gap.CUSTOM_GATED, numpy.float32),
                     (numpy.asarray(gated[i].data) * g).astype(numpy.float32)))

    # masker channel: pass-through at the cue set's frontal onset, and silence
    n_taps = cue[0].data.shape[0]
    front = int(numpy.argmin(numpy.hypot((vp_c[:, 0] + 180) % 360 - 180, vp_c[:, 1])))
    onset = int(find_ir_onsets(numpy.asarray(cue[front].data, float)).min())
    passthrough = numpy.zeros((n_taps, 2), numpy.float32); passthrough[onset] = g
    rows.append(('DS', z3, z3, z3, z3.copy(), numpy.array(gap.CUSTOM_MASKER_ON, numpy.float32), passthrough))
    rows.append(('DS', z3, z3, z3, z3.copy(), numpy.array(gap.CUSTOM_MASKER_OFF, numpy.float32),
                 numpy.zeros((n_taps, 2), numpy.float32)))
    if lr:
        rows.append(('LR', z3, z3, z3, z3.copy(), numpy.array(gap.CUSTOM_MASKER_ON, numpy.float32),
                     numpy.zeros_like(lr[0][6])))
    _write_rows(rows, mat_path)

    # training settings: two convolver channels
    tr = base_dir / f'{cue.name}_training_settings.txt'
    text = tr.read_text()
    if 'maxChannels 1' in text:
        tr.write_text(text.replace('maxChannels 1', 'maxChannels 2'))
    block = int([l.split()[1] for l in tr.read_text().splitlines() if l.startswith('blockSize')][0])

    # masker level: rms(masker) / rms(source pulse), from the az-0 gap filters
    p = read_modification_params(paths.SOFA_DIR / subject_id / f'{cue_name}.sofa') or {}
    els = vp_c[:, 1]
    az0 = numpy.isclose((vp_c[:, 0] + 180) % 360 - 180, 0, atol=1e-3)
    sel = numpy.flatnonzero(az0 & (els > gap.GAP[0]) & (els < gap.GAP[1]))
    rng = numpy.random.default_rng(0)
    ratio = gap.masker_rms_ratio(numpy.stack([numpy.asarray(cue[i].data) for i in sel]),
                                 cue.samplerate, float(p['cutoff_hz']),
                                 lambda: _training_source(cue.samplerate, rng))
    edge = float(p.get('cutoff_hz', numpy.nan)) * 2 ** -float(p.get('transition_oct', 0.25))
    meta = {
        'name': cue.name, 'subject_id': subject_id, 'gated_sofa': gated_name,
        'norm_gain': g, 'samplerate': float(cue.samplerate), 'n_taps': n_taps,
        'block_size': block, 'block_ms': 1000 * block / float(cue.samplerate),
        'n_directions': int(cue.n_sources), 'rows': {'cue_ds': n_ds, 'gated_ds': int(gated.n_sources),
                                                    'masker_ds': 2, 'masker_lr': int(bool(lr))},
        'custom': {'cue': gap.CUSTOM_CUE, 'gated': gap.CUSTOM_GATED,
                   'masker_on': gap.CUSTOM_MASKER_ON, 'masker_off': gap.CUSTOM_MASKER_OFF},
        'channels': {'target': gap.TARGET_CHANNEL, 'masker': gap.MASKER_CHANNEL},
        'masker_onset_samples': onset,
        'masker_edge_hz': edge, 'masker_db_re_removed': gap.MASKER_DB,
        'masker_rms_per_source_rms': ratio,
        'gap': list(gap.GAP), 'cutoff_hz': p.get('cutoff_hz'),
    }
    (base_dir / f'{cue.name}_ld_database.json').write_text(json.dumps(meta, indent=2))
    logger.info('Exp 2 database %s: %d cue + %d gated DS rows, factor %.4f, masker ratio %.3f',
                cue.name, n_ds, gated.n_sources, g, ratio)
    return cue, meta


def training_hrir(subject_id, build=True, **settings):
    """What Training_AR (Exp 2 mode) loads: (cue HRIR, database metadata).

    build=True in the parent process (re-)builds the database; spawned workers
    re-import the module with build=False and only reconstruct the in-memory
    HRIR, exactly as hrtf2binsim(build=False) does for Exp 1.
    """
    if build:
        return globals()['build'](subject_id, **settings)
    hs = hrir_settings(subject_id, **settings)
    cue = hrtf2binsim(hs, build=False)
    meta = json.loads((paths.BINSIM_DIR / cue.name / f'{cue.name}_ld_database.json').read_text())
    return cue, meta


def check(subject_id):
    """Read the MAT back: keys unique, one factor, gated vs cue level, masker rows."""
    cue_name, _ = names(subject_id)
    base_dir = paths.BINSIM_DIR / cue_name
    rows = _rows_from_mat(base_dir / f'{cue_name}_filters.mat')
    meta = json.loads((base_dir / f'{cue_name}_ld_database.json').read_text())
    keys = [(r[0], tuple(numpy.round(r[4], 2)), tuple(r[5])) for r in rows if r[0] in ('DS', 'LR')]
    dup = len(keys) - len(set(keys))
    ds = [r for r in rows if r[0] == 'DS']
    by = {}
    for r in ds:
        by.setdefault(tuple(r[5]), []).append(r)
    def level(rs):
        return numpy.array([10 * numpy.log10(numpy.sum(r[6].astype(float) ** 2, axis=0)) for r in rs])
    cue_lv, gat_lv = level(by[tuple(map(float, gap.CUSTOM_CUE))]), level(by[tuple(map(float, gap.CUSTOM_GATED))])
    on = by[tuple(map(float, gap.CUSTOM_MASKER_ON))][0][6]; off = by[tuple(map(float, gap.CUSTOM_MASKER_OFF))][0][6]
    out = dict(duplicate_keys=dup, n_cue=len(by[tuple(map(float, gap.CUSTOM_CUE))]),
               n_gated=len(by[tuple(map(float, gap.CUSTOM_GATED))]),
               gated_re_cue_db=[float(x) for x in (gat_lv - cue_lv).mean(0)],
               masker_on_peak=float(on.max()), masker_on_equals_factor=bool(numpy.isclose(on.max(), meta['norm_gain'])),
               masker_off_all_zero=bool(not off.any()),
               lr_rows=[tuple(r[5]) for r in rows if r[0] == 'LR'],
               hp_rows=sum(r[0] == 'HP' for r in rows),
               block_ms=meta['block_ms'], masker_ratio=meta['masker_rms_per_source_rms'])
    return out


# %% build and check the Exp 2 training database for one listener ------------
if __name__ == '__main__':
    SUBJECT_ID = 'PF'
    build(SUBJECT_ID)
    print(check(SUBJECT_ID))
