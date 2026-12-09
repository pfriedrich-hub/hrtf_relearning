"""
Feature table for predicting donor-screen performance from acoustics.

One row per day-1 screen block (>= 17 trials) of every participant with a
150-trial native block. Acoustic features are computed with the project's own
donor_selection / vsi functions, on the TRAINED ear only (the composite carries
donor detail in one ear; the other ear has the listener's own envelope), and
compare the listener's own SOFA with the composite SOFA that was played.

Columns
-------
identifiers : subj, block, hrir, donor, trained_ear, n
targets     : eg_meas, pe_meas (screen, interaural polar, native mean offset removed),
              ret_meas = eg_meas / native_eg
context     : native_eg, native_pe
acoustics   (b = core 5657-11314 Hz, w = wide 5657-16000 Hz, and the four bands
             4-8, 6-10, 8-12, 10-16 kHz; 'detail' = cepstral residual at n_keep=4)
  r_match_<b>     mean over elevations of corr(own detail, composite detail) at the same elevation
  ridge_<b>       slope of the best-matching own-detail elevation on true elevation
  vsidis_<b>      VSI dissimilarity (Trapeau & Schoenwiesner 2016): RMS of
                  cross-correlation matrix (own x composite) minus own autocorrelation,
                  full DTF spectra, filterbank resolution
  peakr_<b>, isim_<b>   mean max cross-correlation / mean SD of cross-correlation columns
  detail_strength_donor, detail_strength_own   SD over directions of the in-band detail (core band)
  cue_gradient, cue_monotonicity, cue_decodability   cue_gradient() of the composite, trained ear
models      : bau_eg, bau_pe (Baumgartner 2014, S=0.7), bar_eg, bar_pe (Barumerli 2023),
              rei_eg, rei_pe (Reijniers 2025, ESC-50 prior, fitted noise)

Splits are cached per SOFA (cache/), rows are appended as they finish, so a run
that is stopped resumes where it left off. Run in the project venv.
"""

# %% config
import json
import pickle
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import slab

from hrtf_relearning.experiment.learning_transfer import donor_selection as ds
from hrtf_relearning.utils import paths

warnings.filterwarnings('ignore')
OUT_DIR = paths.ANALYSIS_RESULTS_DIR / 'donor_prediction'
CACHE = OUT_DIR / 'cache'
CACHE.mkdir(parents=True, exist_ok=True)
FEATURES_CSV = OUT_DIR / 'donor_features.csv'
MODEL_CSVS = {
    'bau': (paths.ANALYSIS_RESULTS_DIR / 'baumgartner_screen' / 'screen_predictions_baumgartner.csv', 'pe_predB', 'eg_predB', None),
    'bar': (paths.ANALYSIS_RESULTS_DIR / 'barumerli_screen' / 'screen_predictions_barumerli.csv', 'pe_pred', 'eg_pred', None),
    'rei': (paths.ANALYSIS_RESULTS_DIR / 'reijniers_screen' / 'screen_predictions_reijniers.csv', 'pe_pred', 'eg_pred',
            dict(prior='esc50', calib='fit')),
}
BANDS = {'core': ds.DEFAULT_BAND, 'wide': ds.RIDGE_BAND,
         '4_8': (4000, 8000), '6_10': (6000, 10000), '8_12': (8000, 12000), '10_16': (10000, 16000)}
MIN_SCREEN_TRIALS = 17


# %% helpers
def split_of(sofa_path):
    """median_plane_split, cached per file (keyed by name and modification time)."""
    key = CACHE / f'{sofa_path.stem}_{int(sofa_path.stat().st_mtime)}.pkl'
    if key.exists():
        return pickle.loads(key.read_bytes())
    sp = ds.median_plane_split(slab.HRTF(str(sofa_path)))
    key.write_bytes(pickle.dumps(sp))
    return sp


def lat_pol(az, el):
    a, e = np.radians(az), np.radians(el)
    x, y, z = np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)
    return np.degrees(np.arcsin(np.clip(y, -1, 1))), np.degrees(np.arctan2(z, x))


def polar_tr(block):
    a = np.asarray([t for t in block['data'] if t], dtype=float).reshape(-1, 2, 2)
    return lat_pol(a[:, 0, 0], a[:, 0, 1])[1], lat_pol(a[:, 1, 0], a[:, 1, 1])[1]


def behaviour(block, offset):
    pr, pt = polar_tr(block)
    pr = pr - offset
    e = np.abs(pr - pt)
    return float(np.polyfit(pt, pr, 1)[0]), float(e[e <= 90].mean()), len(pt)


def acoustic_features(own, comp, ear):
    f, el = own['freqs'], own['elevations']
    row = {}
    for name, band in BANDS.items():
        od, cd = ds._reduce(own[ear]['detail'], f, band), ds._reduce(comp[ear]['detail'], f, band)
        of, cf = ds._reduce(own[ear]['full'], f, band), ds._reduce(comp[ear]['full'], f, band)
        md, mf = ds.matrix_metrics(od, cd, el), ds.matrix_metrics(of, cf, el)
        row[f'r_match_{name}'] = float(np.mean(np.diag(ds._correlate(od, cd))))
        row[f'ridge_{name}'] = md['ridge_slope']
        row[f'vsidis_{name}'] = mf['vsi_dissimilarity']
        row[f'peakr_{name}'] = mf['peak_r']
        row[f'isim_{name}'] = mf['i_sim']
    row['detail_strength_donor'] = ds.detail_strength(comp, ear=ear)
    row['detail_strength_own'] = ds.detail_strength(own, ear=ear)
    cg = ds.cue_gradient(comp, ear=ear)
    row.update(cue_gradient=cg['gradient'], cue_monotonicity=cg['monotonicity'],
               cue_decodability=cg['decodability'])
    return row


# %% build (resumes: rows already in donor_features.csv are skipped)
done = set(pd.read_csv(FEATURES_CSV).block) if FEATURES_CSV.exists() else set()
for subj_dir in sorted(paths.RESULTS_DIR.iterdir()):
    s = subj_dir.name
    js, own_sofa = subj_dir / f'{s}.json', paths.SOFA_DIR / s / f'{s}.sofa'
    if not js.exists() or not own_sofa.exists():
        continue
    loc = json.loads(js.read_text()).get('localization', {})
    n = lambda b: len([t for t in b['data'] if t])
    native = [b for b in loc.values() if b.get('phase') == 'native' and n(b) == 150]
    screens = [(k, b) for k, b in loc.items() if b.get('phase') == 'screen' and n(b) >= MIN_SCREEN_TRIALS
               and k not in done]
    if not native or not screens:
        continue
    pr, pt = polar_tr(native[0])
    offset = float(np.mean(pr - pt))
    native_eg, native_pe, _ = behaviour(native[0], offset)
    own = split_of(own_sofa)
    rows = []
    for name, b in screens:
        comp_sofa = paths.SOFA_DIR / s / f"{b['hrir']}.sofa"
        if not comp_sofa.exists():
            print('missing', comp_sofa.name)
            continue
        ear = 'right' if b['hrir'].endswith('_right') else 'left'
        eg, pe, nt = behaviour(b, offset)
        rows.append(dict(subj=s, block=name, hrir=b['hrir'], trained_ear=ear, n=nt,
                         donor=re.search(r'donor_(.+?)_env', b['hrir']).group(1).replace('pilot/', ''),
                         eg_meas=eg, pe_meas=pe, ret_meas=eg / native_eg if native_eg > 0.1 else np.nan,
                         native_eg=native_eg, native_pe=native_pe,
                         **acoustic_features(own, split_of(comp_sofa), ear)))
    if rows:
        pd.DataFrame(rows).to_csv(FEATURES_CSV, mode='a', header=not FEATURES_CSV.exists(), index=False)
        print(s, len(rows), 'blocks')


# %% attach the three models' predictions
F = pd.read_csv(FEATURES_CSV).drop_duplicates('block', keep='last')
for tag, (csv, pe_col, eg_col, sel) in MODEL_CSVS.items():
    if not csv.exists():
        print('no predictions for', tag)
        continue
    M = pd.read_csv(csv)
    if sel:
        for k, v in sel.items():
            M = M[M[k] == v]
    M = M[['block', eg_col, pe_col]].rename(columns={eg_col: f'{tag}_eg', pe_col: f'{tag}_pe'})
    F = F.drop(columns=[c for c in (f'{tag}_eg', f'{tag}_pe') if c in F]).merge(M, on='block', how='left')
F.to_csv(FEATURES_CSV, index=False)
print(len(F), 'blocks,', F.subj.nunique(), 'participants;', F.columns.size, 'columns')
print(F.isna().sum()[F.isna().sum() > 0].to_dict())
