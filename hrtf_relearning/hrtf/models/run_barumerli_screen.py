"""
Barumerli et al. (2023) Bayesian localization model on the learning_transfer donor screens.

Question: does a listener model, calibrated on each participant's OWN-HRTF (native)
block, predict how they localize with each donor composite in the day-1 screen?

Model: `bayesian_listener` (PyPI, Barumerli's reference implementation of
Barumerli et al. 2023, Acta Acustica 7:12; validated in Barumerli et al. 2026,
arXiv 2606.24367). Magnitude-profile features (ITD, ILD, 28 gammatone bands per
ear, 0.7-18 kHz), Gaussian feature noise, Gaussian elevation prior, MAP decision,
von Mises-Fisher motor noise.

How it is applied here (choices made for this data, not part of the package):
- Template = the participant's own SOFA on its MEASURED grid (475 directions,
  az +-50, el +-37.5). No spherical-harmonic interpolation: the grid is frontal
  only, and interpolating it onto a full sphere would be extrapolation.
- Target = the donor composite at each trial's target direction, convolved with
  that trial's logged ripple envelope (stimulus.shape_from_coefficients); the
  template assumes the expected (unrippled) source.
- Both sets are divided by their own global peak before feature extraction
  (`reference='none'` after manual division), so a level offset between files
  does not read as a spectral difference.
- Fit per participant on the first 150-trial native block, two stages as in the
  package: (1) motor noise from lateral responses, (2) sigma_mon and the
  elevation prior by maximum likelihood (BADS). sigma_itd = 0.569, sigma_ild = 1 dB
  fixed.
- Responses are shifted by the participant's native-block mean elevation error
  (laser/pose offset) before fitting and before scoring the screens.
- Metrics in interaural polar coordinates: PE = mean absolute local polar error,
  EG = OLS slope of response on target polar angle.

Environment: run in a SEPARATE venv. bayesian_listener does not pin pyfar and the
project pins pyfar < 0.8, so installing it into the project venv can break the
recording pipeline. E.g. from the repo root:
    uv venv .venv-models
    uv pip install --python .venv-models bayesian_listener h5py pandas matplotlib
This script imports nothing from hrtf_relearning, for the same reason.

Run time: ~4-5 min per participant for the fit (cached per participant, so a
crash or a rerun only redoes what is missing), seconds for the predictions.
Set N_JOBS to fit several participants in parallel.
"""

# %% config
import json
import os
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pyfar as pf
from scipy.fftpack import idct

from bayesian_listener import BayesianListener, utils, fitting
from bayesian_listener.auditory_representation import Barumerli2023

PKG_ROOT = Path(__file__).resolve().parents[2]          # .../hrtf_relearning (package root)
DATA_DIR = PKG_ROOT / 'data'
SOFA_DIR = DATA_DIR / 'hrtf' / 'sofa'
RESULTS_DIR = DATA_DIR / 'results'
OUT_DIR = PKG_ROOT / 'analysis_results' / 'barumerli_screen'
FIT_DIR = OUT_DIR / 'fits'
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIT_DIR.mkdir(parents=True, exist_ok=True)

FS = 48828.0
REPS_FIT = 100          # Monte Carlo repetitions per trial in the likelihood
REPS_PRED = 200         # repetitions per trial for the screen predictions
MIN_SCREEN_TRIALS = 17  # drops aborted screen fragments
N_JOBS = int(os.environ.get('N_JOBS', 1))  # >1 fits participants in parallel (joblib)
SEED = 1

# ripple envelope axis, copied from experiment/localization/localization_helpers/stimulus.py
SHAPE_FLO, SHAPE_FHI, SHAPE_N = 500.0, 16000.0, 128


# %% helpers
def load_sofa(path):
    with h5py.File(path, 'r') as h:
        return h['Data.IR'][:], h['SourcePosition'][:]


def coords_sofa(az_sofa_deg, el_deg):
    az = np.atleast_1d(np.asarray(az_sofa_deg, dtype=float))
    el = np.atleast_1d(np.asarray(el_deg, dtype=float))
    return pf.Coordinates.from_spherical_elevation(np.deg2rad(az), np.deg2rad(el), np.ones(az.size))


def features(ir, az_sofa, el, norm):
    """Barumerli2023 features of `ir` (n, 2, N), level referenced to `norm`."""
    c = coords_sofa(az_sofa, el)
    itd, ild, spec, freqs = utils.compute_features(ir / norm, c, int(FS), reference='none')
    return Barumerli2023(coords=c, itd=itd, ild=ild, spectral_cues=spec, freqs=freqs)


def subset(rep, idx):
    c = rep.coords
    return Barumerli2023(coords=coords_sofa(np.rad2deg(c.azimuth[idx]), np.rad2deg(c.elevation[idx])),
                         itd=rep.itd[idx], ild=rep.ild[idx],
                         spectral_cues=rep.spectral_cues[idx], freqs=rep.freqs)


def ripple_fir(coeffs, n=1024):
    """Linear-phase FIR of the trial's ripple envelope (stimulus.shape_from_coefficients)."""
    c = np.zeros(SHAPE_N)
    c[:len(coeffs)] = coeffs
    shape = idct(c, type=2, norm='ortho')
    shape -= shape.mean()
    fr = np.logspace(np.log10(SHAPE_FLO), np.log10(SHAPE_FHI), SHAPE_N)
    f = np.fft.rfftfreq(n, 1 / FS)
    g = 10 ** (np.interp(np.clip(f, SHAPE_FLO, SHAPE_FHI), fr, shape) / 20)
    return np.roll(np.fft.irfft(g, n), n // 2) * np.hanning(n)


def lat_pol(az_exp, el):
    """Interaural lateral (+ = right) and polar angle, deg; az_exp in experiment convention."""
    a, e = np.radians(az_exp), np.radians(el)
    x, y, z = np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)
    return np.degrees(np.arcsin(np.clip(y, -1, 1))), np.degrees(np.arctan2(z, x))


def trials_table(block):
    a = np.asarray([t for t in block['data'] if t], dtype=float).reshape(-1, 2, 2)
    return pd.DataFrame(dict(azi_response=a[:, 0, 0], ele_response=a[:, 0, 1],
                             azi_target=a[:, 1, 0], ele_target=a[:, 1, 1]))


def to_sofa_obs(T, el_off):
    """Experiment convention (+az = right) -> SOFA convention (+az = left); remove offset."""
    o = T.copy()
    o['azi_response'] = (-T.azi_response) % 360
    o['azi_target'] = (-T.azi_target) % 360
    o['ele_response'] = T.ele_response - el_off
    return o


def blocks_of(subj):
    d = json.loads((RESULTS_DIR / subj / f'{subj}.json').read_text())
    loc = d['localization']
    n = lambda b: len([t for t in b['data'] if t])
    native = [(k, b) for k, b in loc.items() if b.get('phase') == 'native' and n(b) == 150][:1]
    screens = [(k, b) for k, b in loc.items()
               if b.get('phase') == 'screen' and n(b) >= MIN_SCREEN_TRIALS]
    return native, screens


def participants():
    out = []
    for p in sorted(RESULTS_DIR.iterdir()):
        js = p / f'{p.name}.json'
        if not js.exists() or not (SOFA_DIR / p.name / f'{p.name}.sofa').exists():
            continue
        native, screens = blocks_of(p.name)
        if native and screens:
            out.append(p.name)
    return out


def own_model(subj):
    ir, sp = load_sofa(SOFA_DIR / subj / f'{subj}.sofa')
    model = BayesianListener(str(SOFA_DIR / subj / f'{subj}.sofa'))
    model.target = features(ir, sp[:, 0], sp[:, 1], np.abs(ir).max())
    model.compute_template(interpolation=None, use_cache=False)
    return model


def fit_native(subj):
    """Two-stage fit on the native block; cached to fits/<subj>.json."""
    cache = FIT_DIR / f'{subj}.json'
    if cache.exists():
        return json.loads(cache.read_text())
    from pybads import BADS
    t0 = time.time()
    native, _ = blocks_of(subj)
    T = trials_table(native[0][1])
    el_off = float((T.ele_response - T.ele_target).mean())
    obs = to_sofa_obs(T, el_off)
    model = own_model(subj)

    tc = coords_sofa(obs.azi_target.values, obs.ele_target.values)
    gi = model.template.coords.find_nearest(tc)[0][0]
    uniq, inv = np.unique(gi, return_inverse=True)
    tpl = model.template.coords
    stage1 = fitting.estimate_motor_noise(
        model, obs, coords_sofa(np.rad2deg(tpl.azimuth[uniq]), np.rad2deg(tpl.elevation[uniq])),
        num_repetitions=200)
    kappa = float(stage1['kappa_motor'])
    targets = subset(model.template, uniq)
    resp = coords_sofa(obs.azi_response.values, obs.ele_response.values)

    def nll(x):   # x = [log sigma_mon, log tau_prior]
        np.random.seed(SEED)
        return fitting.negloglik(model, targets, resp, inv,
                                 np.array([0.0, x[0], np.log(kappa), x[1]]),
                                 num_repetitions=REPS_FIT)

    lb = np.array([np.log(0.5), np.log(1 / 300 ** 2)])
    ub = np.array([np.log(40.0), np.log(1 / 5 ** 2)])
    plb = np.array([np.log(2.0), np.log(1 / 150 ** 2)])
    pub = np.array([np.log(20.0), np.log(1 / 15 ** 2)])
    x0 = np.array([np.log(8.0), np.log(1 / 40 ** 2)])
    res = BADS(nll, x0, lb, ub, plb, pub, options={'tol_mesh': 1e-2, 'display': 'off'}).optimize()
    sigma_prior = float(1 / np.sqrt(np.exp(res['x'][1])))
    fit = dict(subj=subj, native_block=native[0][0], el_offset=el_off,
               sigma_motor=float(stage1['sigma_motor']), kappa_motor=kappa,
               sigma_spectral=float(np.exp(res['x'][0])), sigma_prior=sigma_prior,
               prior_at_bound=bool(sigma_prior < 5.1 or sigma_prior > 295),
               nll=float(res['fval']), n_trials=int(len(T)), seconds=round(time.time() - t0))
    cache.write_text(json.dumps(fit, indent=1))
    return fit


def measured(block, el_off):
    T = trials_table(block)
    _, pr = lat_pol(T.azi_response.values, T.ele_response.values - el_off)
    _, pt = lat_pol(T.azi_target.values, T.ele_target.values)
    e = pr - pt
    return dict(pe_meas=float(np.abs(e[np.abs(e) <= 90]).mean()),
                eg_meas=float(np.polyfit(pt, pr, 1)[0]), n=int(len(T)))


def predict(model, subj, block, use_ripple=True):
    ir_c, sp_c = load_sofa(SOFA_DIR / subj / f"{block['hrir']}.sofa")
    T = trials_table(block)
    az_s = (-T.azi_target.values) % 360
    gi = coords_sofa(sp_c[:, 0], sp_c[:, 1]).find_nearest(coords_sofa(az_s, T.ele_target.values))[0][0]
    irs = ir_c[gi].copy()
    if use_ripple:
        for k, sp in enumerate(block['stim_params'][:len(T)]):
            h = ripple_fir(sp['coeffs'])
            irs[k] = np.stack([np.convolve(irs[k, ch], h)[len(h) // 2: len(h) // 2 + irs.shape[-1]]
                               for ch in (0, 1)])
    model.target = features(irs, sp_c[gi, 0], sp_c[gi, 1], np.abs(ir_c).max())
    est = model.estimate(model.infer(repetitions=REPS_PRED, seed=SEED), seed=SEED)
    az_e = (-np.rad2deg(est.azimuth) + 180) % 360 - 180
    _, pol_e = lat_pol(az_e, np.rad2deg(est.elevation))
    _, pol_t = lat_pol(T.azi_target.values, T.ele_target.values)
    return dict(pe_pred=float(np.abs(pol_e - pol_t[:, None]).mean()),
                eg_pred=float(np.polyfit(pol_t, pol_e.mean(1), 1)[0]))


# %% fit every participant on the native block (cached; rerun resumes)
SUBJECTS = participants()
print(len(SUBJECTS), 'participants:', ' '.join(SUBJECTS))
if N_JOBS > 1:
    from joblib import Parallel, delayed
    FITS = Parallel(n_jobs=N_JOBS, verbose=5)(delayed(fit_native)(s) for s in SUBJECTS)
else:
    FITS = []
    for s in SUBJECTS:
        FITS.append(fit_native(s))
        f = FITS[-1]
        print(f"{s}: motor {f['sigma_motor']:.1f} deg, sigma_mon {f['sigma_spectral']:.2f} dB, "
              f"prior {f['sigma_prior']:.1f} deg{' (AT BOUND)' if f['prior_at_bound'] else ''}, "
              f"{f['seconds']} s")
FITS = pd.DataFrame(FITS).set_index('subj')
FITS.to_csv(OUT_DIR / 'native_fits.csv')


# %% predict native + screen blocks
rows = []
for s in SUBJECTS:
    f = FITS.loc[s]
    model = own_model(s)
    model.parameters = dict(sigma_itd=0.569, sigma_ild=1.0, sigma_spectral=f.sigma_spectral,
                            sigma_prior=f.sigma_prior, kappa_motor=f.kappa_motor)
    native, screens = blocks_of(s)
    for name, b in native + screens:
        rows.append(dict(subj=s, block=name, phase=b['phase'], hrir=b['hrir'],
                         **measured(b, f.el_offset), **predict(model, s, b)))
    print(s, 'done')
PRED = pd.DataFrame(rows)
PRED.to_csv(OUT_DIR / 'screen_predictions_barumerli.csv', index=False)


# %% summary: does the model predict the screens?
from scipy.stats import pearsonr, spearmanr

SC = PRED[PRED.phase == 'screen'].copy()
for m in ('eg', 'pe'):
    rho, p = spearmanr(SC[f'{m}_pred'], SC[f'{m}_meas'])
    xw = SC[f'{m}_pred'] - SC.groupby('subj')[f'{m}_pred'].transform('mean')
    yw = SC[f'{m}_meas'] - SC.groupby('subj')[f'{m}_meas'].transform('mean')
    rw, pw = pearsonr(xw, yw)
    bias = (SC[f'{m}_pred'] - SC[f'{m}_meas']).mean()
    print(f'{m.upper()}: across blocks rho = {rho:.2f} (p = {p:.3g}); '
          f'within participants r = {rw:.2f} (p = {pw:.3g}); mean pred - meas = {bias:+.2f}')
hits, chance = 0, 0.0
for s, g in SC.groupby('subj'):
    if len(g) >= 3:
        hits += int(g.eg_pred.idxmax() == g.eg_meas.idxmax())
        chance += 1 / len(g)
print(f'best-EG donor picked: {hits} of {SC.groupby("subj").size().ge(3).sum()} '
      f'participants (chance {chance:.1f})')
print(len(SC), 'screen blocks,', SC.subj.nunique(), 'participants;',
      int(FITS.prior_at_bound.sum()), 'fits with the prior at a bound')


# %% figure: predicted vs measured
import matplotlib.pyplot as plt

# Methods:
# 1. Day-1 donor-screen blocks (ripple stimulus) of every participant with a native block.
# 2. Barumerli et al. (2023) model (bayesian_listener), fitted per participant on the native block.
# 3. Own SOFA as template on its measured grid; donor composite with each trial's ripple as target.
# 4. Responses shifted by the native-block mean elevation error; EG = slope of response on
#    target polar angle, PE = mean absolute local polar error; one point per screen block.
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.5))
for ax, m, lab in ((axs[0], 'eg', 'elevation gain'), (axs[1], 'pe', 'polar error (deg)')):
    lo = min(SC[f'{m}_pred'].min(), SC[f'{m}_meas'].min())
    hi = max(SC[f'{m}_pred'].max(), SC[f'{m}_meas'].max())
    ax.plot([lo, hi], [lo, hi], color='0.6', lw=0.8, ls='--', zorder=0)
    ax.scatter(SC[f'{m}_pred'], SC[f'{m}_meas'], s=12, alpha=0.6, lw=0)
    ax.set_xlabel(f'Predicted {lab}')
    ax.set_ylabel(f'Measured {lab}')
    ax.set_title(f"rho = {spearmanr(SC[f'{m}_pred'], SC[f'{m}_meas'])[0]:.2f}", loc='left')
xw = SC.eg_pred - SC.groupby('subj').eg_pred.transform('mean')
yw = SC.eg_meas - SC.groupby('subj').eg_meas.transform('mean')
axs[2].axhline(0, color='0.85', lw=0.6)
axs[2].axvline(0, color='0.85', lw=0.6)
axs[2].scatter(xw, yw, s=12, alpha=0.6, lw=0)
axs[2].set_xlabel('Predicted gain (centred)')
axs[2].set_ylabel('Measured gain (centred)')
axs[2].set_title(f'within participants r = {pearsonr(xw, yw)[0]:.2f}', loc='left')
for ax in axs:
    ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout()
fig.savefig(OUT_DIR / 'barumerli_screen_prediction.png', dpi=300)
plt.show()
