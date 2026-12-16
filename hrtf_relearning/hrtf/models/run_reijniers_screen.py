"""
Reijniers et al. (2025) ideal observer with an unknown source spectrum, on the
learning_transfer donor screens.

Reijniers J, McLachlan G, Partoens B, Peremans H (2025). Ideal-observer model of
human sound localization of sources with unknown spectrum. Sci Rep 15:7289.
doi:10.1038/s41598-025-91001-3. No reference code was released; implemented from
the paper and its Supplementary Information (SI), equation numbers below are the SI's.

Model, as in the paper (binaural spectral-gradient variant, their best):
- 30 frequency channels: adjacent, non-overlapping rectangular bands of width
  ERB(f) starting at 300 Hz (SI Eq. 7; first band 300-357.08 Hz), up to ~12 kHz.
  X_l, X_r = log-magnitude (dB) per channel.
- Input X = [ITD, ILD, dX_l, dX_r] (SI Eq. 14): ITD in jnd units via
  (1/b) [log(a + b ITD) - log(a)], a = 32.5 us, b = 0.095 (SI Eq. 5-6);
  ILD = mean(X_l - X_r) (Eq. 15); dX = X_i - X_{i-1} (Eq. 16, matrix M).
- Likelihood N(T(theta), Sigma) (Eq. 11), template
  T = [ITD, ILD, dH_l + dS^, dH_r + dS^] (Eq. 18), covariance (Eq. 19)
      diag(sigma_ITD^2, 2 sigma_e^2 / N, [[Sde + SdS, SdS], [SdS, Sde + SdS]])
  with Sde = sigma_e^2 M M^T, SdS = M Sigma_S M^T, dS^ = M S^ (Eq. 20).
  sigma_ITD = 0.569 jnd, sigma_e = 3.5 dB (SI 1.3.1, 1.3.3).
- Uniform spatial prior, maximum-posterior decision; Monte Carlo trials draw the
  measurement noise only (source part of Sigma set to zero, main text Methods).

Choices made here (not in the paper):
- Template = the participant's own SOFA on its measured frontal grid
  (475 directions); target = the donor composite at each trial's direction,
  filtered by that trial's ACTUAL source (pink noise x the logged ripple).
- Two source priors (S^, Sigma_S):
    'ripple' - this study's stimulus ensemble (pink noise x rms_tilt=3 DCT
               envelope), 20000 draws of the generator (copied from stimulus.py).
    'esc50'  - the paper's generic prior from 0.2-s chunks of ESC-50, downloaded
               once to ESC50_DIR (~600 MB). Chunks more than 60 dB below their
               file's loudest chunk are dropped (ESC-50 pads clips with digital
               silence; my choice, the paper does not say).
- Motor scatter (absent in the paper): von Mises-Fisher noise on the decided
  direction, as in Barumerli et al. (2023), sigma per participant estimated
  from LATERAL responses only (stage 1 of the Barumerli fit, read from
  analysis_results/barumerli_screen/native_fits.csv).
- Two calibrations:
    'jnd' - no fitting, sigma_e = 3.5 dB as in the paper.
    'fit' - one multiplier on sigma_e per participant, maximum likelihood on the
            native block (grid search, vMF response likelihood as in Barumerli 2026).
- ITD extracted with bayesian_listener.utils.compute_features (same a, b transform).
- Native-block mean elevation error removed from responses (laser/pose offset).

Run in the same separate venv as run_barumerli_screen.py; ESC-50 also needs
soundfile (uv pip install --python .venv-models soundfile).
"""

# %% config
import json
import time
import urllib.request
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pyfar as pf
from scipy.fftpack import idct

from bayesian_listener import utils as blu

PKG_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PKG_ROOT / 'data'
SOFA_DIR = DATA_DIR / 'hrtf' / 'sofa'
RESULTS_DIR = DATA_DIR / 'results'
OUT_DIR = PKG_ROOT / 'analysis_results' / 'reijniers_screen'
OUT_DIR.mkdir(parents=True, exist_ok=True)
BARUMERLI_FITS = PKG_ROOT / 'analysis_results' / 'barumerli_screen' / 'native_fits.csv'
ESC50_DIR = PKG_ROOT / 'analysis_results' / 'ESC-50'
ESC50_URL = 'https://github.com/karolpiczak/ESC-50/archive/master.zip'

FS = 48828.0
NFFT = 8192
N_CH, F_LO = 30, 300.0
SIGMA_E = 3.5            # dB, SI 1.3.3
SIGMA_ITD = 0.569        # jnd, SI 1.3.1
REPS = 200               # Monte Carlo noise draws per trial
FIT_SCALES = np.geomspace(0.25, 4, 9)        # 'fit': multipliers on SIGMA_E
MIN_SCREEN_TRIALS = 17
PRIORS = ('ripple', 'esc50')
SEED = 1

SHAPE_FLO, SHAPE_FHI, SHAPE_N = 500.0, 16000.0, 128      # stimulus.py
RIPPLE_TILT_MAX, RMS_TILT = 0.5, 3.0


# %% helpers: data
def load_sofa(path):
    with h5py.File(path, 'r') as h:
        return h['Data.IR'][:], h['SourcePosition'][:]


def trials_table(block):
    a = np.asarray([t for t in block['data'] if t], dtype=float).reshape(-1, 2, 2)
    return pd.DataFrame(dict(az_r=a[:, 0, 0], el_r=a[:, 0, 1], az_t=a[:, 1, 0], el_t=a[:, 1, 1]))


def blocks_of(subj):
    d = json.loads((RESULTS_DIR / subj / f'{subj}.json').read_text())
    n = lambda b: len([t for t in b['data'] if t])
    loc = d['localization']
    native = [(k, b) for k, b in loc.items() if b.get('phase') == 'native' and n(b) == 150][:1]
    screens = [(k, b) for k, b in loc.items() if b.get('phase') == 'screen' and n(b) >= MIN_SCREEN_TRIALS]
    return native, screens


def lat_pol(az_exp, el):
    """Interaural lateral (+ = right) and polar angle, deg; experiment convention."""
    a, e = np.radians(az_exp), np.radians(el)
    x, y, z = np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)
    return np.degrees(np.arcsin(np.clip(y, -1, 1))), np.degrees(np.arctan2(z, x))


def unit_vec(az_sofa_deg, el_deg):
    a, e = np.radians(az_sofa_deg), np.radians(el_deg)
    return np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1)


# %% helpers: channels, features, covariance (SI Eq. 7, 14-20)
def erb(f):
    return 24.7 * (4.37 * f / 1000 + 1)


EDGES = [F_LO]
for _ in range(N_CH):
    EDGES.append(EDGES[-1] + erb(EDGES[-1]))
EDGES = np.array(EDGES)


def channel_matrix(freqs):
    """Rectangular channel weights for a given FFT frequency axis."""
    Wm = np.stack([(freqs >= lo) & (freqs < hi) for lo, hi in zip(EDGES[:-1], EDGES[1:])]).astype(float)
    return Wm


FREQ = np.fft.rfftfreq(NFFT, 1 / FS)
W = channel_matrix(FREQ)
PINK = 1.0 / np.maximum(FREQ, 1.0)
M = np.diff(np.eye(N_CH), axis=0)        # (29, 30), SI Eq. 17 (sign convention X_i - X_{i-1})


def band_db(power, Wm=W):
    """(..., F) power spectrum -> (..., N_CH) channel level, dB (mean power per channel)."""
    return 10 * np.log10((power @ Wm.T) / Wm.sum(1) + 1e-30)


def hrtf_power(ir, norm):
    return np.abs(np.fft.rfft(ir / norm, NFFT, axis=-1)) ** 2


def itd_jnd(ir, az_sofa, el, norm):
    c = pf.Coordinates.from_spherical_elevation(np.deg2rad(az_sofa), np.deg2rad(el), np.ones(len(az_sofa)))
    itd, _, _, _ = blu.compute_features(ir / norm, c, int(FS), reference='none')
    return np.asarray(itd).ravel()


def features(itd, xl, xr):
    """[ITD, ILD, dX_l, dX_r] from channel levels (..., 30)."""
    ild = (xl - xr).mean(-1, keepdims=True)
    return np.concatenate([itd[..., None], ild, xl @ M.T, xr @ M.T], -1)


def covariance(sigma_e, src_cov):
    """SI Eq. 19."""
    Sde, SdS = sigma_e ** 2 * M @ M.T, M @ src_cov @ M.T
    n = 2 + 2 * M.shape[0]
    S = np.zeros((n, n))
    S[0, 0] = SIGMA_ITD ** 2
    S[1, 1] = 2 * sigma_e ** 2 / N_CH
    k = M.shape[0]
    S[2:2 + k, 2:2 + k] = Sde + SdS
    S[2 + k:, 2 + k:] = Sde + SdS
    S[2:2 + k, 2 + k:] = SdS
    S[2 + k:, 2:2 + k] = SdS
    return S


# %% helpers: source priors
def ripple_power(coeffs, freqs=FREQ):
    c = np.zeros(SHAPE_N)
    c[:len(coeffs)] = coeffs
    shape = idct(c, type=2, norm='ortho')
    shape -= shape.mean()
    fr = np.logspace(np.log10(SHAPE_FLO), np.log10(SHAPE_FHI), SHAPE_N)
    return 10 ** (np.interp(np.clip(freqs, SHAPE_FLO, SHAPE_FHI), fr, shape) / 10)


def draw_ripple_coeffs(rng):
    """Copy of stimulus.shape_coefficients(rms_tilt=3, rms_cue=0)."""
    k = np.arange(SHAPE_N)
    dens = k / (2 * np.log2(SHAPE_FHI / SHAPE_FLO))
    sel = (k > 0) & (dens < RIPPLE_TILT_MAX)
    c = np.zeros(SHAPE_N)
    c[sel] = rng.standard_normal(int(sel.sum()))
    s = idct(c, type=2, norm='ortho')
    return (c * (RMS_TILT / np.std(s - s.mean())))[:int(np.flatnonzero(sel).max()) + 1]


def prior_ripple(n=20000):
    rng = np.random.default_rng(SEED)
    S = np.array([band_db(PINK * ripple_power(draw_ripple_coeffs(rng))) for _ in range(n)])
    return S.mean(0), np.cov(S, rowvar=False)


def prior_esc50():
    cache = OUT_DIR / 'prior_esc50.npz'
    if cache.exists():
        z = np.load(cache)
        return z['mean'], z['cov']
    import soundfile as sf
    audio = ESC50_DIR / 'ESC-50-master' / 'audio'
    if not audio.exists():
        ESC50_DIR.mkdir(parents=True, exist_ok=True)
        zpath = ESC50_DIR / 'master.zip'
        print('downloading ESC-50 (~600 MB) ...')
        urllib.request.urlretrieve(ESC50_URL, zpath)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(ESC50_DIR)
    rows, Wcache = [], {}
    for wav in sorted(audio.glob('*.wav')):
        x, fs = sf.read(wav)
        x = x if x.ndim == 1 else x.mean(1)
        n = int(0.2 * fs)
        chunks = x[:len(x) // n * n].reshape(-1, n)
        lev = 10 * np.log10((chunks ** 2).mean(1) + 1e-20)
        if fs not in Wcache:
            Wcache[fs] = channel_matrix(np.fft.rfftfreq(n, 1 / fs))
        P = np.abs(np.fft.rfft(chunks[lev > lev.max() - 60], axis=-1)) ** 2
        rows.append(band_db(P, Wcache[fs]))
    S = np.concatenate(rows)
    np.savez(cache, mean=S.mean(0), cov=np.cov(S, rowvar=False), n=len(S))
    print('ESC-50 prior from', len(S), 'chunks')
    return S.mean(0), np.cov(S, rowvar=False)


# %% helpers: observer, targets, scoring
class Observer:
    """Own-HRTF templates on the measured grid (SI Eq. 18) for one participant and prior."""

    def __init__(self, subj, prior_mean, prior_cov):
        ir, sp = load_sofa(SOFA_DIR / subj / f'{subj}.sofa')
        self.dirs = unit_vec(sp[:, 0], sp[:, 1])
        norm = np.abs(ir).max()
        H = band_db(hrtf_power(ir, norm))                      # (475, 2, 30)
        self.T = features(itd_jnd(ir, sp[:, 0], sp[:, 1], norm),
                          H[:, 0] + prior_mean, H[:, 1] + prior_mean)
        self.prior_cov = prior_cov

    def decide(self, X, scale, rng):
        """Noiseless inputs X (n, 60) -> (n, REPS) indices of the MAP direction."""
        sig_e = SIGMA_E * scale
        Ui = np.linalg.cholesky(np.linalg.inv(covariance(sig_e, self.prior_cov)))
        Ln = np.linalg.cholesky(covariance(sig_e, np.zeros((N_CH, N_CH))))
        Tw = self.T @ Ui
        Tn = (Tw ** 2).sum(1)
        out = np.empty((len(X), REPS), dtype=int)
        for i, x in enumerate(X):
            xw = (x + rng.standard_normal((REPS, len(x))) @ Ln.T) @ Ui
            out[i] = (Tn[None] - 2 * xw @ Tw.T).argmin(1)      # min Mahalanobis distance
        return out


def targets(subj, block):
    """Noiseless inputs of a block's trials: composite x the trial's actual source."""
    ir, sp = load_sofa(SOFA_DIR / subj / f"{block['hrir']}.sofa")
    T = trials_table(block)
    gi = (unit_vec((-T.az_t.values) % 360, T.el_t.values) @ unit_vec(sp[:, 0], sp[:, 1]).T).argmax(1)
    norm = np.abs(ir).max()
    src = np.array([PINK * ripple_power(p['coeffs']) for p in block['stim_params'][:len(T)]])
    B = band_db(hrtf_power(ir[gi], norm) * src[:, None, :])
    return features(itd_jnd(ir[gi], sp[gi, 0], sp[gi, 1], norm), B[:, 0], B[:, 1]), T


def motor(dirs, kappa, seed):
    """vMF scatter of (..., 3) unit vectors (bayesian_listener wants (n, 3))."""
    return blu.scatter_von_mises(dirs.reshape(-1, 3), kappa, seed=seed).reshape(dirs.shape)


def polar_of(vec):
    az_s = np.degrees(np.arctan2(vec[..., 1], vec[..., 0]))
    el = np.degrees(np.arcsin(np.clip(vec[..., 2], -1, 1)))
    return lat_pol(-az_s, el)[1]


def vmf_logc(kappa):
    return np.log(kappa) - np.log(4 * np.pi) - (kappa - np.log(2) if kappa > 50 else np.log(np.sinh(kappa)))


def native_loglik(obs, X, T, el_off, scale, kappa):
    idx = obs.decide(X, scale, np.random.default_rng(SEED))
    r = unit_vec((-T.az_r.values) % 360, T.el_r.values - el_off)
    lp = vmf_logc(kappa) + kappa * np.einsum('nk,nrk->nr', r, obs.dirs[idx])
    m = lp.max(1, keepdims=True)
    return float((m[:, 0] + np.log(np.exp(lp - m).mean(1))).sum())


def score(T, el_off, pol_pred):
    _, pr = lat_pol(T.az_r.values, T.el_r.values - el_off)
    _, pt = lat_pol(T.az_t.values, T.el_t.values)
    e = pr - pt
    return dict(pe_meas=float(np.abs(e[np.abs(e) <= 90]).mean()), eg_meas=float(np.polyfit(pt, pr, 1)[0]),
                pe_pred=float(np.abs(pol_pred - pt[:, None]).mean()),
                eg_pred=float(np.polyfit(pt, pol_pred.mean(1), 1)[0]), n=int(len(T)))


# %% source priors
PRIOR = {}
if 'ripple' in PRIORS:
    PRIOR['ripple'] = prior_ripple()
if 'esc50' in PRIORS:
    PRIOR['esc50'] = prior_esc50()
for k, (m_, c_) in PRIOR.items():
    print(f'{k:7s} prior: mean {m_.min():.1f}..{m_.max():.1f} dB, channel SD '
          f'{np.sqrt(np.diag(c_)).min():.1f}..{np.sqrt(np.diag(c_)).max():.1f} dB, '
          f'SG SD {np.sqrt(np.clip(np.diag(M @ c_ @ M.T), 0, None)).mean():.2f} dB/ERB')


# %% run: every participant x prior x calibration
BF = pd.read_csv(BARUMERLI_FITS).set_index('subj')
rows, fits = [], []
t0 = time.time()
for s in BF.index:
    if not (SOFA_DIR / s / f'{s}.sofa').exists():
        continue
    native, screens = blocks_of(s)
    if not native or not screens:
        continue
    kappa = float(BF.loc[s, 'kappa_motor'])
    Xn, Tn = targets(s, native[0][1])
    el_off = float((Tn.el_r - Tn.el_t).mean())
    tg = [(native[0][0], 'native', Xn, Tn)] + [(k, 'screen', *targets(s, b)) for k, b in screens]
    for prior, (pm, pc) in PRIOR.items():
        obs = Observer(s, pm, pc)
        ll = [native_loglik(obs, Xn, Tn, el_off, sc, kappa) for sc in FIT_SCALES]
        best = float(FIT_SCALES[int(np.argmax(ll))])
        fits.append(dict(subj=s, prior=prior, scale_fit=best,
                         at_bound=bool(best in (FIT_SCALES[0], FIT_SCALES[-1])),
                         ll_jnd=float(ll[int(np.argmin(np.abs(np.log(FIT_SCALES))))]),
                         ll_fit=float(max(ll)), kappa=kappa))
        for calib, scale in (('jnd', 1.0), ('fit', best)):
            for name, phase, X, T in tg:
                idx = obs.decide(X, scale, np.random.default_rng(SEED))
                pol = polar_of(motor(obs.dirs[idx], kappa, SEED))
                rows.append(dict(subj=s, block=name, phase=phase, prior=prior, calib=calib,
                                 scale=scale, **score(T, el_off, pol)))
    print(f'{s} done ({time.time() - t0:.0f} s)')
PRED = pd.DataFrame(rows)
PRED.to_csv(OUT_DIR / 'screen_predictions_reijniers.csv', index=False)
pd.DataFrame(fits).to_csv(OUT_DIR / 'native_fits_reijniers.csv', index=False)


# %% summary per variant (same tests as the Baumgartner and Barumerli runs)
from scipy.stats import pearsonr, spearmanr

for (prior, calib), g in PRED[PRED.phase == 'screen'].groupby(['prior', 'calib']):
    out = []
    for m in ('eg', 'pe'):
        rho = spearmanr(g[f'{m}_pred'], g[f'{m}_meas'])[0]
        xw = g[f'{m}_pred'] - g.groupby('subj')[f'{m}_pred'].transform('mean')
        yw = g[f'{m}_meas'] - g.groupby('subj')[f'{m}_meas'].transform('mean')
        rw, pw = pearsonr(xw, yw)
        out.append(f"{m.upper()} rho {rho:.2f}, within r {rw:.2f} (p={pw:.3f}), "
                   f"bias {(g[f'{m}_pred'] - g[f'{m}_meas']).mean():+.2f}")
    print(f'{prior:7s} {calib:4s} | ' + ' | '.join(out))
for (prior, calib), g in PRED[PRED.phase == 'native'].groupby(['prior', 'calib']):
    print(f'native {prior:7s} {calib:4s}: r(EG) {pearsonr(g.eg_pred, g.eg_meas)[0]:.2f}, '
          f'r(PE) {pearsonr(g.pe_pred, g.pe_meas)[0]:.2f}, '
          f'mean EG pred {g.eg_pred.mean():.2f} vs meas {g.eg_meas.mean():.2f}')
F = pd.DataFrame(fits)
print(F.groupby('prior').agg(median_scale=('scale_fit', 'median'), at_bound=('at_bound', 'sum')))
