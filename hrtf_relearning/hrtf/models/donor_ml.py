"""
Predict donor-screen EG / PE from acoustic features — SVR (RBF) or ridge, evaluated
leave-one-participant-out (LOPO).

Input : analysis_results/donor_prediction/donor_features.csv (build_donor_features.py)
Output: analysis_results/donor_prediction/
          runs.csv                     one line per run (features, model, scores) — the run log
          drop_one_<model>_<target>.csv  outer-LOPO score with each feature removed in turn
          survival_<model>_<target>.csv  how often each feature survives nested backward elimination
          predictions_<model>_<target>.csv  outer-LOPO predictions per block

The question is donor RANKING within a listener, so by default (WITHIN = True) targets and
features are centred per participant before fitting: the model never has to learn a
listener's overall level (participant explains ~37 % of screen variance and nothing acoustic
predicts it). Centring uses only the participant's own rows, which are all known when the
donors are screened, so there is no leakage across folds.

Scores (all from outer LOPO predictions)
  r_within   Pearson r of participant-centred prediction vs measurement, pooled
  rho_subj   mean per-participant Spearman rho
  hit        fraction of participants whose predicted best donor (mean over retests) is the measured best
  chance     expected hit rate of a random pick
Baseline: same pipeline with the target shuffled within participant (N_SHUFFLE times).
CI: bootstrap over participants of r_within.

Edit FEATURES / MODEL / TARGET below and run the file (or the cells).
"""

# %% config — edit here
FEATURES = [
    'ridge_wide', 'ridge_10_16',
    'r_match_wide', 'r_match_10_16',
    'vsidis_core', 'vsidis_wide',
    'isim_8_12',
    'detail_strength_donor',
    'cue_gradient', 'cue_monotonicity',
]
# model predictions, for comparison runs: 'bar_eg', 'bar_pe', 'rei_eg', 'rei_pe', 'bau_eg', 'bau_pe'
import os
MODEL = os.environ.get('MODEL', 'svr')        # 'svr' | 'ridge'
TARGET = os.environ.get('TARGET', 'eg_meas')  # 'eg_meas' | 'pe_meas' | 'ret_meas'
WITHIN = True
NESTED_ELIMINATION = True
ELIM_TOL = 0.01        # drop a feature while the inner score falls by no more than this
N_SHUFFLE = 50
N_BOOT = 2000
SEED = 1

# %% setup
import itertools
import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.svm import SVR

from hrtf_relearning.utils import paths

warnings.filterwarnings('ignore')
OUT = paths.ANALYSIS_RESULTS_DIR / 'donor_prediction'
F = pd.read_csv(OUT / 'donor_features.csv')
F = F.dropna(subset=FEATURES + [TARGET]).reset_index(drop=True)
GROUPS = F.subj.values
SUBJS = np.unique(GROUPS)
rng = np.random.default_rng(SEED)

GRID = {'svr': [dict(C=C, gamma=g, epsilon=e) for C, g, e in
                itertools.product([0.1, 1, 10], [0.03, 0.1, 0.3], [0.05, 0.2])],
        'ridge': [dict(alpha=a) for a in [0.1, 1, 10, 100]]}


def centre(X, groups):
    X = np.asarray(X, float)
    out = X.copy()
    for g in np.unique(groups):
        m = groups == g
        out[m] -= X[m].mean(0)
    return out


def prep(cols, y):
    """Feature matrix and target, centred within participant if WITHIN, z-scored globally."""
    X = F[cols].to_numpy(float)
    if WITHIN:
        X, y = centre(X, GROUPS), centre(y[:, None], GROUPS)[:, 0]
    # z-scoring with global SD is label-free and only rescales; fold-wise refit is unnecessary
    X = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
    return X, y


def make(params):
    return SVR(kernel='rbf', **params) if MODEL == 'svr' else Ridge(**params)


def lopo_predict(X, y, groups, params):
    pred = np.empty_like(y)
    for g in np.unique(groups):
        te = groups == g
        pred[te] = make(params).fit(X[~te], y[~te]).predict(X[te])
    return pred


def r_within(pred, y, groups):
    p, t = centre(pred[:, None], groups)[:, 0], centre(y[:, None], groups)[:, 0]
    return float(np.corrcoef(p, t)[0, 1]) if p.std() > 0 else 0.0


def tune(X, y, groups):
    scores = [r_within(lopo_predict(X, y, groups, p), y, groups) for p in GRID[MODEL]]
    return GRID[MODEL][int(np.argmax(scores))], max(scores)


def backward(X, y, groups, names, params):
    """Greedy drop-one elimination on the inner LOPO score; returns the surviving names."""
    keep = list(range(len(names)))
    best = r_within(lopo_predict(X[:, keep], y, groups, params), y, groups)
    while len(keep) > 1:
        trial = [(r_within(lopo_predict(X[:, [k for k in keep if k != d]], y, groups, params), y, groups), d)
                 for d in keep]
        s, d = max(trial)
        if s < best - ELIM_TOL:
            break
        keep.remove(d)
        best = max(best, s)
    return [names[k] for k in keep]


def outer(X, y, names, eliminate=False, fixed=None):
    """Outer LOPO: tune (and optionally eliminate) inside each training fold."""
    pred, survivors = np.empty_like(y), []
    for g in SUBJS:
        te, tr = GROUPS == g, GROUPS != g
        params = fixed or tune(X[tr], y[tr], GROUPS[tr])[0]
        cols = list(range(len(names)))
        if eliminate:
            kept = backward(X[tr], y[tr], GROUPS[tr], names, params)
            survivors.append(kept)
            cols = [names.index(k) for k in kept]
            params = fixed or tune(X[tr][:, cols], y[tr], GROUPS[tr])[0]
        pred[te] = make(params).fit(X[tr][:, cols], y[tr]).predict(X[te][:, cols])
    return pred, survivors


def scores(pred, y):
    meas = F[TARGET].to_numpy(float)
    sign = -1 if TARGET == 'pe_meas' else 1          # best donor: highest EG, lowest PE
    rho, hit, chance = [], [], []
    for g in SUBJS:
        m = GROUPS == g
        d = pd.DataFrame(dict(h=F.hrir[m], p=pred[m], t=meas[m])).groupby('h').mean()
        if len(d) < 2:
            continue
        rho.append(spearmanr(d.p, d.t)[0])
        best_t = d.t.idxmax() if sign > 0 else d.t.idxmin()
        best_p = d.p.idxmax() if sign > 0 else d.p.idxmin()
        hit.append(best_p == best_t)
        chance.append(1 / len(d))
    return dict(r_within=r_within(pred, y, GROUPS), rho_subj=float(np.nanmean(rho)),
                hit=float(np.mean(hit)), chance=float(np.mean(chance)), n_subj_ranked=len(hit))


def boot_ci(pred, y):
    rs = []
    for _ in range(N_BOOT):
        pick = rng.choice(SUBJS, len(SUBJS))
        idx = np.concatenate([np.flatnonzero(GROUPS == g) for g in pick])
        grp = np.concatenate([[f'{i}'] * (GROUPS == g).sum() for i, g in enumerate(pick)])
        rs.append(r_within(pred[idx], y[idx], grp))
    return np.percentile(rs, [2.5, 97.5])


# %% main run: all FEATURES, hyperparameters tuned inside each outer fold
t0 = time.time()
y_raw = F[TARGET].to_numpy(float)
X, y = prep(FEATURES, y_raw)
pred, _ = outer(X, y, FEATURES)
S = scores(pred, y)
lo, hi = boot_ci(pred, y)
params_all, _ = tune(X, y, GROUPS)
print(f'{MODEL} -> {TARGET}  n={len(y)} blocks, {len(SUBJS)} participants, {len(FEATURES)} features')
print(f"  r_within {S['r_within']:.3f} [{lo:.2f}, {hi:.2f}]   rho_subj {S['rho_subj']:.3f}   "
      f"best donor {S['hit']:.2f} (chance {S['chance']:.2f}, n={S['n_subj_ranked']})")
pd.DataFrame(dict(block=F.block, subj=F.subj, hrir=F.hrir, meas=y_raw, pred_centred=pred)).to_csv(
    OUT / f'predictions_{MODEL}_{TARGET}.csv', index=False)

# %% shuffle baseline (target permuted within participant; hyperparameters fixed to the full-data choice)
null = []
for _ in range(N_SHUFFLE):
    ys = y.copy()
    for g in SUBJS:
        m = np.flatnonzero(GROUPS == g)
        ys[m] = ys[rng.permutation(m)]
    null.append(r_within(outer(X, ys, FEATURES, fixed=params_all)[0], ys, GROUPS))
null = np.array(null)
p_shuffle = (1 + np.sum(null >= S['r_within'])) / (1 + len(null))
print(f'  shuffle null r_within {null.mean():.3f} ± {null.std():.3f}; p = {p_shuffle:.3f}')

# %% drop one feature at a time from the full set (what you asked: does accuracy stay stable?)
ref = r_within(outer(X, y, FEATURES, fixed=params_all)[0], y, GROUPS)   # same fixed params as the drops
print(f'\n  full set with fixed params {params_all}: r_within {ref:.3f}')
rows = []
for f in FEATURES:
    cols = [c for c in FEATURES if c != f]
    Xd, yd = prep(cols, y_raw)
    pd_ = outer(Xd, yd, cols, fixed=params_all)[0]
    rows.append(dict(dropped=f, r_within=r_within(pd_, yd, GROUPS), delta=r_within(pd_, yd, GROUPS) - ref))
drop = pd.DataFrame(rows).sort_values('delta', ascending=False)
drop.to_csv(OUT / f'drop_one_{MODEL}_{TARGET}.csv', index=False)
print('\n  drop-one (delta > 0: model better without it)')
print(drop.round(3).to_string(index=False))

# %% nested backward elimination (honest: elimination redone inside each outer training fold)
if NESTED_ELIMINATION:
    pred_e, surv = outer(X, y, FEATURES, eliminate=True, fixed=params_all)
    Se = scores(pred_e, y)
    freq = pd.Series(np.concatenate(surv)).value_counts().reindex(FEATURES).fillna(0) / len(SUBJS)
    freq.rename('survival').to_csv(OUT / f'survival_{MODEL}_{TARGET}.csv')
    print(f"\n  nested elimination: r_within {Se['r_within']:.3f}, best donor {Se['hit']:.2f}; "
          f"median {int(np.median([len(s) for s in surv]))} features kept")
    print(freq.sort_values(ascending=False).round(2).to_string())
else:
    Se, freq = {}, pd.Series(dtype=float)

# %% run log
log = dict(time=pd.Timestamp.now().strftime('%Y-%m-%d %H:%M'), model=MODEL, target=TARGET, within=WITHIN,
           features=' '.join(FEATURES), n_blocks=len(y), n_subj=len(SUBJS), params=str(params_all),
           **{k: round(v, 4) for k, v in S.items()}, ci_lo=round(lo, 3), ci_hi=round(hi, 3),
           null_mean=round(null.mean(), 3), p_shuffle=round(p_shuffle, 3),
           elim_r_within=round(Se.get('r_within', np.nan), 4), elim_hit=round(Se.get('hit', np.nan), 3),
           elim_survivors=' '.join(freq[freq >= 0.5].index))
pd.DataFrame([log]).to_csv(OUT / 'runs.csv', mode='a', header=not (OUT / 'runs.csv').exists(), index=False)
print(f'\n{time.time() - t0:.0f} s; logged to runs.csv')
