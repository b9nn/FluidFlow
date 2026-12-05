"""
BM motor-control maps under sparse data — the BM counterpart to
TBCM/TBCM_MotorMaps.py.

Same layout and reading as the TBCM maps (rows: N training samples; columns:
reference | TabPFN | TransferRF; a_TA on x, a_CT on y, JASA-style iso-contours),
so the two targets can be read side by side in the paper.

One structural difference, and it is unavoidable. TBCM is sampled on a 40x40
(a_CT x a_TA) grid, so its reference column is the REAL ODE solution reshaped
onto that grid. BM is 5,000 randomly sampled (LHS) rows with no grid, so there
is no ODE surface to reshape. Its reference column is instead a DENSE-DATA
SURROGATE: a random forest trained on all 4,647 phonating BM rows. This is what
the 2026-09-09 supervisor feedback calls the "dense/full-data reference" — it is
the best reconstruction the data supports, not ground truth, and the figure and
caption say so.

Slice conventions (see docs/DECISIONS.md 2026-09-09):
  * a_LCA = 0.6, matching the TBCM map slice. Inside BM's sampled range
    [0.50, 1.00] and inside the BCM source's [0.50, 0.60], so neither model is
    extrapolating in that coordinate.
  * PS = 800 Pa, BM's median. BM only spans PS in [600, 1000], so the TBCM
    maps' 1 kPa slice would sit on BM's sampled edge.
  * F0 contour levels are BM-specific: BM phonates over 116-174 Hz, against
    TBCM's 80-383 Hz, so the TBCM levels would put at most one line on the map.

Outputs (Beam_Membrane/figs/):
  bm_motor_map_F0.png         rows N x cols {Dense reference, TabPFN, TransferRF}
  bm_motor_map_SPL.png        same layout, SPL
  bm_motor_map_F0_error.png   rows N x cols {TabPFN, TransferRF}, signed error
  bm_motor_map_SPL_error.png  same layout, SPL
  ../results/bm_motor_map_error_metrics.json
"""

import os
import json
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # non-interactive; avoids tkinter thread crash on Windows
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler

script_dir = os.path.dirname(os.path.abspath(__file__))
FIGS_DIR = os.path.join(script_dir, 'figs')
RESULTS_DIR = os.path.join(script_dir, 'results')

N_TARGETS = [10, 100, 1000]             # matches TBCM_MotorMaps.py
LCA_SLICE = 0.6                         # matches the TBCM map slice
PS_SLICE = 800.0                        # BM median; BM spans only 600-1000 Pa
GRID_RES = 40                           # matches TBCM's 40x40 activation grid
RANDOM_STATE = 42
FEATURES = ['a_CT', 'a_TA', 'a_LCA', 'PS']
TARGETS = ['F0', 'SPL']
ACFL_FILTER = 30.0
TABPFN_MAX_TRAIN = 1000

# Iso-output contour levels. BM-specific: BM phonates over a much narrower F0
# band (116-174 Hz) than TBCM (80-383 Hz).
LEVELS = {'F0': [120, 130, 140, 150, 160, 170], 'SPL': [90, 100, 110, 120]}
CMAPS = {'F0': 'viridis', 'SPL': 'magma'}
UNITS = {'F0': 'Hz', 'SPL': 'dB'}


# ==================== ADAPTIVE RF COMPLEXITY ====================
# Mirrors BM_TransferRF.py:51 get_model_params (Convention 4).
def get_model_params(n_samples):
    if n_samples < 100:
        return {'n_estimators': 20, 'max_depth': 3,
                'min_samples_leaf': max(10, n_samples // 10),
                'min_samples_split': max(5, n_samples // 20)}
    elif n_samples < 250:
        return {'n_estimators': 30, 'max_depth': 5,
                'min_samples_leaf': 5, 'min_samples_split': 5}
    elif n_samples < 500:
        return {'n_estimators': 50, 'max_depth': 8,
                'min_samples_leaf': 3, 'min_samples_split': 3}
    elif n_samples < 1000:
        return {'n_estimators': 100, 'max_depth': 10,
                'min_samples_leaf': 2, 'min_samples_split': 2}
    else:
        return {'n_estimators': 200, 'max_depth': None,
                'min_samples_leaf': 1, 'min_samples_split': 2}


# ==================== DATA ====================
def load_bm():
    p = os.path.join(script_dir, 'dataset_BM_extended.csv')
    df = pd.read_csv(p).rename(columns={'Ps': 'PS'})
    df = df.dropna(subset=FEATURES + TARGETS)
    return df[df['ACFL'] > ACFL_FILTER].reset_index(drop=True)


def load_bcm_source():
    p = os.path.join(script_dir, '..', 'TBCM', 'dataset_BCM.csv')
    df = pd.read_csv(p, index_col=0).rename(columns={'Ps': 'PS'})
    return df.dropna(subset=FEATURES + TARGETS).reset_index(drop=True)


def build_grid():
    """(a_CT x a_TA) query grid at the fixed a_LCA / PS slice."""
    a_ct = np.linspace(0.0, 1.0, GRID_RES)
    a_ta = np.linspace(0.0, 1.0, GRID_RES)
    AC, AT = np.meshgrid(a_ct, a_ta, indexing='ij')   # shape (n_ct, n_ta)
    grid_X = np.column_stack([AC.ravel(), AT.ravel(),
                              np.full(AC.size, LCA_SLICE),
                              np.full(AC.size, PS_SLICE)])
    return AC, AT, grid_X, AC.shape


def dense_reference(df, grid_X, shape):
    """The 'dense/full-data reference': RF trained on ALL phonating BM rows.

    BM has no ODE grid, so this stands in for the ground-truth column the TBCM
    figure gets for free. Not ground truth -- labelled as a reference in the
    figure.
    """
    X, Y = df[FEATURES].values, df[TARGETS].values
    params = get_model_params(len(X))
    rf = MultiOutputRegressor(RandomForestRegressor(
        random_state=RANDOM_STATE, n_jobs=-1, **params))
    rf.fit(X, Y)
    pred = rf.predict(grid_X)
    return {t: pred[:, i].reshape(shape) for i, t in enumerate(TARGETS)}


# ==================== MODELS ====================
def train_bcm_source(src_df):
    """BCM source RF on [a_CT, a_TA, a_LCA, PS] (reused across all N)."""
    Xs, Ys = src_df[FEATURES].values, src_df[TARGETS].values
    scaler = StandardScaler().fit(Xs)
    rf = MultiOutputRegressor(RandomForestRegressor(
        n_estimators=100, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1))
    rf.fit(scaler.transform(Xs), Ys)
    return rf, scaler


def fit_transferrf(rf_src, scaler_src, X_train, Y_train, grid_X, shape):
    """BCM-source RF + target residual RF (adaptive complexity)."""
    pred_src_train = rf_src.predict(scaler_src.transform(X_train))
    params = get_model_params(len(X_train))
    rf_res = MultiOutputRegressor(RandomForestRegressor(
        random_state=RANDOM_STATE, n_jobs=-1, **params))
    rf_res.fit(X_train, Y_train - pred_src_train)
    pred = rf_src.predict(scaler_src.transform(grid_X)) + rf_res.predict(grid_X)
    return {t: pred[:, i].reshape(shape) for i, t in enumerate(TARGETS)}


def fit_tabpfn(X_train, Y_train, grid_X, shape):
    """One TabPFN regressor per output, per-output scaled (Convention 1).

    Returns None if no TabPFN backend is reachable, so the rest of the figure
    still builds -- the cloud client needs a cached token and the local package
    needs its license-gated weights.
    """
    try:
        if os.environ.get('TABPFN_FORCE_LOCAL'):
            from tabpfn import TabPFNRegressor
        else:
            try:
                from tabpfn_client import TabPFNRegressor
            except ImportError:
                from tabpfn import TabPFNRegressor
    except Exception as e:
        print(f'    TabPFN import failed ({type(e).__name__}); skipping column')
        return None

    if X_train.shape[0] > TABPFN_MAX_TRAIN:
        X_train = X_train[:TABPFN_MAX_TRAIN]
        Y_train = Y_train[:TABPFN_MAX_TRAIN]

    scaler_X = StandardScaler().fit(X_train)
    Xs, Gs = scaler_X.transform(X_train), scaler_X.transform(grid_X)
    out = {}
    try:
        for i, t in enumerate(TARGETS):
            sc = StandardScaler().fit(Y_train[:, [i]])
            reg = TabPFNRegressor(random_state=RANDOM_STATE)
            reg.fit(Xs, sc.transform(Y_train[:, [i]]).ravel())
            pred = sc.inverse_transform(reg.predict(Gs).reshape(-1, 1)).ravel()
            out[t] = pred.reshape(shape)
    except Exception as e:
        print(f'    TabPFN unavailable ({type(e).__name__}: {e}); skipping column')
        return None
    return out


# ==================== PLOTTING (JASA style: surface + iso-contours) ====================
def _panel(ax, AC, AT, surf, cmap, vmin, vmax, levels, title):
    # a_TA on x, a_CT on y (matches JASA Figs 3 & 6, and the TBCM maps)
    im = ax.pcolormesh(AT, AC, surf, cmap=cmap, vmin=vmin, vmax=vmax,
                       shading='nearest')
    cs = ax.contour(AT, AC, surf, levels=levels, colors='k', linewidths=0.6)
    ax.clabel(cs, inline=True, fontsize=11, fmt='%d')
    ax.set_title(title, fontsize=18, fontweight='bold')
    ax.set_xlabel(r'$a_{TA}$', fontsize=16)
    ax.tick_params(labelsize=13)
    return im


def _finite_minmax(surfs):
    vals = np.concatenate([np.asarray(s)[np.isfinite(np.asarray(s))].ravel()
                           for s in surfs])
    return float(vals.min()), float(vals.max())


def plot_value_matrix(AC, AT, ref, method_surfs, target, slice_label):
    methods = ['TabPFN', 'TransferRF']
    cmap, levels, unit = CMAPS[target], LEVELS[target], UNITS[target]

    # Anchor the shared colour scale to the dense reference, not to the full
    # spread of predictions. At N=10 the BCM prior sends TransferRF far outside
    # BM's actual 116-174 Hz band, and letting that set the limits flattens
    # every other panel to one colour. Out-of-range predictions saturate, which
    # reads correctly as "off the model's scale"; the error panels quantify it.
    vmin, vmax = _finite_minmax([ref[target]])

    fig, axes = plt.subplots(len(N_TARGETS), 3,
                             figsize=(13, 4.2 * len(N_TARGETS)))
    im = None
    for r, n in enumerate(N_TARGETS):
        im = _panel(axes[r, 0], AC, AT, ref[target], cmap, vmin, vmax, levels,
                    'Dense reference' if r == 0 else '')
        axes[r, 0].set_ylabel(f'N = {n}\n' + r'$a_{CT}$', fontsize=16)
        for c, m in enumerate(methods, start=1):
            surf = method_surfs[n][m]
            ax = axes[r, c]
            if surf is None:
                ax.text(0.5, 0.5, f'{m}\nunavailable', ha='center',
                        va='center', transform=ax.transAxes)
                ax.set_xticks([]); ax.set_yticks([])
                continue
            _panel(ax, AC, AT, surf[target], cmap, vmin, vmax, levels,
                   m if r == 0 else '')

    fig.suptitle(f'BM motor-control map - {target} ({unit})   {slice_label}\n'
                 f'columns: dense full-data reference | TabPFN | TransferRF    '
                 f'rows: N training samples\n'
                 f'BM is randomly sampled, so the reference is a surrogate fit to all '
                 f'4,647 phonating rows, not an ODE solution; colour scale is the '
                 f'reference range (predictions outside it saturate)',
                 fontsize=17, fontweight='bold', y=1.0)
    cb = fig.colorbar(im, ax=axes, shrink=0.6, label=f'{target} ({unit})')
    cb.set_label(f'{target} ({unit})', fontsize=15)
    cb.ax.tick_params(labelsize=12)
    out = os.path.join(FIGS_DIR, f'bm_motor_map_{target}.png')
    fig.savefig(out, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print(f'  wrote {out}')


def plot_error_matrix(AC, AT, ref, method_surfs, target, slice_label):
    methods = ['TabPFN', 'TransferRF']
    ref_surf = np.asarray(ref[target])

    errs = []
    for n in N_TARGETS:
        for m in methods:
            if method_surfs[n][m] is None:
                continue
            errs.append(np.asarray(method_surfs[n][m][target]) - ref_surf)
    if not errs:
        print(f'  no methods available for {target} error matrix; skipped')
        return
    lim = float(np.nanmax([np.nanmax(np.abs(e)) for e in errs]))

    fig, axes = plt.subplots(len(N_TARGETS), 2,
                             figsize=(10, 4.2 * len(N_TARGETS)))
    im = None
    for r, n in enumerate(N_TARGETS):
        for c, m in enumerate(methods):
            ax = axes[r, c]
            if method_surfs[n][m] is None:
                ax.text(0.5, 0.5, f'{m}\nunavailable', ha='center',
                        va='center', transform=ax.transAxes)
                ax.set_xticks([]); ax.set_yticks([])
                continue
            err = np.asarray(method_surfs[n][m][target]) - ref_surf
            im = ax.pcolormesh(AT, AC, err, cmap='RdBu_r', vmin=-lim, vmax=lim,
                               shading='nearest')
            if r == 0:
                ax.set_title(m, fontsize=15, fontweight='bold')
            ax.set_xlabel(r'$a_{TA}$')
            if c == 0:
                ax.set_ylabel(f'N = {n}\n' + r'$a_{CT}$', fontsize=11)

    fig.suptitle(f'BM motor-control map - signed error vs dense reference, '
                 f'{target} ({UNITS[target]})   {slice_label}',
                 fontsize=15, fontweight='bold', y=1.0)
    if im is not None:
        fig.colorbar(im, ax=axes, shrink=0.6,
                     label=f'predicted - reference ({UNITS[target]})')
    out = os.path.join(FIGS_DIR, f'bm_motor_map_{target}_error.png')
    fig.savefig(out, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print(f'  wrote {out}')


def error_metrics(ref, method_surfs):
    """Image-level MAE / RMSE over all grid cells, vs the dense reference."""
    out = {}
    for target in TARGETS:
        ref_surf = np.asarray(ref[target])
        out[target] = {}
        for n in N_TARGETS:
            out[target][str(n)] = {}
            for m in ['TabPFN', 'TransferRF']:
                if method_surfs[n][m] is None:
                    continue
                err = np.asarray(method_surfs[n][m][target]) - ref_surf
                out[target][str(n)][m] = {
                    'mae': float(np.nanmean(np.abs(err))),
                    'rmse': float(np.sqrt(np.nanmean(err ** 2))),
                    'n_cells': int(np.isfinite(err).sum()),
                }
    return out


def main():
    print('=' * 70)
    print('BM motor-control maps under sparse data')
    print('=' * 70)
    os.makedirs(FIGS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    df = load_bm()
    print(f'  BM phonating rows: {len(df)}')
    AC, AT, grid_X, shape = build_grid()
    slice_label = (f'$a_{{LCA}}$ = {LCA_SLICE}, $P_s$ = {PS_SLICE:.0f} Pa')
    print(f'  slice: {slice_label}   grid: {shape[0]}x{shape[1]}')

    print('  fitting dense full-data reference ...')
    ref = dense_reference(df, grid_X, shape)

    print('  training BCM source RF ...')
    src = load_bcm_source()
    print(f'  BCM source rows: {len(src)}')
    rf_src, scaler_src = train_bcm_source(src)

    method_surfs = {}
    for n in N_TARGETS:
        print(f'  N = {n} ...')
        sub = df.sample(n=min(n, len(df)), random_state=RANDOM_STATE)
        X_train, Y_train = sub[FEATURES].values, sub[TARGETS].values
        method_surfs[n] = {
            'TabPFN': fit_tabpfn(X_train, Y_train, grid_X, shape),
            'TransferRF': fit_transferrf(rf_src, scaler_src, X_train, Y_train,
                                         grid_X, shape),
        }

    for target in TARGETS:
        plot_value_matrix(AC, AT, ref, method_surfs, target, slice_label)
        plot_error_matrix(AC, AT, ref, method_surfs, target, slice_label)

    metrics = error_metrics(ref, method_surfs)
    out_path = os.path.join(RESULTS_DIR, 'bm_motor_map_error_metrics.json')
    with open(out_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f'  wrote {out_path}')

    for target in TARGETS:
        print(f'\n  {target} image-level error vs dense reference:')
        for n in N_TARGETS:
            for m, v in metrics[target][str(n)].items():
                print(f'    N={n:>4}  {m:<11} MAE={v["mae"]:.2f}  RMSE={v["rmse"]:.2f}')


if __name__ == '__main__':
    main()
