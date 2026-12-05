# Step 7. Table III TransRF columns (f_o map MAE / RMSE in Hz) and the TransRF map figures, from
# results/maps_transrf.json and cache/maps_transrf_maps.npz. Writes results/table_iii_transrf.md / .json and
# figures/maps_tbcm_F0.png, figures/maps_bm_F0.png (reference vs TransRF, a_LCA = 0.6 source, seed 42).
# The TabPFN column of Table III is not produced here; see README 'What is not reproducible yet'.
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths as PT
import json
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

R = json.load(open(os.path.join(PT.RESULTS, 'maps_transrf.json')))
Mp = np.load(os.path.join(PT.CACHE, 'maps_transrf_maps.npz'))


def stats(t, sv, N):
    v = np.array([R[f'{t}|{sv}|{N}|{s}'][:2] for s in range(42, 47)])
    return v[0], v.mean(0), v


L = ['| Target | N | TransRF a_LCA=0.6, seed 42 | TransRF a_LCA=0.6, mean 42-46 (sd) | TransRF all rows, seed 42 | TransRF all rows, mean 42-46 |',
     '|---|---|---|---|---|---|']
summ = {}
for t in ('TBCM', 'BM'):
    for N in (10, 100, 1000):
        a, m, v = stats(t, 'lca06', N); a2, m2, _ = stats(t, 'all', N); sd = v.std(0, ddof=0)
        L.append(f'| {t} | {N} | {a[0]:.1f} / {a[1]:.1f} | {m[0]:.1f} / {m[1]:.1f} ({sd[0]:.1f} / {sd[1]:.1f}) | {a2[0]:.1f} / {a2[1]:.1f} | {m2[0]:.1f} / {m2[1]:.1f} |')
        summ[f'{t}|{N}'] = dict(s42=a.tolist(), mean=m.tolist(), sd=sd.tolist(), all_s42=a2.tolist(), all_mean=m2.tolist(), per_seed=v.tolist())
open(os.path.join(PT.RESULTS, 'table_iii_transrf.md'), 'w', encoding='utf8').write('\n'.join(L) + '\n')
json.dump(summ, open(os.path.join(PT.RESULTS, 'table_iii_transrf.json'), 'w'))
print('\n'.join(L))


def tbcm_grid(vals):  # 1,519 P_L = 1000 Pa slice cells -> 40 x 40 (a_CT rows ascending, a_TA columns ascending)
    J = pd.read_parquet(PT.TBCM_TARGET)
    J = J[(J.a_LCA == .6) & (J.PL == 1000)].sort_values(['a_CT', 'a_TA']).reset_index(drop=True)
    ci = np.searchsorted(np.sort(J.a_CT.unique()), J.a_CT.values)
    ai = np.searchsorted(np.sort(J.a_TA.unique()), J.a_TA.values)
    G = np.full((40, 40), np.nan); G[ci, ai] = vals
    return G


for t, name, title in (('TBCM', 'maps_tbcm_F0.png', 'TBCM f_o map, P_L = 1000 Pa slice'),
                       ('BM', 'maps_bm_F0.png', 'BM f_o map, P_S = 815 Pa')):
    grid = (lambda x: x.reshape(40, 40)) if t == 'BM' else tbcm_grid
    ref = grid(Mp['ref_' + t]); lo, hi = np.nanmin(ref), np.nanmax(ref)
    fig, ax = plt.subplots(3, 2, figsize=(6.4, 9), constrained_layout=True)
    for r, N in enumerate((10, 100, 1000)):
        e = stats(t, 'lca06', N)[0]
        panels = ((ref, 'Reference' if r == 0 else ''), (grid(Mp[f'{t}|lca06|{N}|42']), 'TransRF, a_LCA = 0.6 source, seed 42' if r == 0 else ''))
        for c, (img, lab) in enumerate(panels):
            a = ax[r, c]
            im = a.imshow(img, origin='lower', extent=[0, 1, 0, 1], vmin=lo, vmax=hi, cmap='viridis', aspect='equal')
            a.contour(np.linspace(0.0125, 0.9875, 40), np.linspace(0.0125, 0.9875, 40), np.ma.masked_invalid(img),
                      levels=np.linspace(lo, hi, 9), colors='k', linewidths=.4)
            a.set_title(lab, fontsize=7)
            if c == 0: a.set_ylabel(f'N = {N}\n$a_{{CT}}$')
            if r == 2: a.set_xlabel('$a_{TA}$')
            if c == 1: a.text(.03, .03, f'MAE {e[0]:.1f}  RMSE {e[1]:.1f} Hz', color='w', fontsize=7, transform=a.transAxes,
                              bbox=dict(fc='k', alpha=.5, lw=0))
    fig.colorbar(im, ax=ax, shrink=.6, label='$f_o$ (Hz)'); fig.suptitle(title, fontsize=10)
    fig.savefig(os.path.join(PT.FIGURES, name), dpi=150); plt.close(fig)
    print('wrote', os.path.join(PT.FIGURES, name))
