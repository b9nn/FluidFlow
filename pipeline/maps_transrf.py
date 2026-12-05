import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths as PT
# TransRF activation maps (F0) with the August rule (paper_methods.optimized_transfer, RF family, outputs [F0, SPL],
# OOF NNLS normalised) and the two source versions from maps_source_rf.py. Seeds 42-46; N = 10, 100, 1000.
# BM reference: RFFamily (300 trees, unlimited depth, seed 42) on all 4,647 rows, [F0,SPL] jointly, inputs (a_CT,a_TA,PS), 815 Pa.
# TBCM reference: F0 of the 1,519-cell P_L = 1000 Pa simulation slice (aLCA=0.6). No training-point masking (all cells scored).
import sys, json; sys.dont_write_bytecode = True
import numpy as np, pandas as pd
import paper_methods as PM
from sklearn.ensemble import RandomForestRegressor as RF
PM.RandomForestRegressor = lambda **k: RF(**{**k, 'n_jobs': 6})
from maps_source_rf import queries, O
M, QB, J, g, QT = queries(); P = np.load(os.path.join(PT.CACHE, 'src_maps.npz'))
FB = ['a_CT', 'a_TA', 'PS']; FT = ['a_CT', 'a_TA', 'PL']
refB = PM.RFFamily().fit(M[FB].values, M[O].values).predict(QB[len(M):])[:, 0]
print('BM reference range', refB.min(), refB.max(), flush=True)
cfg = {'BM': (M, FB, len(M), QB[len(M):], refB), 'TBCM': (J, FT, len(J), QT[len(J):], g.F0.values)}
res = {}; maps = {}
class Src:
    def __init__(s, tr, ev): s.q = [tr, ev]
    def predict(s, X): return s.q.pop(0)
for tg, (D, FF, n0, G, ref) in cfg.items():
    for sv in ('lca06', 'all'):
        src = P[f'{tg}_{sv}']; X, Y = D[FF].values, D[O].values
        for N in (10, 100, 1000):
            for rs in range(42, 47):
                t = D.sample(n=N, random_state=rs).index.values
                p, _, w = PM.optimized_transfer(PM.RFFamily(), X[t], Y[t], G, Src(src[t], src[n0:]), seed=rs)
                p = p[:, 0]; e = p - ref
                res[f'{tg}|{sv}|{N}|{rs}'] = [float(abs(e).mean()), float((e ** 2).mean() ** .5), w[0].tolist()]
                maps[f'{tg}|{sv}|{N}|{rs}'] = p
                print(tg, sv, 'N', N, 'seed', rs, 'MAE %.3f RMSE %.3f' % tuple(res[f'{tg}|{sv}|{N}|{rs}'][:2]), 'w_F0', np.round(w[0], 3), flush=True)
        json.dump(res, open(os.path.join(PT.RESULTS, 'maps_transrf.json'), 'w'))
        np.savez(os.path.join(PT.CACHE, 'maps_transrf_maps.npz'), ref_BM=refB, ref_TBCM=g.F0.values, **maps)
