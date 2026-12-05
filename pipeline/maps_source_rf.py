import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths as PT
# Source RF (paper_methods RFFamily settings: 300 trees, unlimited depth, leaf 1, seed 42, standardised X, raw Y; exact
# tree-by-tree replica, self-tested against sklearn) predicting [F0, SPL] jointly. Two source versions:
#   lca06 = data_binary.parquet filtered a_LCA == 0.6 (180,471 rows)   all = all 360,750 rows (comparison only)
# and two query sets: BM (inputs a_CT,a_TA,PS: 4,647 rows then 40x40 grid at PS = 815 Pa) and
# TBCM (inputs a_CT,a_TA,PL: all 43,102 aLCA=0.6 rows then the 1,519 cells of the PL = 1000 Pa slice).
import sys; sys.dont_write_bytecode = True
import time, numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.utils import check_random_state
from sklearn.preprocessing import StandardScaler
O = ['F0', 'SPL']

def tree(seed, X, Y, Q):
    n = len(X); w = np.bincount(check_random_state(seed).randint(0, n, n, dtype=np.int32), minlength=n).astype(float)
    return DecisionTreeRegressor(random_state=seed, max_features=1.0).fit(X, Y, sample_weight=w).predict(Q)

def forest(X, Y, Q, n=300):
    sx = StandardScaler().fit(X); X = sx.transform(X).astype(np.float32); Q = sx.transform(Q).astype(np.float32)
    rs = check_random_state(42); seeds = [rs.randint(np.iinfo(np.int32).max) for _ in range(n)]; out = 0
    for p in Parallel(n_jobs=6, prefer='threads', return_as='generator')(delayed(tree)(s, X, Y, Q) for s in seeds): out = out + p
    return out / n

def queries():
    M = pd.read_csv(PT.BM_TARGET).rename(columns={'Ps': 'PS'}); M = M[M.ACFL > 30].reset_index(drop=True)
    assert len(M) == 4647
    C, A = np.meshgrid(np.linspace(M.a_CT.min(), M.a_CT.max(), 40), np.linspace(M.a_TA.min(), M.a_TA.max(), 40), indexing='ij')
    QB = np.r_[M[['a_CT', 'a_TA', 'PS']].values, np.c_[C.ravel(), A.ravel(), np.full(1600, 815.0)]]
    J = pd.read_parquet(PT.TBCM_TARGET).rename(columns={'Ps': 'PS'})
    J = J[J.a_LCA == .6].reset_index(drop=True); assert len(J) == 43102
    g = J[J.PL == 1000].sort_values(['a_CT', 'a_TA']).reset_index(drop=True); assert len(g) == 1519
    QT = np.r_[J[['a_CT', 'a_TA', 'PL']].values, g[['a_CT', 'a_TA', 'PL']].values]
    return M, QB, J, g, QT

if __name__ == '__main__':
    M, QB, J, g, QT = queries()
    S = pd.read_parquet(PT.BCM_SOURCE); print('parquet rows', len(S))
    S06 = S[np.isclose(S.a_LCA, .6)].reset_index(drop=True); assert len(S06) == 180471
    k = S06.sample(3000, random_state=0); sx = StandardScaler().fit(k[['a_CT', 'a_TA', 'PS']].values)
    ref = RandomForestRegressor(20, random_state=42).fit(sx.transform(k[['a_CT', 'a_TA', 'PS']].values), k[O].values)
    d = forest(k[['a_CT', 'a_TA', 'PS']].values, k[O].values, QB[:500], 20) - ref.predict(sx.transform(QB[:500]))
    print('self-test vs sklearn max abs diff', abs(d).max(), flush=True); assert abs(d).max() < 1e-9
    out = {}
    for nm, s in (('lca06', S06), ('all', S)):
        for tg, FF, Q in (('BM', ['a_CT', 'a_TA', 'PS'], QB), ('TBCM', ['a_CT', 'a_TA', 'PL'], QT)):
            t = time.time(); out[f'{tg}_{nm}'] = forest(s[FF].values, s[O].values, Q)
            print(nm, tg, len(s), 'rows', round(time.time() - t), 's', flush=True); np.savez(os.path.join(PT.CACHE, 'src_maps.npz'), **out)
