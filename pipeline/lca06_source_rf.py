import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths as PT
# Step 1 of the a_LCA = 0.6 results. Source RF fitted on the BCM a_LCA == 0.6 rows (180,471), an exact tree-by-tree
# replica of paper_methods.RFFamily (300 trees, unlimited depth, leaf 1, seed 42, standardised X); self-tested against
# sklearn. Writes the source predictions at every BM and TBCM target row to cache/src_preds_lca06.npz (~2 x 90 s).
import sys; sys.dont_write_bytecode = True
import time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.utils import check_random_state
from sklearn.preprocessing import StandardScaler

F = ['a_CT', 'a_TA', 'PS']; O = ['F0', 'SPL', 'ACFL', 'PC', 'CPP']


def tree(seed, X, Y, Q):
    n = len(X)
    w = np.bincount(check_random_state(seed).randint(0, n, n, dtype=np.int32), minlength=n).astype(float)
    return DecisionTreeRegressor(random_state=seed, max_features=1.0).fit(X, Y, sample_weight=w).predict(Q)


def forest(X, Y, Q, n=300):
    sx = StandardScaler().fit(X)
    X = sx.transform(X).astype(np.float32); Q = sx.transform(Q).astype(np.float32)
    rs = check_random_state(42); seeds = [rs.randint(np.iinfo(np.int32).max) for _ in range(n)]
    out = 0
    for p in Parallel(n_jobs=6, prefer='threads', return_as='generator')(delayed(tree)(s, X, Y, Q) for s in seeds):
        out = out + p
    return out / n


S = pd.read_parquet(PT.BCM_SOURCE).rename(columns={'Ps': 'PS'})
print('parquet rows', len(S), 'a_LCA counts', S.a_LCA.round(3).value_counts().to_dict())
S06 = S[np.isclose(S.a_LCA, 0.6)].reset_index(drop=True)
assert len(S06) == 180471, len(S06)
assert len(S06.dropna(subset=O)) == len(S06)
J = pd.read_parquet(PT.TBCM_TARGET).rename(columns={'Ps': 'PS'})
J = J[J.a_LCA == .6].reset_index(drop=True)
M = pd.read_csv(PT.BM_TARGET).rename(columns={'Ps': 'PS'})
M = M[M.ACFL > 30].dropna(subset=O).reset_index(drop=True)
print('targets: BM', len(M), 'TBCM', len(J))
k = S06.sample(3000, random_state=0); sx = StandardScaler().fit(k[F].values)
ref = RandomForestRegressor(20, random_state=42).fit(sx.transform(k[F].values), k[O].values)
d = forest(k[F].values, k[O].values, M[F].values[:500], 20) - ref.predict(sx.transform(M[F].values[:500]))
print('self-test vs sklearn, max abs diff', abs(d).max(), flush=True)
assert abs(d).max() < 1e-9
Q = np.r_[M[F].values, J[F].values]; out = {}
for nm, o in (('lca06_O5', O), ('lca06_O4', O[:4])):
    t = time.time(); p = forest(S06[F].values, S06[o].values, Q)
    out['BM_' + nm] = p[:len(M)]; out['TBCM_' + nm] = p[len(M):]
    print(nm, len(S06), 'rows', round(time.time() - t), 's', flush=True)
    np.savez(os.path.join(PT.CACHE, 'src_preds_lca06.npz'), **out)
