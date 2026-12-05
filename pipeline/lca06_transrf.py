import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths as PT
# Step 2. TransRF (out-of-fold NNLS, normalised to sum 1; paper_methods.optimized_transfer) with the
# a_LCA = 0.6 source RF predictions from lca06_source_rf.py. Same seeds 42-46, N values and test protocol as Q06/transrf_test.py.
# Also records target-only RF (sub-model A) and the source-alone R2 (mean over the same N x seed test sets).
import sys, json; sys.dont_write_bytecode = True
import numpy as np, pandas as pd
import paper_methods as PM
from sklearn.ensemble import RandomForestRegressor as RF
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
PM.RandomForestRegressor = lambda **k: RF(**{**k, 'n_jobs': 6})

F = ['a_CT', 'a_TA', 'PS']; O5 = ['F0', 'SPL', 'ACFL', 'PC', 'CPP']
J = pd.read_parquet(PT.TBCM_TARGET).rename(columns={'Ps': 'PS'})
J = J[J.a_LCA == .6].reset_index(drop=True)
M = pd.read_csv(PT.BM_TARGET).rename(columns={'Ps': 'PS'})
M = M[M.ACFL > 30].dropna(subset=O5).reset_index(drop=True)
P = np.load(os.path.join(PT.CACHE, 'src_preds_lca06.npz'))
fam = PM.FAMILIES['RF']; NS = [10, 20, 50, 100, 200, 500]
RES = {}


def w1(Z, y):
    r = LinearRegression(positive=True, fit_intercept=False).fit(Z, y); c = np.clip(r.coef_, 0, None)
    return np.ones(3) / 3 if c.sum() <= 0 else c / c.sum()


for tgt, df, cfg, O in (('BM', M, 'lca06_O5', O5), ('TBCM', J, 'lca06_O4', O5[:4]), ('BM', M, 'lca06_O4', O5[:4])):
    full = P[f'{tgt}_{cfg}']; X, Y = df[F].values, df[O].values
    r = {}
    for n in NS:
        acc = {}
        for rs in range(42, 47):
            tr = df.sample(n=n, random_state=rs).index
            te = df.drop(tr).sample(n=1000, random_state=rs).index
            Xa, Ya, sa = X[tr], Y[tr], full[tr]
            oof = np.zeros((n, len(O), 3))
            for a, b in KFold(min(5, n), shuffle=True, random_state=rs).split(Xa):
                oof[b] = np.stack(PM._submodel_predictions(fam, Xa[a], Ya[a], sa[a], Xa[b], sa[b], n), 2)
            st = np.stack(PM._submodel_predictions(fam, Xa, Ya, sa, X[te], full[te], n), 2)
            w = np.array([w1(oof[:, j], Ya[:, j]) for j in range(len(O))])
            if n == 10 and rs == 42:
                class Src:
                    def predict(self, q):
                        return sa if len(q) == n else full[te]
                tp, _, wt = PM.optimized_transfer(fam, Xa, Ya, X[te], Src(), seed=rs)
                print(tgt, cfg, 'equality with PM.optimized_transfer: pred',
                      abs(tp - np.einsum('tof,of->to', st, w)).max(), 'weights', abs(wt - w).max(), flush=True)
            pr = dict(TransRF=np.einsum('tof,of->to', st, w), RF=st[:, :, 0], SRC=full[te])
            for k, p in pr.items():
                acc.setdefault(k, []).append([[PM.r2(Y[te, j], p[:, j]), PM.nrmse(Y[te, j], p[:, j])] for j in range(len(O))])
        r[n] = {k: np.mean(v, 0) for k, v in acc.items()}
        print(tgt, cfg, 'N', n, 'TransRF R2', r[n]['TransRF'][:4, 0].round(4), 'SRC R2', r[n]['SRC'][:4, 0].round(4), flush=True)
    RES[f'{tgt}_{cfg}'] = {str(n): {k: v.tolist() for k, v in q.items()} for n, q in r.items()}
    json.dump(RES, open(os.path.join(PT.RESULTS, 'transrf_lca06.json'), 'w'))
