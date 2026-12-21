"""
Learning-curve statistics for the paper (Figs. 3-4, Table II): eight configurations
plus source-alone, on one target per call, all from paper_methods.py.

  configurations : PR / RF / NN fit on the target alone, the same three with
                   optimized transfer (TransPR / TransRF / TransNN blend), TabPFN
                   joint multi-output head and TabPFN single-output heads.
  source         : BCM at a_LCA = 0.6 (180,471 rows), data/bcm_source.parquet
  targets        : tbcm  data/tbcm_target.parquet at a_LCA = 0.6 (43,102 rows)
                   bm    data/bm_target.csv with ACFL > 30 (4,647 rows)
  protocol       : N in {10, 20, 50, 100, 200, 500}, seeds 42-46; for each seed N
                   training rows, then 1,000 test rows from the rest. Every method
                   sees the same rows.

TabPFN never sees the source, so its results do not depend on it. With
--no-tabpfn the TabPFN entries already in the output JSON are kept as they are
(the October run, local tabpfn 2.0.9 with the v2 weights; the train/test rows are
identical, checked on 2026-12-21) and only the other configurations are rerun.

  python paper_stats.py tbcm               # everything (~40 min, TabPFN on CPU)
  python paper_stats.py bm --no-tabpfn     # keep stored TabPFN, rerun the rest

Writes results/{tbcm,bm}_paper_stats.json incrementally.
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as PT  # noqa: E402
import paper_methods as PM  # noqa: E402

FEATURES = ["a_CT", "a_TA", "PS"]
OUTPUTS = ["F0", "SPL", "ACFL", "PC"]
LCA_SLICE = 0.6
N_GRID = [10, 20, 50, 100, 200, 500]
N_SEEDS = 5
TEST_POOL = 1000
RANDOM_STATE = 42

METHODS = ["PR_base", "RF_base", "NN_base",
           "PR_trans", "RF_trans", "NN_trans",
           "TabPFN", "TabPFN_joint", "Source"]
TABPFN_METHODS = ["TabPFN", "TabPFN_joint"]


def load_source():
    src = pd.read_parquet(PT.BCM_SOURCE).rename(columns={"Ps": "PS"})
    src = src[np.isclose(src["a_LCA"], LCA_SLICE)]
    return src.dropna(subset=OUTPUTS)[FEATURES + OUTPUTS].reset_index(drop=True)


def load_target(target):
    if target == "tbcm":
        t = pd.read_parquet(PT.TBCM_TARGET).rename(columns={"Ps": "PS"})
        t = t[t["a_LCA"] == LCA_SLICE]
        label = f"tbcm_target.parquet (a_LCA={LCA_SLICE})"
    else:
        t = pd.read_csv(PT.BM_TARGET).rename(columns={"Ps": "PS"})
        t = t[t["ACFL"] > 30]
        label = "bm_target.csv (ACFL > 30)"
    return t.dropna(subset=OUTPUTS)[FEATURES + OUTPUTS].reset_index(drop=True), label


def main():
    target = sys.argv[1] if len(sys.argv) > 1 else ""
    if target not in ("tbcm", "bm"):
        sys.exit("usage: python paper_stats.py {tbcm,bm} [--no-tabpfn]")
    use_tabpfn = "--no-tabpfn" not in sys.argv
    out_json = os.path.join(PT.RESULTS, f"{target}_paper_stats.json")
    t_start = time.time()

    src = load_source()
    tgt, tgt_label = load_target(target)
    print(f"{target}: source {len(src)} rows | target {len(tgt)} rows")

    kept = {}
    if not use_tabpfn and os.path.exists(out_json):
        with open(out_json) as fh:
            old = json.load(fh)
        kept = {metric: {m: old[metric].get(m, {}) for m in TABPFN_METHODS}
                for metric in ("r2", "nrmse")}
        print(f"  keeping stored TabPFN results from {os.path.relpath(out_json, PT.ROOT)}")
    elif use_tabpfn:
        use_tabpfn = PM.enable_tabpfn()
        print(f"  TabPFN backend ({PM.TABPFN_MODEL}): {'OK' if use_tabpfn else 'FAILED'}")

    Xs, Ys = src[FEATURES].values, src[OUTPUTS].values
    source_models = {}
    for fam in ["PR", "RF", "NN"]:
        t0 = time.time()
        source_models[fam] = PM.SOURCE_FAMILIES[fam].fit(Xs, Ys, n_hint=len(Xs))
        print(f"  [{fam}] source fit in {time.time() - t0:.1f}s", flush=True)

    results = {
        "_meta": {
            "n_grid": N_GRID, "n_seeds": N_SEEDS, "test_pool": TEST_POOL,
            "outputs": OUTPUTS, "features": FEATURES,
            "target": tgt_label, "target_rows": int(len(tgt)),
            "source": f"bcm_source.parquet (a_LCA={LCA_SLICE})", "source_rows": int(len(src)),
            "blend_weights": "out-of-fold stacking, K=min(5,N), non-negative, normalised",
            "tabpfn_joint_max_rows": PM.TABPFN_JOINT_MAX_ROWS,
            "tabpfn_model": PM.TABPFN_MODEL,
            "tabpfn_results": "rerun" if use_tabpfn else "kept from the stored run",
        },
        "r2": {m: {} for m in METHODS},
        "nrmse": {m: {} for m in METHODS},
        "weights": {f: {} for f in ["PR", "RF", "NN"]},
    }
    for metric in kept:
        results[metric].update(kept[metric])

    for n in N_GRID:
        print(f"\n--- N = {n} ---")
        acc_r2 = {m: {o: [] for o in OUTPUTS} for m in METHODS}
        acc_nr = {m: {o: [] for o in OUTPUTS} for m in METHODS}
        wacc = {f: [] for f in ["PR", "RF", "NN"]}

        for s in range(N_SEEDS):
            rs = RANDOM_STATE + s
            tr = tgt.sample(n=n, random_state=rs)
            pool = tgt.drop(tr.index)
            te = pool.sample(n=min(TEST_POOL, len(pool)), random_state=rs)
            Xtr, Ytr = tr[FEATURES].values, tr[OUTPUTS].values
            Xte, Yte = te[FEATURES].values, te[OUTPUTS].values

            preds = {}
            for fam in ["PR", "RF", "NN"]:
                tp, bp, w = PM.optimized_transfer(
                    PM.FAMILIES[fam], Xtr, Ytr, Xte, source_models[fam], seed=rs)
                preds[f"{fam}_trans"] = tp
                preds[f"{fam}_base"] = bp
                wacc[fam].append(w.tolist())

            preds["Source"] = source_models["RF"].predict(Xte)

            if use_tabpfn:
                t0 = time.time()
                preds["TabPFN"] = PM.tabpfn_predict(Xtr, Ytr, Xte, seed=rs)
                if PM.tabpfn_joint_fits(n, len(OUTPUTS)):
                    preds["TabPFN_joint"] = PM.tabpfn_joint_predict(Xtr, Ytr, Xte, seed=rs)
                print(f"    seed {s}: TabPFN {time.time() - t0:.0f}s", flush=True)

            for m, p in preds.items():
                for j, o in enumerate(OUTPUTS):
                    acc_r2[m][o].append(PM.r2(Yte[:, j], p[:, j]))
                    acc_nr[m][o].append(PM.nrmse(Yte[:, j], p[:, j]))

        for m in METHODS:
            if not acc_r2[m][OUTPUTS[0]]:
                continue
            results["r2"][m][str(n)] = {
                o: {"mean": float(np.mean(acc_r2[m][o])),
                    "std": float(np.std(acc_r2[m][o], ddof=1)) if len(acc_r2[m][o]) > 1 else 0.0,
                    "runs": [float(v) for v in acc_r2[m][o]]}
                for o in OUTPUTS}
            results["nrmse"][m][str(n)] = {
                o: {"mean": float(np.nanmean(acc_nr[m][o])),
                    "std": float(np.nanstd(acc_nr[m][o], ddof=1)) if len(acc_nr[m][o]) > 1 else 0.0,
                    "runs": [float(v) for v in acc_nr[m][o]]}
                for o in OUTPUTS}
        for f in ["PR", "RF", "NN"]:
            results["weights"][f][str(n)] = np.mean(np.array(wacc[f]), axis=0).tolist()

        shown = [m for m in METHODS if str(n) in results["r2"][m]]
        print("    F0 R2:  " + "  ".join(
            f"{m}={results['r2'][m][str(n)]['F0']['mean']:+.3f}" for m in shown), flush=True)

        with open(out_json, "w") as fh:
            json.dump(results, fh, indent=2)

    results["_meta"]["elapsed_s"] = time.time() - t_start
    with open(out_json, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nDone in {time.time() - t_start:.0f}s -> {out_json}")


if __name__ == "__main__":
    main()
