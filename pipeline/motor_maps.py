"""
Activation-map reconstruction for both targets (paper Figs. on motor-control maps).

One protocol for TBCM and BM: every method is fit on N rows drawn from the full
target dataset (inputs [a_CT, a_TA, PS], the paper's fixed schema) and asked to
reconstruct the (a_CT x a_TA) plane at a fixed pressure. Methods come from
paper_methods.py, so the map results use the same TabPFN and optimized transfer
as the accuracy-vs-N statistics.

  TBCM : reference = the real ODE solution on the 40 x 40 grid at PL = 1000 Pa
         (tbcm_target, a_LCA = 0.6; the JASA paper's 1 kPa slice). Each cell is
         queried at its own realised PS. Non-phonating cells stay blank. The
         slice's rows are removed from the training pool, so the map is always
         evaluated on simulations the models never saw.
  BM   : randomly sampled, so there is no grid to reshape. The reference is a
         dense RF fit to all 4,647 phonating rows, evaluated on a 40 x 40 grid at
         BM's median PS. Labelled as a reference, not ground truth.

Axes follow the JASA convention: a_TA on x, a_CT on y.

Source: BCM at a_LCA = 0.6 (data/bcm_source.parquet), RF family. Seeds 42-44: the
map panels show seed 42; the sweep (and Table III) is the mean over the 3 seeds.

Produces (figures/):
  {tbcm,bm}_motor_map_{F0,SPL}.pdf   rows N = 10/100/1000; cols reference | TabPFN | TransRF
  motor_map_error.pdf                image-level nRMSE vs N
and results/motor_map_results.json (per-output nRMSE, R2, MAE, RMSE per N).

TabPFN never sees the source. With --no-tabpfn the TabPFN sweep and maps already
in the JSON are kept and only TransRF / target-only RF are rerun.

  python motor_maps.py               # full run (~12 min, TabPFN on CPU)
  python motor_maps.py --no-tabpfn   # keep stored TabPFN, rerun the rest
  python motor_maps.py --replot      # figures from stored JSON only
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
import paper_figstyle as FS  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

FEATURES = ["a_CT", "a_TA", "PS"]
OUTPUTS = ["F0", "SPL"]
UNITS = {"F0": "Hz", "SPL": "dB"}
LCA_SLICE = 0.6
PL_SLICE = 1000
FIG_NS = [10, 100, 1000]
SWEEP_NS = [10, 25, 50, 100, 200, 400, 800, 1000]
N_SEEDS = 3
RANDOM_STATE = 42
METHODS = ["TabPFN", "Transfer", "Baseline"]

OUT_JSON = os.path.join(PT.RESULTS, "motor_map_results.json")


def load_source():
    src = pd.read_parquet(PT.BCM_SOURCE).rename(columns={"Ps": "PS"})
    src = src[np.isclose(src["a_LCA"], LCA_SLICE)]
    return src.dropna(subset=OUTPUTS)[FEATURES + OUTPUTS].reset_index(drop=True)


def tbcm_domain():
    """Returns (query grid rows, mask of valid cells on the 40x40 grid, a_CT, a_TA,
    training pool). Grid rows are ordered a_TA-major to reshape as (n_TA, n_CT)."""
    d = pd.read_parquet(PT.TBCM_TARGET).rename(columns={"Ps": "PS"})
    d = d[d["a_LCA"] == LCA_SLICE].dropna(subset=FEATURES + OUTPUTS)
    ct, ta = np.sort(d["a_CT"].unique()), np.sort(d["a_TA"].unique())
    on_slice = d["PL"] == PL_SLICE
    g = d[on_slice].set_index(["a_TA", "a_CT"])
    full = pd.MultiIndex.from_product([ta, ct], names=["a_TA", "a_CT"])
    mask = full.isin(g.index)
    grid = g.reindex(full[mask]).reset_index()[FEATURES + OUTPUTS]
    pool = d[~on_slice][FEATURES + OUTPUTS].reset_index(drop=True)
    return grid, mask, ct, ta, pool


def bm_domain(n_side=40):
    d = pd.read_csv(PT.BM_TARGET).rename(columns={"Ps": "PS"})
    d = d[d["ACFL"] > 30].dropna(subset=FEATURES + OUTPUTS)
    d = d[FEATURES + OUTPUTS].reset_index(drop=True)
    dense = PM.RFFamily().fit(d[FEATURES].values, d[OUTPUTS].values, n_hint=len(d))
    ct = np.linspace(d["a_CT"].min(), d["a_CT"].max(), n_side)
    ta = np.linspace(d["a_TA"].min(), d["a_TA"].max(), n_side)
    TA, CT = np.meshgrid(ta, ct, indexing="ij")          # a_TA-major
    X = np.column_stack([CT.ravel(), TA.ravel(),
                         np.full(CT.size, float(d["PS"].median()))])
    grid = pd.DataFrame(X, columns=FEATURES)
    grid[OUTPUTS] = dense.predict(X)
    mask = np.ones(CT.size, dtype=bool)
    return grid, mask, ct, ta, d, float(d["PS"].median())


def _metrics(y, p):
    err = p - y
    return {"nrmse": PM.nrmse(y, p), "r2": PM.r2(y, p),
            "mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2)))}


def run_domain(name, grid, pool, source_model, use_tabpfn, kept=None):
    Xg, Yg = grid[FEATURES].values, grid[OUTPUTS].values
    out = {"sweep": {}, "maps": {}}
    for n in SWEEP_NS:
        acc = {m: {o: [] for o in OUTPUTS} for m in METHODS}
        for s in range(N_SEEDS):
            rs = RANDOM_STATE + s
            tr = pool.sample(n=n, random_state=rs)
            Xtr, Ytr = tr[FEATURES].values, tr[OUTPUTS].values
            tp, bp, _ = PM.optimized_transfer(PM.RFFamily(), Xtr, Ytr, Xg,
                                              source_model, seed=rs)
            preds = {"Transfer": tp, "Baseline": bp}
            if use_tabpfn:
                preds["TabPFN"] = PM.tabpfn_predict(Xtr, Ytr, Xg, seed=rs)
            for m, p in preds.items():
                for j, o in enumerate(OUTPUTS):
                    acc[m][o].append(_metrics(Yg[:, j], p[:, j]))
                if s == 0 and n in FIG_NS:
                    out["maps"].setdefault(str(n), {})[m] = p.tolist()
        out["sweep"][str(n)] = {
            m: {o: {k: float(np.mean([r[k] for r in acc[m][o]])) for k in acc[m][o][0]}
                for o in OUTPUTS}
            for m in METHODS if acc[m][OUTPUTS[0]]}
        if kept:
            out["sweep"][str(n)]["TabPFN"] = kept["sweep"][str(n)]["TabPFN"]
            if str(n) in kept["maps"]:
                out["maps"][str(n)]["TabPFN"] = kept["maps"][str(n)]["TabPFN"]
        line = "  ".join(f"{m} F0 MAE={out['sweep'][str(n)][m]['F0']['mae']:.1f}"
                         for m in out["sweep"][str(n)])
        print(f"  [{name}] N={n:>4}  {line}", flush=True)
    return out


def _surface(values, mask, ct, ta):
    Z = np.full(len(ta) * len(ct), np.nan)
    Z[np.asarray(mask)] = values
    return Z.reshape(len(ta), len(ct))


def _contour_levels(output, vmin, vmax):
    step = {"F0": 50 if vmax - vmin > 150 else 10, "SPL": 10 if vmax - vmin > 30 else 5}[output]
    return np.arange(np.ceil(vmin / step) * step, vmax, step)


def plot_maps(res, dom, output):
    ct, ta = np.array(res["grid"]["a_CT"]), np.array(res["grid"]["a_TA"])
    mask = np.array(res["grid"]["mask"])
    j = OUTPUTS.index(output)
    truth = _surface(np.array(res["truth"])[:, j], mask, ct, ta)
    vmin, vmax = np.nanmin(truth), np.nanmax(truth)
    levels = _contour_levels(output, vmin, vmax)
    ref_label = "Ground truth (TBCM)" if dom == "tbcm" else "Dense reference (BM)"
    ns = [n for n in FIG_NS if str(n) in res["maps"]]
    cols = [(ref_label, None)] + [(lab, key) for lab, key in
                                  [("TabPFN", "TabPFN"), ("TransRF", "Transfer")]
                                  if key in res["maps"][str(ns[0])]]

    fig, axes = plt.subplots(len(ns), len(cols), figsize=(2.2 * len(cols), 1.85 * len(ns) + 0.35),
                             sharex=True, sharey=True, constrained_layout=True)
    for i, n in enumerate(ns):
        for k, (label, key) in enumerate(cols):
            ax = axes[i, k]
            Z = truth if key is None else _surface(
                np.array(res["maps"][str(n)][key])[:, j], mask, ct, ta)
            im = ax.pcolormesh(ta, ct, Z.T, cmap="viridis", vmin=vmin, vmax=vmax,
                               shading="nearest", rasterized=True)
            cs = ax.contour(ta, ct, Z.T, levels=levels, colors="k", linewidths=0.5)
            ax.clabel(cs, fontsize=6, fmt="%g", inline_spacing=2)
            ax.set_aspect("equal")
            if i == 0:
                ax.set_title(label, fontsize=9)
            if k == 0:
                ax.set_ylabel(f"$N={n}$\n$a_{{CT}}$")
            if i == len(ns) - 1:
                ax.set_xlabel("$a_{TA}$")
    fig.colorbar(im, ax=axes, shrink=0.6, label=f"{FS.OUTPUT_LABEL[output]} ({UNITS[output]})")
    FS.save(fig, f"{dom}_motor_map_{output}")


def plot_error(results):
    """Image-level f_o nRMSE vs N, both targets side by side on one y-scale."""
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.3), sharey=True, constrained_layout=True)
    style = {"TabPFN": (FS.FAMILY_COLOR["TabPFN"], "o", "-", "TabPFN"),
             "Transfer": (FS.FAMILY_COLOR["RF"], "s", "-", "TransRF"),
             "Baseline": (FS.FAMILY_COLOR["RF"], "s", "--", "RF, target alone")}
    for ax, dom in zip(axes, ["tbcm", "bm"]):
        if dom not in results:
            continue
        res = results[dom]
        ns = sorted(int(k) for k in res["sweep"])
        for m, (c, mk, ls, lab) in style.items():
            if m not in res["sweep"][str(ns[0])]:
                continue
            ax.plot(ns, [res["sweep"][str(n)][m]["F0"]["nrmse"] for n in ns],
                    color=c, marker=mk, ls=ls, label=lab)
        ax.set_xscale("log")
        ax.set_xlabel("$N$ (target simulations)")
        ax.text(0.97, 0.95, FS.TARGET_LABEL[dom], transform=ax.transAxes,
                ha="right", va="top")
        ax.grid(alpha=0.6)
    axes[0].set_ylabel("image-level $f_o$ nRMSE")
    axes[0].set_ylim(bottom=0)
    axes[0].legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.88))
    FS.save(fig, "motor_map_error")


def plot_all(results):
    FS.apply()
    for dom in ["tbcm", "bm"]:
        if dom in results:
            for o in OUTPUTS:
                plot_maps(results[dom], dom, o)
    plot_error(results)


def main():
    if "--replot" in sys.argv:
        plot_all(json.load(open(OUT_JSON)))
        return
    use_tabpfn = "--no-tabpfn" not in sys.argv
    t0 = time.time()
    kept = {}
    if not use_tabpfn and os.path.exists(OUT_JSON):
        with open(OUT_JSON) as fh:
            old = json.load(fh)
        kept = {dom: old[dom] for dom in ("tbcm", "bm") if dom in old}
        print("Keeping the stored TabPFN sweep and maps")
    elif use_tabpfn:
        use_tabpfn = PM.enable_tabpfn()
        print(f"TabPFN backend ({PM.TABPFN_MODEL}): {'OK' if use_tabpfn else 'FAILED'}")

    src = load_source()
    source_model = PM.RFFamily().fit(src[FEATURES].values, src[OUTPUTS].values,
                                     n_hint=len(src))
    results = {"_meta": {"features": FEATURES, "outputs": OUTPUTS,
                         "fig_ns": FIG_NS, "sweep_ns": SWEEP_NS, "n_seeds": N_SEEDS,
                         "source": f"bcm_source.parquet (a_LCA={LCA_SLICE})",
                         "tabpfn_model": PM.TABPFN_MODEL,
                         "tabpfn_results": "rerun" if use_tabpfn else "kept from the stored run",
                         "tbcm_slice": f"tbcm_target a_LCA={LCA_SLICE}, PL={PL_SLICE}"}}

    print(f"\nTBCM: ODE ground truth at PL={PL_SLICE}, slice excluded from training")
    grid, mask, ct, ta, pool = tbcm_domain()
    print(f"  {len(grid)} phonating cells of {len(mask)} | training pool {len(pool)} rows")
    results["tbcm"] = run_domain("TBCM", grid, pool, source_model, use_tabpfn, kept.get("tbcm"))
    results["tbcm"].update(grid={"a_CT": ct.tolist(), "a_TA": ta.tolist(),
                                 "mask": np.asarray(mask).tolist()},
                           truth=grid[OUTPUTS].values.tolist())

    print("\nBM: dense full-data reference at median PS")
    grid, mask, ct, ta, pool, ps = bm_domain()
    results["_meta"]["bm_slice"] = f"PS={ps:.1f} (median of phonating rows)"
    results["bm"] = run_domain("BM", grid, pool, source_model, use_tabpfn, kept.get("bm"))
    results["bm"].update(grid={"a_CT": ct.tolist(), "a_TA": ta.tolist(),
                               "mask": mask.tolist()},
                         truth=grid[OUTPUTS].values.tolist())

    results["_meta"]["elapsed_s"] = time.time() - t0
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as fh:
        json.dump(results, fh)
    plot_all(results)
    print(f"\nDone in {time.time() - t0:.0f}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
