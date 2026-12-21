"""
Accuracy-vs-N figures and tables for the paper, both targets.

Reads the results written by paper_stats.py (and motor_maps.py for the map
table) and writes figures/ and results/tables/. No number in a table is typed
by hand.

Figures (same layout and axis limits for TBCM and BM):
  metrics_full_{tbcm,bm}.pdf     all eight configurations (Jesus's Slide 3 layout)
  metrics_compact_{tbcm,bm}.pdf  TabPFN vs RF and NN, alone and transfer (Slides 6-7)
Tables:
  full_n50_{tbcm,bm}.tex         R2 / nRMSE at N=50, all configurations (Slide 4)
  compact_n50.tex                both targets, RF alone / TransRF / TabPFN
  maperr.tex                     image-level f_o MAE / RMSE (Hz) from the motor maps
Plus numbers.json: the quantities the manuscript text quotes.

  python paper_figures.py
"""

from __future__ import annotations

import json
import os

import numpy as np

import paper_figstyle as FS
import paths as PT
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

REPO = FS.REPO
STATS = {"tbcm": os.path.join(PT.RESULTS, "tbcm_paper_stats.json"),
         "bm": os.path.join(PT.RESULTS, "bm_paper_stats.json")}
MAPS = os.path.join(PT.RESULTS, "motor_map_results.json")

# legend fills column-wise, so this order gives one legend column per family
FULL = ["PR_base", "PR_trans", "RF_base", "RF_trans", "NN_base", "NN_trans",
        "TabPFN_joint", "TabPFN"]
COMPACT = ["RF_base", "RF_trans", "NN_base", "NN_trans", "TabPFN_joint", "TabPFN"]
TABLE_N = "50"
TABLE_COLS = ["PR_base", "RF_base", "NN_base", "PR_trans", "RF_trans", "NN_trans",
              "TabPFN_joint"]


def load(dom):
    with open(STATS[dom]) as fh:
        return json.load(fh)


def series(d, metric, method, output):
    block = d[metric].get(method, {})
    ns = sorted(int(n) for n in block if output in block[n])
    return (np.array(ns),
            np.array([block[str(n)][output]["mean"] for n in ns]),
            np.array([block[str(n)][output]["std"] for n in ns]))


def metrics_figure(dom, methods, name):
    d = load(dom)
    fig, axes = plt.subplots(2, len(FS.OUTPUTS), figsize=(7.0, 3.9), sharex=True,
                             constrained_layout=True)
    for k, out in enumerate(FS.OUTPUTS):
        for r, metric in enumerate(["r2", "nrmse"]):
            ax = axes[r, k]
            for m in methods:
                ns, mu, sd = series(d, metric, m, out)
                if not len(ns):
                    continue
                _, fam, ls, lw = FS.METHOD_STYLE[m]
                c = FS.FAMILY_COLOR[fam]
                ax.plot(ns, mu, color=c, ls=ls, lw=lw, marker=FS.FAMILY_MARKER[fam],
                        ms=3.5 if lw < 2 else 4.5, zorder=3 if m == "TabPFN_joint" else 2)
                if m in ("TabPFN_joint", "RF_trans"):
                    ax.fill_between(ns, mu - sd, mu + sd, color=c, alpha=0.15, lw=0)
            ax.set_xscale("log")
            ax.set_xlim(*FS.N_LIM)
            ax.grid(alpha=0.6)
            if r == 0:
                ax.set_ylim(*FS.R2_LIM)
                ax.axhline(0, color=FS.GRAY, lw=0.6, ls=":")
                ax.set_title(FS.OUTPUT_LABEL[out], fontsize=9)
                src = d["r2"].get("Source", {})
                vals = [src[n][out]["mean"] for n in src if out in src[n]]
                if vals:
                    v = np.mean(vals)
                    ax.text(0.97, 0.03, f"source alone\n$R^2={v:.2f}$",
                            transform=ax.transAxes, ha="right", va="bottom",
                            fontsize=6.5, color=FS.GRAY)
            else:
                ax.set_ylim(*FS.NRMSE_LIM[out])
                ax.set_xlabel("$N$")
        axes[0, 0].set_ylabel("$R^2$")
        axes[1, 0].set_ylabel("nRMSE")
    handles = [Line2D([], [], color=FS.FAMILY_COLOR[FS.METHOD_STYLE[m][1]],
                      ls=FS.METHOD_STYLE[m][2], lw=FS.METHOD_STYLE[m][3],
                      marker=FS.FAMILY_MARKER[FS.METHOD_STYLE[m][1]], ms=4,
                      label=FS.METHOD_STYLE[m][0]) for m in methods]
    fig.legend(handles=handles, loc="outside lower center",
               ncol=4 if len(methods) > 6 else min(len(methods), 3), frameon=False)
    FS.save(fig, f"{name}_{dom}")


def _cell(v, best, fmt="{:.2f}"):
    s = fmt.format(v)
    return f"\\textbf{{{s}}}" if best else s


def full_table(dom):
    d = load(dom)
    lines = []
    for metric, better in [("r2", max), ("nrmse", min)]:
        lines.append(f"\\multicolumn{{8}}{{l}}{{\\textit{{{'$R^2$ (higher is better)' if metric == 'r2' else 'nRMSE (lower is better)'}}}}} \\\\")
        for out in FS.OUTPUTS:
            vals = [d[metric][m][TABLE_N][out]["mean"] for m in TABLE_COLS]
            b = better(vals)
            cells = " & ".join(_cell(v, round(v, 2) == round(b, 2)) for v in vals)
            lines.append(f"{FS.OUTPUT_LABEL[out]} & {cells} \\\\")
        if metric == "r2":
            lines.append("\\midrule")
    body = "\n".join(lines)
    tex = f"""\\begin{{tabular}}{{lccc@{{\\hskip 1.2em}}ccc@{{\\hskip 1.2em}}c}}
\\toprule
& \\multicolumn{{3}}{{c}}{{Fit on target alone}} & \\multicolumn{{3}}{{c}}{{Optimized transfer}} & No source \\\\
\\cmidrule(lr){{2-4}}\\cmidrule(lr){{5-7}}\\cmidrule(lr){{8-8}}
Output & PR & RF & NN & PR & RF & NN & TabPFN \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
"""
    _write_table(f"full_n50_{dom}.tex", tex)


def compact_table():
    rows = []
    for dom in ["tbcm", "bm"]:
        d = load(dom)
        for i, out in enumerate(FS.OUTPUTS):
            vals = [d["r2"][m][TABLE_N][out]["mean"] for m in ["RF_base", "RF_trans", "TabPFN_joint"]]
            b = max(vals)
            lead = dom.upper() if i == 0 else ""
            rows.append(f"{lead} & {FS.OUTPUT_LABEL[out]} & " +
                        " & ".join(_cell(v, round(v, 2) == round(b, 2)) for v in vals) + " \\\\")
        rows.append("\\midrule")
    body = "\n".join(rows[:-1])
    tex = f"""\\begin{{tabular}}{{llccc}}
\\toprule
Target & Output & RF, target alone & TransRF & TabPFN \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
"""
    _write_table("compact_n50.tex", tex)


def maperr_table():
    if not os.path.exists(MAPS):
        print("  (no motor-map results yet; maperr.tex skipped)")
        return
    with open(MAPS) as fh:
        mm = json.load(fh)
    rows = []
    for dom in ["tbcm", "bm"]:
        if dom not in mm:
            continue
        for i, n in enumerate(mm["_meta"]["fig_ns"]):
            sw = mm[dom]["sweep"][str(n)]
            t, r = sw["TabPFN"]["F0"], sw["Transfer"]["F0"]
            lead = dom.upper() if i == 0 else ""
            rows.append(f"{lead} & {n} & {t['mae']:.1f} / {t['rmse']:.1f} & "
                        f"{r['mae']:.1f} / {r['rmse']:.1f} \\\\")
        rows.append("\\midrule")
    tex = f"""\\begin{{tabular}}{{llcc}}
\\toprule
Target & $N$ & TabPFN (MAE / RMSE) & TransRF (MAE / RMSE) \\\\
\\midrule
{chr(10).join(rows[:-1])}
\\bottomrule
\\end{{tabular}}
"""
    _write_table("maperr.tex", tex)


def _write_table(name, tex):
    os.makedirs(FS.TABLE_DIR, exist_ok=True)
    with open(os.path.join(FS.TABLE_DIR, name), "w") as fh:
        fh.write(tex)
    print(f"  saved: {os.path.relpath(os.path.join(FS.TABLE_DIR, name), REPO)}")


def numbers():
    """Every quantity the Results text quotes, so the prose can be checked."""
    out = {}
    for dom in ["tbcm", "bm"]:
        d = load(dom)
        r2 = d["r2"]
        nd = out[dom] = {"meta": {k: d["_meta"].get(k) for k in
                                  ("target", "target_rows", "tabpfn_model", "n_grid")}}
        for o in FS.OUTPUTS:
            ns = sorted(int(n) for n in r2["TabPFN_joint"])
            win = {n: ("transfer" if r2["RF_trans"][str(n)][o]["mean"] >
                       r2["TabPFN_joint"][str(n)][o]["mean"] else "tabpfn") for n in ns}
            best_tr = {n: max(("PR_trans", "RF_trans", "NN_trans"),
                              key=lambda m: r2[m][str(n)][o]["mean"]) for n in ns}
            nd[o] = {
                "r2": {m: {n: round(r2[m][n][o]["mean"], 3) for n in r2[m]}
                       for m in r2 if r2[m]},
                "transrf_vs_tabpfn_winner": win,
                "best_transfer_family": best_tr,
                "transrf_minus_rfbase": {n: round(r2["RF_trans"][str(n)][o]["mean"] -
                                                  r2["RF_base"][str(n)][o]["mean"], 3) for n in ns},
            }
        nd["blend_weights"] = d.get("weights", {})
    with open(os.path.join(FS.TABLE_DIR, "numbers.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"  saved: {os.path.relpath(os.path.join(FS.TABLE_DIR, 'numbers.json'), REPO)}")


def main():
    FS.apply()
    for dom in ["tbcm", "bm"]:
        metrics_figure(dom, FULL, "metrics_full")
        metrics_figure(dom, COMPACT, "metrics_compact")
        full_table(dom)
    compact_table()
    maperr_table()
    numbers()


if __name__ == "__main__":
    main()
