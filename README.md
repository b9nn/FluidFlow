# Data-efficient surrogates for vocal-fold models

Code and data for the manuscript *Data-efficient surrogates for vocal-fold models: a comparison of low-N regression strategies* (Gladney, Camazzola, Parra, Ibarra, Zañartu, Peterson). The manuscript itself is on Overleaf.

We map muscle activations and subglottal pressure (`a_CT, a_TA, P_S`) to `f_o`, SPL, ACFL and `P_C` with only N = 10–500 simulations of a target vocal-fold model. We compare four approaches:

- target-only RF and NN;
- source-based transfer from a cheap body-cover model (BCM): TransRF and NN transfer;
- the pretrained tabular model TabPFN, which needs no source;
- all evaluated on two targets: the closely related TBCM and the structurally different beam–membrane model (BM).

## Layout

```
data/          the three datasets the paper uses, plus older extras (see data/README.md)
pipeline/      scripts that produce the paper's numbers and figures; results/ and figures/ hold their output
matlab/bm/     how the BM dataset was generated (the BM solver itself is not included)
exploratory/   earlier experiments, kept for reference (see "Exploratory work" below)
docs/          design notes, decision log (docs/DECISIONS.md), BM governing equations
team/          Ben and Callum's working notes and task board
paper/         an older LaTeX copy of the manuscript; Overleaf is the current version
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The datasets aren't in git, because they're unpublished. Ask Ben for them and put them in `data/` as listed in `data/README.md`.

Developed with Python 3.13 on Windows. The scripts resolve every path from their own location, so you can run them from any directory.

## Reproduce the results

```bash
bash pipeline/run_all.sh         # about 75 min on a 14-core laptop; logs go to pipeline/logs/
```

Or run the steps one at a time, in this order:

| Step | Script | Produces |
|---|---|---|
| 1 | `pipeline/lca06_source_rf.py` | BCM source RF (a_LCA = 0.6) predictions at every target row → `pipeline/cache/` |
| 2 | `pipeline/lca06_transrf.py` | TransRF, target-only RF and source-alone R²/nRMSE for N = 10–500 → `results/transrf_lca06.json` |
| 3 | `pipeline/lca06_nn_transfer.py TBCM_blend` then `BM_blend` | NN transfer curves → `results/nn_lca06_*.json` |
| 4 | `pipeline/lca06_table_ii.py` | Table II source-dependent cells → `results/table_ii_lca06.md` |
| 5 | `pipeline/maps_source_rf.py` | Source predictions on the activation-map grids → `pipeline/cache/` |
| 6 | `pipeline/maps_transrf.py` | TransRF f_o maps at N = 10, 100, 1000, seeds 42–46 → `results/maps_transrf.json` |
| 7 | `pipeline/maps_table_iii.py` | Table III TransRF columns and the map figures → `results/table_iii_transrf.md`, `figures/maps_*_F0.png` |

The committed `pipeline/results/` and `pipeline/figures/` come from the 2026-12-01 run of these scripts. Running them again reproduces those values exactly; the 2026-12-05 check is in `docs/DECISIONS.md`. Close other heavy programs first: the source random forests are memory-hungry.

Shared protocol, in `pipeline/paper_methods.py`:
- seeds 42–46;
- for each seed, N training rows sampled at random from the target, then 1,000 test rows from the rest;
- every method sees the same rows;
- R² and range-normalised RMSE per output, averaged over the five seeds.

## Where each part of the paper comes from

| Paper item | Source | Status |
|---|---|---|
| Table I, dataset descriptions | `data/README.md`, `matlab/bm/` | Complete |
| Table II: TransRF, target-only RF, source-alone lines | `pipeline/lca06_*` | Reproducible |
| Table II and learning curves: NN transfer (three-branch blend) | `pipeline/lca06_nn_transfer.py *_blend`, `pipeline/paper_stats.py` | Reproducible |
| Frozen NN (source NN, first k layers frozen, rest fine-tuned) | `pipeline/lca06_nn_transfer.py *_freeze` | Reproducible; k = 0, 1, 2 reported, k still to be chosen for Methods |
| Learning curves (Figs. 3–4), all eight configurations incl. target-only NN and both TabPFN heads; Table II TabPFN columns | `pipeline/paper_stats.py`, `pipeline/paper_figures.py` | Reproducible |
| Table III TransRF columns, map figures | `pipeline/maps_*` | Reproducible |
| Activation maps (Figs. 5–6) and Table III, TabPFN and TransRF on one protocol | `pipeline/motor_maps.py`, `pipeline/paper_figures.py` (`maperr.tex`) | Reproducible |

### What is not reproducible yet

- **TabPFN is not rerun by `run_all.sh`.** TabPFN only sees target rows, so the BCM source does not affect it. `run_all.sh` keeps the stored TabPFN results in `pipeline/results/` (October run, local `tabpfn` 2.0.9 with the v2 weights, identical train/test rows); drop `--no-tabpfn` to rerun it (about 1.5 h more on CPU). The pipeline runs TabPFN locally, so no data leaves the machine.
- **Regenerating the BM data.** That needs Sean Peterson's beam–membrane solver, which isn't redistributed here. `matlab/bm/` documents exactly how it was called.

## Exploratory work

`exploratory/` holds the project's earlier experiments, kept as they were:
- `Beam_Membrane/`, `TBCM/`, `JASA/`: transfer methods, autoencoders, GP/TabPFN baselines, heatmaps, Draft 5 statistics;
- `VocalFoldRegression/`: the original male/female BCM regressors;
- `paper_out/`: the Draft 5 build;
- `archive/`.

These scripts read data from their own folders, so run this once first:

```bash
python exploratory/setup_data.py   # copies data/ into the places those scripts expect (gitignored)
```

Notable earlier versions of paper components:

- `exploratory/Beam_Membrane/BM_PaperStats.py` and `exploratory/TBCM/TBCM_PaperStats.py`: the August all-method learning curves (RF, NN, TransRF, NN transfer, independent TabPFN). They use the BCM source with **all** 360,750 rows, and TBCM with F0/SPL only.
- `exploratory/Beam_Membrane/BM_Extended_TabPFN.py` and `exploratory/TBCM/TBCM_Extended_TabPFN.py`: joint vs independent TabPFN up to N = 200. They use `a_LCA` as a fourth input.
- `exploratory/*/..._MotorMaps.py`: the first activation-map scripts.

The TabPFN scripts use `tabpfn-client`, which sends the training data to Prior Labs' cloud service and needs a free account token. Get permission from the data owners before running them on these datasets.

The `VocalFoldRegression/` scripts also need `MaleBCM.csv` and `FemaleBCM.csv`, which aren't in the repo.

## Contact

- Ben Gladney: `pipeline/`, `VocalFoldRegression/`.
- Callum Camazzola: `exploratory/Beam_Membrane/`, `exploratory/TBCM/`, `paper_methods.py`.
- Jesús Parra: BCM and TBCM data.
- Sean Peterson: BM solver.
