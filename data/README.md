# Data

These are unpublished simulation datasets, so **they aren't in git**. Ask Ben for the files and put them in this folder under the names below. Every script reads them from here. Please don't redistribute them before the paper is accepted.

```
data/bcm_source.parquet
data/tbcm_target.parquet
data/bm_target.csv
data/extras/bcm_male_54k.csv     # only for exploratory/
data/extras/tbcm_f0_spl.csv      # only for exploratory/
data/extras/bm_f0_spl.csv        # only for exploratory/
```

| File | Model | Rows | Rows the paper uses | Inputs in the paper | Outputs |
|---|---|---|---|---|---|
| `bcm_source.parquet` | Extended body-cover model (source) | 360,750 | **180,471** with `a_LCA == 0.6` | `a_CT, a_TA, PS` | `F0, SPL, ACFL, PC` (also CPP and other voice measures) |
| `tbcm_target.parquet` | Triangular body-cover model (near target) | 80,751 | **43,102** with `a_LCA == 0.6` | `a_CT, a_TA, PS` | `F0, SPL, ACFL, PC` |
| `bm_target.csv` | Beam–membrane model (far target) | 5,000 | **4,647** with `ACFL > 30` | `a_CT, a_TA, Ps` | `F0, SPL, ACFL, PC` (also `CPP`, `PC_loc`) |

Units: `F0` in Hz, `SPL` in dB re 20 µPa, `ACFL` in mL/s, `PC` in Pa, pressures in Pa. For the units of BM `PC`, see the note under the BM section.

## BCM source: `bcm_source.parquet`

- From the simulations of Parra et al. (2026), the earlier ML-regressor paper.
- Half the rows are `a_LCA = 0.5` and half `a_LCA = 0.6`. The paper uses only `a_LCA = 0.6`, to match the TBCM target.
- `a_CT` and `a_TA` run from 0 to 1 in steps of 0.01. `PL` is the 50 Pa grid (250–2000 Pa), and `PS` is the subglottal pressure the simulation produced (about 222–2,169 Pa). The surrogate input is `PS`. This BCM version has no coupled vocal tract.
- The only filter is the phonation criterion `ACFL > 30` mL/s, applied when the database was built. Every row passes it.

## TBCM target: `tbcm_target.parquet`

- Exported by Jesús Parra from the same database as Parra et al. (2026). It has the same rich outputs as the BCM source.
- The paper uses `a_LCA = a_IA = 0.6` and `a_PCA = 0` (43,102 rows). The other 37,649 rows are `a_LCA = 0.4`.
- `a_CT` and `a_TA` run from 0 to 1 in steps of 0.025, and `PL` from 500 to 2000 Pa in steps of 50. `F0` starts at 80 Hz, the lower bound of the fo detection algorithm.
- Phonation criterion: `ACFL > 30` mL/s.

## BM target: `bm_target.csv`

- Generated with Sean Peterson's beam–membrane solver, using `matlab/bm/Generate_BM_Dataset.m` and then `Generate_BM_Dataset_Extended.m`. See `matlab/bm/BM_EXTENDED_DATASET_METHODOLOGY.md`. The solver itself isn't in this repo.
- 5,000 independent uniform random draws, unseeded: `Ps` from 600 to 1000 Pa, `a_CT` and `a_TA` from 0 to 1, `a_LCA` from 0.5 to 1, with `a_IA = a_LCA` and `a_PCA = 0`.
- `a_LCA` varies here but isn't a surrogate input. The paper lists this as a limitation.
- Phonation criterion: `ACFL > 30` mL/s, leaving 4,647 rows. Every dropped row has ACFL below 25.
- Each run is simulated for 1 s. Outputs come from the 0.5–1.0 s window:
  - `F0`: FFT peak of the glottal area.
  - `SPL`: radiated pressure, re 20 µPa.
  - `ACFL`: peak-to-peak glottal flow over the window.
  - `PC`: maximum contact pressure over space and time. Its units come from the solver's contact model; confirm with Sean.

## `extras/`: older files kept for the exploratory scripts

| File | What it is |
|---|---|
| `extras/bcm_male_54k.csv` | Earlier 54,103-row BCM table (`a_CT, a_TA, Ps, F0, SPL`) used by the first BCM→BM/TBCM transfer experiments |
| `extras/tbcm_f0_spl.csv` | The TBCM `a_LCA = 0.6` rows with `F0` and `SPL` only. **SPL is exactly 30 dB lower** than in `tbcm_target.parquet` |
| `extras/bm_f0_spl.csv` | The original BM run (`F0`, `SPL` only); same input rows as `bm_target.csv` |
