# Decisions

Append-only log of judgment calls. Newest at the bottom.

Format:

```
## YYYY-MM-DD — Short title
**Context:** what triggered the decision
**Decision:** what we chose
**Why:** the reason / trade-off
**Where it shows up:** files / scripts affected
```

---

## 2025-10 — Standard data split: `random_state=42`, 80/20

**Context:** Reproducibility across regressor scripts.
**Decision:** Every script uses `train_test_split(test_size=0.2, random_state=42)`.
**Why:** Same hold-out across RF, NN, PR makes cross-regressor comparison meaningful.
**Where it shows up:** every `*.py` under `VocalFoldRegression/`, `Beam_Membrane/`, `TBCM/`.

## 2025-10 — Per-domain StandardScalers (never share across domains)

**Context:** Initial female-BCM transfer learning produced near-zero R² when the male input scaler was reused on female data.
**Decision:** Each domain (male BCM, female BCM, BM, TBCM) fits and saves its own input scaler and its own per-output scalers.
**Why:** Different domains have different feature distributions; reusing a male scaler shifts and scales target data into the wrong subspace before the model sees it.
**Where it shows up:** `BCM Model/NeuralNetwork/interpret.txt` (incident notes); every transfer script.

## 2025-10 — Polynomial Regression degree 12 for male BCM

**Context:** Male BCM has ~54k samples and a smooth nonlinear input/output map.
**Decision:** Use `PolynomialFeatures(degree=12)` + plain `LinearRegression` for the male PR baseline.
**Why:** Sample count tolerates the high-degree feature blow-up without overfitting.
**Where it shows up:** `BCM Model/PolynomialRegressor/MalePR.py`.

## 2025-11 — RF female transfer weights: 0.3 male + 0.7 female

**Context:** Tuning the weighted ensemble for RF on ~1.3k female samples.
**Decision:** `α = 0.3` source, `1-α = 0.7` target.
**Why:** Empirically best on the female test set.
**Where it shows up:** `BCM Model/RandomForest/FemaleRFTransfer.py`.

## 2025-11 — PR female transfer weights: 0.05 male + 0.95 female

**Context:** Same tuning exercise for PR.
**Decision:** `α = 0.05` source, `1-α = 0.95` target.
**Why:** Polynomial regression generalizes poorly across domains — degree-12 male features extrapolate badly onto female inputs. Trust target almost entirely.
**Where it shows up:** `BCM Model/PolynomialRegressor/FemalePRTransfer.py`.

## 2025-11 — TransRF data efficiency sweet spot: 200–500 target samples

**Context:** Ben's earlier data efficiency experiment for the advanced RF transfer method on female BCM.
**Decision:** Best transfer benefit observed at 200–500 target samples.
**Why:** Below 200, target-only is too noisy; above 500, target-only alone is already strong.
**Where it shows up:** `BCM Model/RandomForest/DataEfficiencyExperiment.py`.

## 2026-02 — PR for small target domains: degree 4–5 + Ridge

**Context:** Plan for B+M PR transfer (~500 samples).
**Decision:** Drop polynomial degree from 12 to 4–5 and use `Ridge` instead of plain `LinearRegression`.
**Why:** Degree 12 with 500 samples will overfit catastrophically.
**Where it shows up:** Planned for `BeamMembranePRTransfer.py` (Ben's local stub, not yet committed; superseded by the RF/AE-only direction Callum took).

## 2026-05-02 — Adaptive RF complexity, replacing fixed `n_estimators=300`

**Context:** Callum's BM/TBCM transfer scripts work across small (10) to large (40k+) target sample counts. A single hyperparam config either underfits the large case or overfits the small case.
**Decision:** Use `get_model_params(n_samples)` to scale `n_estimators` (20→300) and `max_depth` (3→None) with sample count.
**Why:** Prevents overfitting at small sizes and underfitting at large sizes without hyperparameter search per run.
**Where it shows up:** `Beam_Membrane/BM_TransferRF.py:51`, `Beam_Membrane/BM_SmallData.py:47`, `TBCM/TBCM_TransferRF.py`, `TBCM/TBCM_SmallData.py`.

## 2026-05-02 — Drop `a_LCA` (BM-only feature)

**Context:** BM data includes an extra `a_LCA` activation `∈ [0.5, 1.0]` not in BCM.
**Decision:** Don't use `a_LCA` as a feature. Train BM RF on `[a_CT, a_TA, PS]` only.
**Why:** Empirically `a_LCA` has near-zero correlation with `F0` and `SPL` in the BM data; including it as a feature doesn't improve transfer and creates a feature-mismatch with BCM.
**Where it shows up:** `Beam_Membrane/BM_TransferRF.py`, `Beam_Membrane/BM_TransferAE.py`. Files like `bm_pred_vs_actual_aLCA.png` document the comparison run with the feature included.

## 2026-05-02 — Best small-data BM method depends on sample size

**Context:** Cross-method comparison at 10–500 BM samples (10 runs each).
**Decision:** No single best method. Use **Feature Augmentation** at 20–75 samples, **TransRF** at 100+ samples. Avoid **Residual Correction** at any small size.
**Why:** Feature Aug doesn't force trust in BCM's absolute predictions, which is critical when the BCM-BM scale mismatch is large. TransRF needs enough data to estimate sub-model weights reliably. Residual Correction trusts raw BCM predictions, which are way off in scale at all sizes.
**Where it shows up:** `Beam_Membrane/BM_SmallData.py`; figure `bm_small_data_all.png`.

## 2026-05-02 — Autoencoders underperform RF on BM (use them for TBCM only)

**Context:** AE methods (Vanilla, MMD, DAAE) tested on both BM and TBCM transfer.
**Decision:** AE is competitive on TBCM (same physics family) but loses to RF on BM. Default to RF methods for BM; keep AE for TBCM as a comparison point.
**Why:** AE-based domain adaptation requires the source and target distributions to be related by a smooth manifold mapping. BM's different physics + scale mismatch breaks that assumption.
**Where it shows up:** `Beam_Membrane/figs/bm_rf_vs_ae.png`, `Beam_Membrane/BM_TransferAE.py`.

## 2026-05-02 — Use Spearman rank correlation alongside R² for transfer evaluation

**Context:** BCM source-only predictions on BM have R² ≈ −2.0 (terrible absolute accuracy) but Spearman 0.81/0.74 (good rank ordering).
**Decision:** Report Spearman alongside R² when evaluating cross-domain transfer.
**Why:** Spearman captures whether the source model has learned the right *shape* of the relationship even when the *scale* is wrong — and the right shape is exactly what residual / feature-aug / TransRF methods can exploit.
**Where it shows up:** `Beam_Membrane/BM_Summary.py`, `TBCM/TBCM_Summary.py`.

## 2026-05-02 — Data loading convention: `index_col=0` + `Ps → PS`

**Context:** All datasets are CSVs with an unnamed index column and use `Ps` for subglottal pressure.
**Decision:** Standardize to:
```python
df = pd.read_csv('dataset_*.csv', index_col=0)
df.rename(columns={'Ps': 'PS'}, inplace=True)
```
**Why:** Consistent column names across BCM / TBCM / BM let the same model code work on all three.
**Where it shows up:** every `*.py` in `Beam_Membrane/` and `TBCM/`.

## 2026-02 — Active branch: `feature/fem`

**Context:** Ben and Callum worked on parallel branches (`feature/fem` and `cc-dev`) from common ancestor `fc24567`.
**Decision:** Continue work on `feature/fem`.
**Why:** Ben's docs commits live there; `cc-dev` was Callum's PR feeder branch and is merged to `main`.
**Where it shows up:** repo state. Note: as of 2026-05-03, `main` is no longer stale — Callum's PR landed and `feature/fem` has been merged with `origin/main`.

## 2026-05-02 — Documentation lives at repo root, not under `VocalFoldRegression/`

**Context:** Replacing ad-hoc `VocalFoldRegression/PROJECT_CONTEXT.md` and `PLAN_OF_ACTION.md` with a coherent doc tree.
**Decision:** `CLAUDE.md` and `README.md` at repo root; reference docs under `/docs/`.
**Why:** Both audiences (Claude auto-loads `CLAUDE.md` from root; humans expect `README.md` at root) find the docs without nesting.
**Where it shows up:** `/CLAUDE.md`, `/README.md`, `/docs/*.md`.

## 2026-05-05 — Non-transfer alternates: GP kernel choice (Matern 2.5)

**Context:** Phase 1 of TODO #1. Picking a kernel for the Gaussian Process baseline on BM at very small N.
**Decision:** `ConstantKernel * Matern(nu=2.5) + WhiteKernel`. Optimize hyperparameters via marginal-likelihood (sklearn default), 3 restarts. One independent regressor per output (F0, SPL).
**Why:** Matern(ν=2.5) is twice differentiable — smoother than Matern(ν=1.5) but not as restrictive as RBF (which assumes infinite differentiability). Vocal-fold physics is smooth but not analytic; ν=2.5 is the standard middle-ground for physics regression. Multiplicative ConstantKernel allows the GP to learn output magnitude; WhiteKernel absorbs noise.
**Where it shows up:** `Beam_Membrane/BM_Alternates.py:fit_predict_gp`.

## 2026-05-06 — Split BM_Alternates.py into BM_GP.py and BM_TabPFN.py

**Context:** After removing MonoMLP, the file was a single ~280-line module hosting two unrelated methods (sklearn GP and a cloud-API call to TabPFN). One file, two completely different dependencies and authentication paths. Inconsistent with Callum's per-method-family pattern (`BM_TransferRF.py`, `BM_TransferAE.py`).
**Decision:** Split `BM_Alternates.py` into `Beam_Membrane/BM_GP.py` and `Beam_Membrane/BM_TabPFN.py`. Each file is self-contained: own harness (`run_single`, `run_method`), own data loader, own JSON merge helper. Both write to the same `Beam_Membrane/results/alternates_results.json` using `merge_into_alternates()`, so they don't clobber each other. Order of execution doesn't matter. Delete the merged `BM_Alternates.py`. `BM_Summary.py` reads the unified JSON unchanged.
**Why:** Matches Callum's existing convention (one file per method family), makes auth/dependency boundaries clear (GP needs only sklearn, TabPFN needs cloud auth), and lets either method be re-run independently without dragging the other along.
**Where it shows up:** `Beam_Membrane/BM_GP.py` (NEW), `Beam_Membrane/BM_TabPFN.py` (NEW), `Beam_Membrane/BM_Alternates.py` (DELETED), `README.md` quick-start, `docs/GLOSSARY.md` GP/TabPFN entries point at the split files.

## 2026-05-06 — Remove MonoMLP from active code (keep GP + TabPFN only)

**Context:** After the rename and the real-data run, MonoMLP was a mid-tier non-transfer method — better than Callum's transfer at moderate N (≥20), worse than GP and TabPFN throughout, and actively bad at N≤10 where the monotonicity prior dominated too-little data. The story we tell is "non-transfer alternates beat transfer at small N"; MonoMLP didn't sharpen that story and added a torch dependency for the only methods that needed it.
**Decision:** Remove `MonoMLP`, `monotonicity_penalty`, `MONOMLP_*` constants, and the torch imports from `Beam_Membrane/BM_Alternates.py`. Drop `'MonoMLP'` styling from `BM_Summary.py`. Drop the `'MonoMLP'` key from `Beam_Membrane/results/alternates_results.json`. Regenerate `figs/bm_alternates.png` with only GP + TabPFN curves. Mark `team/TODO.md` #14 (investigate MonoMLP collapse) as `done`/canceled — no longer relevant. Keep `team/TODO.md` #15 (build a real PDE-residual PINN over the BM equations) since that's a different, larger project.
**Why:** The earlier rename (PINN → MonoMLP, 2026-05-06) addressed the misnaming. This removal addresses the substance: a method that doesn't improve the story is dead weight. A real PINN over the BM PDEs (now extracted in `docs/BM_GOVERNING_EQUATIONS.md`) is a separate, deliberate project — not a continuation of the MonoMLP work.
**Where it shows up:** `Beam_Membrane/BM_Alternates.py`, `Beam_Membrane/BM_Summary.py`, `Beam_Membrane/results/alternates_results.json`, `figs/bm_alternates.png`, `docs/MILESTONES.md` (results table simplified), `team/TODO.md` (#14 closed).

## 2026-05-06 — Rename "PINN" to "MonoMLP" (avoid overclaiming)

**Context:** What we built and called "PINN" is not actually a PDE-residual physics-informed neural network in the Raissi-Perdikaris-Karniadakis sense. It's a small MLP whose loss adds a soft inequality penalty on finite-difference approximations of first partial derivatives — i.e. monotonicity constraints, not PDE residuals.
**Decision:** Rename throughout: code (`PINN_*` → `MONOMLP_*`, `PinnMLP` → `MonoMLP`, `fit_predict_pinn` → `fit_predict_monomlp`, dispatch key `'PINN'` → `'MonoMLP'`), results JSON (top-level key), and all docs (DECISIONS, MILESTONES, GLOSSARY, team/*). The historical spec at `docs/superpowers/specs/2026-05-04-bm-alternates-design.md` gets a one-line update at the top noting the rename.
**Why:** A real PINN would constrain the residual `R[u] = ∂u/∂t − L[u] = 0` at collocation points using the actual governing equations. We can't do that here — the BM physics (Navier-Stokes + elastodynamics + WRA) lives inside the FEM solver and isn't accessible as a closed-form PDE between our (a_CT, a_TA, PS) and (F0, SPL). Naming it "PINN" overclaims; "MonoMLP" describes what the code actually does.
**Where it shows up:** `Beam_Membrane/BM_Alternates.py`, `Beam_Membrane/BM_Summary.py`, `Beam_Membrane/results/alternates_results.json`, all `/docs/` and `/team/` markdown.

## 2026-05-05 — MonoMLP monotonicity priors and λ choice

**Context:** Phase 2 of TODO #1. Picking which physical priors to encode in the constrained MLP and how strongly to weight them.
**Decision:** Three monotonicity constraints, all of form `∂y/∂x ≥ 0`:
1. `∂F0 / ∂a_CT ≥ 0` (longer fold → higher pitch)
2. `∂SPL / ∂PS ≥ 0` (more pressure → louder)
3. `∂F0 / ∂PS ≥ 0` (chest-voice physiology — pressure raises pitch modestly)
λ = 0.1 default for the monotonicity term. MLP `[3 → 32 → 32 → 2]` joint head, ReLU. Penalty = mean ReLU(y_anchor − y_nudged) over 256 random anchor pairs in standardized input space, nudge δ = 0.1.
**Why:** These three priors are well-established in vocal-fold physiology and unlikely to fight the data. `∂F0/∂a_TA` is intentionally not constrained — it's non-monotonic in BM (TA tightening can lower F0 in some regimes). λ=0.1 keeps the prior secondary to the data fit while still nudging predictions toward physically plausible behavior at small N. λ to be re-tuned if real-data results show the prior is fighting the data.
**Where it shows up:** `Beam_Membrane/BM_Alternates.py:MONOMLP_PRIORS`, `monotonicity_penalty`.

## 2026-05-05 — Confirmed: non-transfer alternates beat transfer at small N

**Context:** Real-data run of TODO #1 / #12 against `dataset_BM.csv`.
**Decision:** Treat the result as a real, publishable finding: **non-transfer methods (TabPFN especially) outperform Callum's transfer methods by +0.20 to +0.47 avg R² at every N ∈ [10, 100] tested.** TabPFN at N=50 (R²=0.66) matches TransRF at N=200. This reframes the "transfer for expensive simulators" story: at small N the BCM source actively hurts (negative source-only R² ≈ −2.0, scale mismatch). A pretrained tabular foundation model with no domain knowledge wins.
**Why:** Three non-overlapping factors:
1. BCM and BM have a hard scale mismatch on `Ps` (BCM `[10, 2010]`, BM `[600, 1000]`) — transfer methods that trust BCM's predictions (Residual Correction, Simple Ensemble) hurt at all small sizes.
2. At very small N (5–30), 3 input features and 2 outputs is too low-dimensional for transfer to add signal; the inductive bias of TabPFN's pretrained prior is more valuable than 54k BCM samples.
3. MonoMLP's monotonicity prior is helpful at moderate N (≥20) but actively damaging at N≤10 where data is too sparse to ground the prior.
**Where it shows up:** `Beam_Membrane/results/alternates_results.json`; `MILESTONES.md` 2026-05-05 entry.
**Implications for next steps:** TODO #2 (TBCM→BM two-stage transfer) is even more interesting now — TBCM is closer to BM in physics, so transfer might actually help where BCM didn't. Worth scoping a separate exploration. Also: re-running Callum's `BM_SmallData.py` with JSON dump would tighten the head-to-head numbers.

## 2026-05-05 — TabPFN as a third alternate (cloud client preferred)

**Context:** Phase 3 of TODO #1. Adding a pretrained tabular foundation model. Initial install of the local `tabpfn` package hit a license-acceptance gate that required interactive browser login + `TABPFN_TOKEN` to download model weights, which broke headless smoke testing.
**Decision:** Switch to `tabpfn-client` (cloud-API; no local model-weight download, no license dance — just an account login). The code prefers `tabpfn-client` and falls back to local `tabpfn` if only that is installed. One regressor per target. Train cap of 1000 samples (matches our N ≤ 100 regime anyway). Auth either via interactive `tabpfn_client.init()` (browser, one-time, cached) or via `TABPFN_TOKEN` env var. Wrap the run loop in try/except so auth/network errors skip TabPFN without breaking GP and MonoMLP.
**Why:** Cloud client removes a friction step (license + token download) and keeps TabPFN reachable from headless or fresh-clone environments. The dual-import dance (`tabpfn-client` first, `tabpfn` fallback) means whichever Ben or Callum has installed will work.
**Where it shows up:** `Beam_Membrane/BM_Alternates.py:fit_predict_tabpfn`, `_TABPFN_BACKEND` selection at import time, `_ensure_tabpfn_auth` helper.

## 2026-05-04 — Shared agile workspace at `/team/`, per-task ownership

**Context:** Ben and Callum sync at ~1pm a few times a week. Need a single place both Claude workflows can read for current state — what's in flight, who owns what, recent decisions.
**Decision:** Add `/team/` folder with `TODO.md`, `BOARD.md`, `MEETING_NOTES.md`, `README.md`. Track ownership per-task with an `owner` field (`ben`, `callum`, `shared`, `tbd`) rather than fixing it by codebase area. Both contributors can pick up work in either codebase. Strategic research roadmap stays in `docs/ROADMAP.md`; `/team/` is operational (this week, this sprint).
**Why:** Splitting ownership by codebase area would freeze responsibilities and make cross-area contributions awkward. A per-task owner field scales as work moves and keeps both Claudes informed about who's doing what.
**Where it shows up:** `team/*.md`; `CLAUDE.md` "Team workflow" section and "Where to look" list; "Contributors" reframed as authorship-only.

## 2026-05-03 — Keep Callum's `PROJECT_GUIDE.md` alongside `/docs/`

**Context:** Merging Callum's main into `feature/fem` brings `PROJECT_GUIDE.md`, which overlaps with `README.md` + `docs/ARCHITECTURE.md`.
**Decision:** Keep both. `PROJECT_GUIDE.md` is preserved as Callum's hands-on guide for `Beam_Membrane/` and `TBCM/`. `README.md` and `docs/` are the canonical entry points.
**Why:** The two docs serve subtly different purposes (Callum's is method-focused with empirical tables; ours is repo-wide with conventions). Folding them risks losing his framing. Better to cross-link.
**Where it shows up:** `README.md` nav table, `CLAUDE.md` repo map.

## 2026-05-12 — Per-domain self-contained alternates scripts

**Context:** Cross-domain extension (BM → TBCM + Female BCM) needed two new GP/TabPFN script pairs.
**Decision:** Per-domain copies of `BM_GP.py` / `BM_TabPFN.py` (~80 lines duplicated per domain) rather than a shared `alternates_engine.py` imported by thin domain wrappers. New scripts live next to their data: `TBCM/TBCM_{GP,TabPFN}.py` and `VocalFoldRegression/BCM Model/Alternates/Female_{GP,TabPFN}.py`.
**Why:** Matches Callum's existing convention (each domain folder is self-contained). Cost of duplication is small; benefit is each script is independently runnable and readable without chasing imports across the tree. A shared engine would also entangle the per-domain quality filters (Female has `ACFL > 30`, the others don't) and the per-domain test-pool caps (Female 500, BM/TBCM 1000).
**Where it shows up:** `TBCM/TBCM_GP.py`, `TBCM/TBCM_TabPFN.py`, `VocalFoldRegression/BCM Model/Alternates/Female_GP.py`, `Female_TabPFN.py`.

## 2026-05-12 — Heatmap "ground truth" strategy: scattered-point overlay, no FEM grid

**Context:** Jesus asked at the 2026-05-12 advisor meeting for muscle-activation × F0 heatmaps that validate nonlinear-trend replication, not just R². A literal "ground truth" surface would require evaluating the FEM solver on a regular `(a_CT, a_TA)` grid at fixed PS — ~50 × 50 = 2500 cells × ~8 min per BM cell = infeasible.
**Decision:** No FEM grid. Each method-panel renders its own predicted F0 surface on a 50×50 (a_CT, a_TA) grid at `PS = dataset median`, and the 50 training points used to fit that method are scattered on top, colored by true F0 on the same colormap. Color match between scatter and surface = the method captured the trend; mismatch = visible distortion.
**Why:** Scatter overlay is sufficient for the nonlinear-trend check Jesus asked for and avoids 4+ hours of BM simulator runtime per heatmap. Tradeoff: visual inspection rather than a global error metric on the surface — but global error is already covered by R² in the cross-domain figure. The two views are complementary.
**Where it shows up:** `Beam_Membrane/BM_Heatmaps.py`.

## 2026-05-12 — Refined cross-domain story: TabPFN catches transfer by N≈75 when alignment is good

**Context:** Original 2026-05-05 finding was "alternates beat transfer at small N (BCM→BM)." Re-running on Female BCM (Male→Female, much smaller domain gap) was expected to either replicate or weaken that finding.
**Decision:** Adopt the refined thesis "**alternates are competitive with or dominant over transfer in the small-N regime that matters for expensive simulators, across diverse source-target pairs.**" For poorly-aligned pairs (BCM→BM, Ps range mismatch + different physics families) alternates dominate from N=10. For well-aligned pairs (Male→Female BCM, same physics, gender-specific anatomy only) the existing RF transfer at r²_avg ≈ 0.72 across N=25..843 is genuinely strong, but TabPFN catches it by N≈75 and dominates from N=100 (0.79 vs 0.73; 0.97 vs 0.75 at N=500). GP alone does _not_ catch in this case — TabPFN's pretrained prior is the load-bearing component.
**Why:** This refines the paper framing from "alternates always win at small N" to "alternates win unconditionally when transfer is misaligned; TabPFN catches well-aligned transfer by N≈75." Stronger thesis because it gives a falsifiable boundary and explains _when_ each approach is preferred. Matches Sean's read at the 2026-05-12 meeting.
**Where it shows up:** `VocalFoldRegression/BCM Model/Alternates/results/alternates_results.json`, `Beam_Membrane/figs/cross_domain_alternates.png`, the email draft, `docs/MILESTONES.md` 2026-05-12 entry.

## 2026-05-12 — N=20 boxplot panel: figure-only change

**Context:** Ben flagged at the 2026-05-12 advisor meeting that the bootstrap figure needed an N=20 panel for completeness.
**Decision:** Add `20` to the `candidates = [...]` list in `BM_Showcase.fig_bootstrap` and regenerate. No re-running of GP/TabPFN.
**Why:** N=20 data was already in `alternates_results.json` (GP/TabPFN's `N_TARGETS` has always included 20); only the showcase script's panel selection excluded it. One-line edit, zero compute cost. At N=20 GP/TabPFN medians ≈ 0.38 vs best-transfer (Feature Aug) at 0.054 — sits cleanly between N=10 (modest lead) and N=50 (large lead).
**Where it shows up:** `Beam_Membrane/BM_Showcase.py:298`, `figs/bm_showcase_bootstrap.png`.

## 2026-05-12 — Female BCM quality filter `ACFL > 30`

**Context:** Female BCM dataset has 1331 rows; ~10% have low ACFL (acoustic flow) values that indicate failed/non-converged simulations. SPL distribution mass is at 113-126 dB with a tail down to −14 dB driven by these bad rows.
**Decision:** Apply `df = df[df['ACFL'] > 30]` in `Female_GP.py` and `Female_TabPFN.py`, mirroring the convention from `FemaleRFTransfer.py:24`. Reduces to 1195 rows; SPL distribution tightens to 94-133 dB.
**Why:** Consistency with the existing Female-domain pipeline. The bad rows are simulation failures, not informative outliers — including them would penalize all methods on noise. The fact that Ben's prior RF/PR/NN transfer scripts all use this filter means our alternates are comparing on the same underlying data distribution.
**Where it shows up:** `Female_GP.py:ACFL_THRESHOLD`, `Female_TabPFN.py:ACFL_THRESHOLD`, `alternates_results.json` `_meta.quality_filter` field.

## 2026-05-13 — BCM→TBCM transfer ties TabPFN at large N (refines cross-domain thesis)

**Context:** TBCM dataset arrived locally between 2026-05-12 night and 2026-05-13 morning, unblocking the third panel of the cross-domain figure. Until 2026-05-13 we only had cross-domain evidence for poorly-aligned (BCM→BM, alternates dominate by +0.47 R² at N=50) and well-aligned-but-still-tabular-shift (Male→Female BCM, TabPFN catches transfer at N≈75) pairs. TBCM is the closest source-target pair we have: same physics family as BCM, only geometry differs.
**Decision:** Cross-domain thesis is now three-tiered by alignment quality. (a) Poor alignment (BCM→BM): alternates dominate at every N, TabPFN still leads by +0.17 at N=500. (b) Good alignment, demographic shift (Male→Female BCM): TabPFN catches at N≈75, dominates from N=100. (c) Same-physics-family geometry shift (BCM→TBCM): TransRF at N=500 hits 0.972 — within 0.001 of TabPFN; gap at N=100 only +0.07 in TabPFN's favor. Transfer competes and at large N essentially ties.
**Why:** Cleaner falsifiable boundary for the paper than "alternates always win at small N." Identifies when transfer is worth the source-data investment: same physics family with geometry shift is the sweet spot for transfer; physics-family change (BCM→BM) or scale mismatch is the regime where strong generic priors (TabPFN) dominate. Vindicates Callum's transfer infrastructure for the TBCM case while preserving the BM finding.
**Where it shows up:** `TBCM/results/rf_transfer_small_n.json`, `TBCM/results/alternates_results.json`, `Beam_Membrane/figs/cross_domain_alternates.png`, `team/MEETING_NOTES.md` 2026-05-13 entry.

## 2026-05-14 — Female RF transfer comparator: retrain at each N (methodology fix)

**Context:** Through 2026-05-13 the Female BCM panel in `cross_domain_alternates.png` and the entire `female_showcase_*.png` set used `ResgressorAnalysis/figs/all_regressors_transfer_comparison.csv` (filtered to `regressor == 'RF'`) as the Male→Female transfer comparator. Ben flagged the numbers as suspicious after the 2026-05-13 commit `8135a9c` extended that CSV down to N=5. Investigation found two coupled methodological flaws:
  (1) `AllRegressorsTransferComparison.py` does NOT retrain the transfer model at each `sample_size`. It loads ONE fully-trained RF transfer ensemble (`RF_BCM_transfer.pkl`, fit on ~64% of the 1195-row filtered female set) and evaluates it on `sample_size` randomly chosen rows from the full dataset. So `sample_size` is the test-set size, not the training-set size.
  (2) Those random rows include ones the transfer model was trained on. At small N most picked rows are training rows the model has memorized — giving artificially high R^2 that's flat across N at ~0.72.
Net effect: the prior "RF transfer leads through N=75; TabPFN catches at N=100" narrative was an artifact of methodology mismatch with the GP/TabPFN alternates (which DO retrain on N samples at each N).

**Decision:** Add `VocalFoldRegression/BCM Model/Alternates/Female_SmallData.py` — a proper small-N transfer experiment that mirrors `TBCM_SmallData.py` and `BM_SmallData.py`. At each N ∈ [5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 500], 10 replicates retrain the full RF transfer ensemble (source-only, target-only, residual, augmented, transrf) on N target samples and evaluate on a fixed 500-row held-out test pool. Schema-compatible with TBCM/results/rf_transfer_small_n.json. Rewrite `Female_Showcase.py` to read this JSON as the transfer source. Rewire `Beam_Membrane/BM_CrossDomain.py`'s Female panel to consume the same JSON (drop the CSV path).

**Why:** Apples-to-apples comparison. The prior CSV was useful for its original purpose (showing how a fixed model's evaluation R^2 stabilizes as the test set grows) but not for the small-N alternates-vs-transfer story. The new script gives a methodologically valid head-to-head where N has the same meaning across all methods. The CSV and `AllRegressorsTransferComparison.py` are not deleted — they're still valid for the original eval-stability question and could be referenced if that comes up later.

**Story refined:** With proper methodology, TabPFN dominates Female BCM at every N tested (5..500). TransRF starts at -0.145 (worse than baseline) at N=5, climbs slowly, reaches 0.843 at N=500 (TabPFN: 0.972). This is structurally similar to the BM panel — alternates dominate throughout, transfer slowly catches up but never crosses within tested range — and different from TBCM (where transfer DOES catch and tie at N=500 because BCM↔TBCM is the same physics family).

**Refined three-tier cross-domain thesis (supersedes 2026-05-13 entry):**
  - Poor alignment (BCM→BM, Ps range mismatch + different physics): alternates dominate at every N; gap stays at +0.17 R^2 even at N=500.
  - Medium alignment (Male→Female BCM, same physics, demographic shift): alternates dominate at every N; gap narrows from +0.18 at N=5 to +0.13 at N=500.
  - Tight alignment (BCM→TBCM, same physics family, geometry shift only): alternates lead at small N; transfer catches at N=500 (TransRF 0.972 ≈ TabPFN 0.972).
The boundary now is "alignment quality vs how much it helps transfer keep up at large N" rather than "small-N alternates win / large-N transfer wins."

**Where it shows up:** `VocalFoldRegression/BCM Model/Alternates/Female_SmallData.py` (NEW), `Female_Showcase.py` (rewritten), `Beam_Membrane/BM_CrossDomain.py:55-66` (Female panel transfer source), `Female_Showcase` figure set (regenerated), `cross_domain_alternates.png` (Female panel regenerated). Email draft and team docs reference the prior thesis — flagged for update.

## 2026-05-13 — TabPFN cache corruption recovery (operational)

**Context:** Overnight TBCM_TabPFN run was interrupted mid-execution by an unrelated computer reset, leaving `tabpfn_client/.tabpfn/dataset_cache` truncated to 0 bytes. Next import of `tabpfn_client` crashes with `JSONDecodeError: Expecting value: line 1 column 1 (char 0)` because the package tries to `json.load` the empty file at module-load time (class-level instantiation of `DatasetUIDCacheManager` in `client.py:215`).
**Decision:** Delete the 0-byte `dataset_cache` file; the library re-creates an empty `OrderedDict` cache on next use. The adjacent `config` file (auth token) is untouched, so no re-login is needed. The idempotent `_existing_complete_ns` skip logic in our TabPFN scripts handles the partial run cleanly — only the missing N values are recomputed.
**Why:** Simpler than re-installing the package or patching the upstream library. The cache is a write-only optimization (de-duplicating uploaded dataset hashes); losing it has zero accuracy impact, just slightly more bandwidth on the next handful of uploads.
**Where it shows up:** documented inline in the `feat(TBCM): TabPFN ...` commit message (`5c45242`); not a code change.

## 2026-08-09 — Repo cleanup for external sharing (hygiene / runnability)

**Context:** Repo is being shared with coworkers outside the immediate Ben+Callum pair. A survey turned up four classes of problem: a dirty working tree (4 modified + 1 untracked scratch file), two large untracked directories (`paper/` 1.4 MB, Sean's `Beam+Membrane_ForSean/` 27 MB), hardcoded absolute paths in 9 tracked scripts, and `main` sitting 55 commits behind `feature/fem` so a default clone showed stale work.

**Decisions:**

1. **`CLAUDE.md` merged rather than replaced.** The working copy had overwritten the whole file with generic LLM behavioral guidelines, dropping the repo map, the 7 hard conventions, team workflow and contributors — exactly the context a new coworker needs. Both were kept: project context stays, guidelines fold in as a "Working style" section. Added **convention 8: no absolute paths**.

2. **`os.chdir(script_dir)` for legacy `VocalFoldRegression/` scripts, not a path rewrite.** 12 older scripts use `./`-relative paths throughout (~60 literals). They only worked if you first `cd`'d into the script's folder, but the README tells people to run from the repo root. One `chdir` line per script preserves the existing `./` layout and matches what those scripts already assume, instead of a large mechanical diff. Newer scripts (`Beam_Membrane/`, `TBCM/`, `JASA/`) already use the `script_dir` + `os.path.join` convention and were left alone.

3. **`paper/` sources tracked, build output and Sean's MATLAB gitignored.** `main.tex` + `refs.bib` are in; `.aux/.bbl/.blg/.log/.out/.pdf` are ignored. `\graphicspath` resolves to `Beam_Membrane/figs`, `TBCM/figs`, `JASA/figs` — all tracked — so the manuscript builds from a fresh clone. Sean's 27 MB upstream solver stays local pending consent (still TODO #7).

4. **Unused imports removed (78 names), pre-existing dead code left alone.** Removal was gated on the name not appearing anywhere else in the file's text, so imports referenced only from commented-out blocks (`plt` in `FemaleNNTransfer`, `Lasso` in `FemalePRTransfer`) were deliberately kept. Notably dropped `h5py` and `mat73` from `FemaleRF.py` — unused, and not in the README install list, so they were a setup barrier for nothing.

**Bugs found and fixed in passing** (not cosmetic — these changed behavior):
  - `MultiOutputNN.py` referenced an undefined `axes`; it was split out of `MaleNN.py` and lost the `plt.subplots` call, so it computed every metric and then died with `NameError` before plotting or saving. Given its own 1x2 figure.
  - `MaleRF.py` read a bare `'MaleBCM.csv'` but the file lives one level up in `BCM Model/`, so the README's run-from-repo-root invocation failed outright. It also wrote to `Figs/` while the directory on disk is `figs/` — harmless on Windows, broken on Linux/macOS.
  - `FemaleNNTransfer.py` printed `best_f0['frozen_layers']` in all three "best" lines, so the best-SPL and best-overall lines reported the wrong layer count; `best_overall` also averaged `r2f0` with itself instead of with `r2spl`.

**Verification:** all 53 tracked non-archive scripts byte-compile; an AST pass reports zero undefined module-level names; no absolute user paths remain in tracked non-archive files; `dataset_analysis.py` was run from the repo root as a smoke test (it could not run from there before).

**Not done:** stale remote branches (`cc-dev`, `dev`, `cc/transrf-vs-tabpfn-fair`) left in place — pruning them is Callum-affecting and was declined. `team/` and `docs/superpowers/` stay tracked (coworkers are same-team).

---

## 2026-09-09 — `dataset_JASA` is TBCM data; Results restructured around two source–target contexts

**Context:** Supervisor feedback on the Results section asked to reorganize it
around two analyses (transfer vs TabPFN) made symmetric across both targets, and
noted that most of the draft was developed on BM with the TBCM counterparts
missing. Their read was that we already have all the data and only need to
upload it. That turned out to be mostly right, for a reason nobody had written
down.

**Decision:** Six calls, in dependency order.

1. **`JASA/dataset_JASA.csv` is the TBCM model with rich outputs.** Verified
   rather than assumed: merging `TBCM/dataset_TBCM.csv` against the `a_LCA=0.6`
   slice of `dataset_JASA` on `(a_CT, a_TA, PL)` matches all 43,102 rows, with
   `F0` agreeing to 5e-8 and `Ps` to 5e-7. Same 40x40 activation grid, same
   31-value `PL` grid. `dataset_JASA` is the same simulator run at
   `a_LCA ∈ {0.4, 0.6}` carrying ACFL, PC, CPP and MFDR; `dataset_TBCM.csv` is
   an F0/SPL-only, single-`a_LCA` export of it. **Why it matters:** the TBCM
   rich-output data the feedback asked for already existed, filed under a name
   that hid it. The `JASA/` directory is a *results* directory for a *target*,
   not a separate physical model.

2. **SPL uses the JASA export's convention (78–139 dB), and TBCM reads from that
   one file.** `dataset_TBCM.csv` carries SPL shifted by exactly −30.000000 dB.
   The deciding fact is that the BCM *source* is on the JASA convention
   (79–137 dB), so using it keeps source and target on one scale for transfer;
   picking the `dataset_TBCM` convention would have put an artificial 30 dB
   domain shift between them. `TBCM_MotorMaps.py` was repointed at
   `dataset_JASA` (filtered to `a_LCA=0.6`) accordingly, and its SPL contour
   levels moved from `[70,80,90,100]` to `[100,110,120,130]`. F0 maps are
   bit-for-bit unaffected; the grid is still 40x40 with the same 1519 valid
   cells. **Metrics are unaffected either way** — R², nRMSE and image-level
   MAE/RMSE are all invariant to a constant shift — so this changes colorbars
   and absolute SPL statements only.

3. **CPP dropped from main-text figures and tables.** Per the feedback: no
   method reaches R² > 0.6 on it at any N. The remaining four outputs
   (`F0, SPL, ACFL, PC`) are exactly the intersection of what BM and TBCM carry
   — TBCM has MFDR and no CPP, BM has CPP and no MFDR — which is what makes the
   two targets' panels comparable at all.

4. **New `TBCM_Extended_*` scripts rather than re-using `JASA/*`.** The existing
   `JASA/results/*.json` store R² only, and only summary statistics were saved,
   so nRMSE cannot be back-computed — a re-run was unavoidable regardless. The
   new scripts mirror the `BM_Extended_*` trio exactly (same features, same
   methods, same N grid, same adaptive RF params) and write `tbcm_ext_*`, so no
   existing result is overwritten and the two targets' figures are produced by
   the same code path. **Reproducibility check:** the new transfer sweep
   reproduces Callum's JASA R² numbers exactly (F0@N=50 = 0.909, SPL = 0.529,
   ACFL = 0.827, PC = 0.527) while adding nRMSE.

5. **BM motor maps use a dense full-data reference, not ground truth.** BM is
   5,000 random LHS points with no grid, so there is no ODE surface to reshape
   the way TBCM's has. The reference column is an RF fit to all 4,647 phonating
   rows — the feedback's own phrase "dense/full-data reference" anticipates
   this. Slice conventions differ from TBCM's out of necessity: `a_LCA = 0.6`
   (shared with the TBCM slice, and inside both models' sampled ranges) and
   `P_s = 800` Pa (BM's median; BM only spans 600–1000 Pa, so TBCM's 1 kPa slice
   would sit on BM's sampled edge). F0 contour levels are BM-specific because BM
   phonates over 116–174 Hz against TBCM's 80–383 Hz.

6. **BM map colour scale is anchored to the reference range, not to the full
   spread of predictions.** At N=10 the BCM prior sends TransferRF across
   roughly 50–230 Hz on a model whose true range is 116–174 Hz. Letting that set
   the limits flattened every other panel to a single colour. Predictions
   outside the reference range now saturate, which reads correctly as "off the
   model's own scale", and the error panels and `bm_motor_map_error_metrics.json`
   quantify it (N=10 TransferRF MAE = 46.5 Hz, comparable to the entire range of
   the quantity being predicted).

**Why:** the feedback's core insight is that the paper's real variable is
source–target alignment, and that it can only be shown with both targets carried
at equal weight. Everything above serves making the two halves genuinely
comparable rather than merely adjacent.

**Where it shows up:**
  - New: `TBCM/TBCM_Extended_TransferRF.py`, `TBCM/TBCM_Extended_TabPFN.py`,
    `TBCM/TBCM_Extended_Compare.py`, `Beam_Membrane/BM_MotorMaps.py`
  - New results: `TBCM/results/tbcm_ext_transfer.json`,
    `Beam_Membrane/results/bm_motor_map_error_metrics.json`
  - New figures: `Beam_Membrane/figs/bm_motor_map_{F0,SPL}{,_error}.png`
  - Modified: `TBCM/TBCM_MotorMaps.py` (data source + SPL levels),
    `Beam_Membrane/BM_Extended_Compare.py` (CPP dropped, figure regenerated),
    `paper/main.tex` (Results restructured; abstract and Methods realigned)

**Also corrected in `paper/main.tex`:** the abstract claimed TabPFN "matches or
beats the transfer baseline at every training size". With TBCM carried at full
weight that is false — transfer takes TBCM `f_o` at N=50 (0.91 vs 0.90). The
abstract now leads with the alignment result instead, which is both true and a
stronger claim. Methods no longer frames BM as the "main case" and TBCM as
"secondary", and now states that the two targets are *not* sampled over
comparable input ranges (BM `P_s ∈ [600,1000]`, `a_LCA ∈ [0.50,1.00]`; TBCM
`P_s ∈ [428,2163]`, `a_LCA ∈ {0.40,0.60}`), so the paired figures are read as
two instances of one contest rather than a like-for-like model comparison.

**TabPFN auth (resolved).** Both backends were initially unreachable:
`tabpfn-client` 0.2.8 failed its server version check (`RuntimeError: None`)
against a service on 0.5.3, and the local `tabpfn` 7.1.1 weights are
licence-gated behind an interactive browser login. Upgrading the client fixed
the version check; Ben supplied an API key. One gotcha worth recording:
`set_access_token()` does **not** persist across processes here -- the cache
directory (`site-packages/tabpfn_client/.tabpfn`) stays empty -- so runs must
pass the key via the `TABPFN_TOKEN` environment variable. The upgrade also
moved `tabpfn-common-utils` 0.2.21 -> 0.2.19 and `pydantic-settings`
2.13.1 -> 2.15.0; local `tabpfn` still imports and `pip check` reports no new
conflicts.

**Reproducibility check (unplanned, and the strongest evidence here).** Both new
TBCM scripts reproduce Callum's existing JASA results *exactly*: the transfer
sweep matches to three decimals on all four outputs, and the TabPFN sweep
matches to three decimals at every N. Since the new scripts were written
independently against the BM trio rather than derived from the JASA ones, this
retires TODO #5 (verify reproducibility of Callum's BM/TBCM results) for the
TBCM half.

**Result that changed the paper's argument.** With TBCM carried at full weight
the story is a *crossover*, not a clean TabPFN sweep. On TBCM transfer beats
TabPFN on all four outputs at N=10 -- by 0.38 R2 on f_o and 0.80 on SPL, where
TabPFN is still below a mean predictor (-0.46) -- and is then overtaken at N=20
(SPL, PC), N=50 (ACFL) and N=100 (f_o). On BM no crossover exists: TabPFN wins
24 of 24 comparisons, and transfer scores below a mean predictor on two outputs
at N=10. The abstract, Results, Discussion and Conclusion were rewritten around
this. It is a better paper for it -- the earlier draft's "TabPFN wins
everywhere" framing was both false and weaker than the truth, which is that
transfer's advantage is real, bounded, and conditional on an alignment you
cannot verify without the simulations you are trying to avoid.

**Feedback item we think is a mix-up, to raise at the meeting:** the request for
"TBCM motor maps, equivalent to Fig. 2" and for swapping the map axes. Draft
Fig. 2 already *is* TBCM, and `TBCM_MotorMaps.py` already puts `a_TA` on x and
`a_CT` on y (it follows JASA Figs. 3 & 6). The figure with `a_CT` on x is
`BM_Heatmaps.py`'s `heatmap_*_F0.png`, which is a different, older figure and is
not in the paper. What was genuinely missing is a **BM** motor map, which is now
`Beam_Membrane/figs/bm_motor_map_F0.png`.
## 2026-06-16 — JASA TBCM TabPFN experiments: scope & design choices

**Context:** Jesus shared the enriched multidimensional TBCM dataset (`JASA_data.csv`, 80,751 rows) per the 2026-06-04 advisor meeting. Three experiments requested: multi-dimensional features, missing-data extrapolation, compute-time vs data size.
**Decision:**
- Inputs kept to the fixed schema `[a_CT, a_TA, PS]`; richer columns (`a_LCA`, `PL`, `PCA`, `PGO`) dropped. Dimensionality expansion applied to **outputs** only.
- Output set = 6 clinical features: `F0, SPL, ACFL (AC flow), PC (collision pressure), MFDR, CPP`. All NaN-free; matches the meeting's named metrics.
- Missing-data holdout = high-activation corner `a_CT > 0.7 AND a_TA > 0.7` (6,364 rows, ~7.9%). A same-size random holdout is reported alongside as an in-distribution reference, to isolate the extrapolation penalty.
- Train size capped at 1000 (small-data regime + TabPFN cloud cap `TABPFN_MAX_TRAIN=1000`); the 80k rows are only a sampling pool, never a training set. N grid `[10,50,100,200,500,1000]`, 2 seeds, 300-row test set — trimmed to keep the cloud-API run ~10 min.
**Why:** `ACFL`→AC flow and `PC`→collision pressure are the meeting's explicit clinical targets; the corner holdout mimics clinical data that never samples extreme muscle activations. Runtime is dominated by per-call network latency to the tabpfn-client cloud API, not by dataset size, so the lever is call count (seeds × N × features), not row count.
**Where it shows up:** `TBCM/JASA_TabPFN_Experiments.py`, `TBCM/dataset_JASA.csv`, `TBCM/results/jasa_tabpfn_results.json`, `TBCM/figs/jasa_*.png`.

## 2026-08-20 — Draft 5 statistics run: protocol, blend weights, RF schedule

**Context:** Draft 4 shipped with placeholder numbers in Table 1 (all three baseline columns carried the same value per row), no target-alone baseline anywhere in the codebase, and no figure for `bm_ext_metrics_vs_n.png` or `tbcm_motor_map_F0.png`. Callum owned "finalize all results and figures by Aug 20" from the 2026-08-06 advisor meeting.
**Decision:**
- **One protocol for all seven configurations.** N ∈ {10,20,50,100,200,500}, 5 seeds, disjoint held-out pool of up to 1000 rows, R² and range-normalised RMSE — matching what Draft 4's Methods section already claimed. Superseded `BM_FiveMethod.py` (3 seeds, 500-row pool, no phonation filter).
- **BM target filtered to `ACFL > 30`** → 4,647 of 5,000 rows, matching the count Draft 4 states. Non-phonating rows have spurious F0.
- **The optimized transfer procedure is identical across PR, RF and NN**: source model + target-only + residual-correction + feature-augmentation sub-models, blended by non-negative weights. Previously only RF used the blend; PR was residual-only and NN was a fine-tune, so the draft's claim that "the same procedure" was applied to all three was not true of the code.
- **Blend weights are fit on out-of-fold (K = min(5,N)) sub-model predictions**, not in-sample.
- **Recalibrated `get_model_params`**: 300 trees throughout, capacity controlled by depth (3/6/10/unlimited at N < 50 / 250 / 1000 / above). The previous schedule set `min_samples_leaf = max(10, n//10)`, which forces every tree to a stump at N ≤ 100 and made the RF baseline a mean-predictor in the low-N regime the paper is about.
**Why:** The paper's central claim is "transfer barely beats the target-alone baseline on BM". In-sample blend weights let the target-only sub-model win weight by memorising the N training rows, which would have produced that result as an artifact of the blending rather than as a finding. Out-of-fold stacking gives the source-dependent sub-models a fair chance to earn weight — and they still don't help on BM (measured mean weight on the target-only sub-model at N=50 is 0.45, i.e. not degenerate). The result survives the stronger test.
**Where it shows up:** `paper_methods.py`, `Beam_Membrane/BM_PaperStats.py`, `TBCM/TBCM_PaperStats.py`, `TBCM/TBCM_MotorMaps.py`, `Beam_Membrane/BM_PaperFigures.py`, `paper_out/`.

## 2026-08-20 — Draft 4's "TabPFN wins on both targets" does not survive the rerun

**Context:** Draft 4 asserts TabPFN "is the strongest method at low N on both the aligned (TBCM) and the higher-fidelity (BM) target".
**Decision:** Report the measured result instead: TabPFN is best on BM from N=50 upward and on TBCM from N=100 upward. On TBCM at N=10–50 the optimized transfer methods beat it (F0 R² 0.93 vs 0.78 at N=10). Draft 5 states this and reframes the takeaway as *insensitivity to the fidelity gap* rather than uniform superiority.
**Why:** The exception is not a problem for the paper — it is the alignment principle operating. Transfer wins exactly where a well-aligned source exists and target data is scarcest, and loses that advantage entirely on BM. Claiming uniform superiority would have been contradicted by our own TBCM numbers, which Jesús and Emiro can now reproduce from the repo.
**Where it shows up:** `paper_out/FF_Draft_5.tex` abstract, Sec. 3.1, Sec. 3.2, Conclusion; `paper_out/sanity_check.py` check [5] reports every cell where TabPFN is not best.

## 2026-08-20 — `BM_TabPFN_SingleVsJoint.py` is degenerate; the "~0.05 gap" claim has no experiment

**Context:** The Draft-2 figure map lists a Sec 3.3 claim that a joint multi-output TabPFN head trails single-output heads by ~0.05 R².
**Decision:** Treat the claim as unsupported and leave it out of Draft 5 (Draft 4 had already dropped it).
**Why:** `_joint_head` standardises Y with a single `StandardScaler` over the whole output block, but `StandardScaler` standardises each column independently, so the "joint" head is mathematically identical to the "single" head. `results/bm_tabpfn_single_vs_joint.json` confirms it: the two are bit-for-bit equal and the recorded `mean_gap_single_minus_joint` is exactly 0.0. A real joint-head test needs a genuinely multi-output estimator, which `TabPFNRegressor` is not.
**Where it shows up:** `Beam_Membrane/BM_TabPFN_SingleVsJoint.py`, `Beam_Membrane/results/bm_tabpfn_single_vs_joint.json`.

## 2026-12-05 — All branches merged into `main`; repo reorganized for sharing with the group

**Context:** Jesús asked for a repository with the scripts behind the manuscript's figures and tables plus the datasets. Work was spread across `main`, PR #2, Callum's `cc/transrf-vs-tabpfn-fair` and `dev`, and the overnight reply run in Ben's Downloads folder. Jesús confirmed on 2026-12-05 that the BCM source should be the `a_LCA = 0.6` rows, and that TBCM Fig. 5 is the `P_L = 1000 Pa` slice.
**Decision:**
- PR #2 and Callum's branch (which contains `dev`) merged into `main`. In `TBCM_MotorMaps.py` and the map figures, main's `P_L = 1000` version won.
- The repo was made private, and the datasets are no longer committed: they live gitignored in `data/` and Ben shares them directly. Earlier commits still contain the old copies.
- The datasets moved to `data/` and were renamed:
  - `data_binary.parquet` → `bcm_source.parquet`
  - `JASA/dataset_JASA.parquet` → `tbcm_target.parquet` (newly tracked)
  - `dataset_BM_extended.csv` → `bm_target.csv`
  - older files → `data/extras/`
- The overnight `a_LCA = 0.6` scripts were ported into `pipeline/` with only their paths changed: `rerun06` became `lca06_*` and `maps06` became `maps_*`. `paper_methods.py` moved there too.
- Old experiment folders moved, with their structure intact, under `exploratory/`, with a data-copy helper and a `paper_methods` shim. The MATLAB BM generator moved to `matlab/bm/`.
**Why:**
- One obvious place for "how the paper's numbers are made", without rewriting ~100 exploratory scripts.
- Verified on 2026-12-05:
  - Step 1's source predictions match the overnight run exactly (max difference 0.0).
  - Step 2's first 5 of 18 progress lines are identical. The full rerun was then stopped by the machine running low on memory.
  - The table and figure scripts reproduce the overnight Table II cells and Table III (identical JSON).
  - The committed `pipeline/results/` files are the overnight run's outputs, made by the same code.
**Not done:** the October learning-curve/TabPFN/Frozen-NN scripts aren't in the repo (Callum). The README lists them as pending rather than pointing at the August scripts, which use a different source and inputs.


## 2026-12-21 — October paper scripts in `pipeline/`, rerun with the a_LCA = 0.6 source (#28)
**Context:** Jesús wants every figure and table reproducible from the repo, and the source is now BCM at a_LCA = 0.6 (180,471 rows).
**Decision:**
- The October scripts were ported into `pipeline/` with their paths changed and the source filter added: `paper_stats.py`, `motor_maps.py`, `paper_figures.py`, `paper_figstyle.py` and `paper_methods.py` (the October version, a superset of the old one).
- The source-dependent configurations were rerun; TabPFN was not. `--no-tabpfn` keeps the stored October TabPFN results, which were run with the local `tabpfn` 2.0.9 and v2 weights.
- Frozen NN is Ben's `freeze()` in `lca06_nn_transfer.py`, now actually run: k ∈ {0, 1, 2}, with both source and target scalers. The k and scaler choice is left open; see MEETING_NOTES 2026-12-21.
**Why:**
- TabPFN never sees the source, and Ben's data files give byte-for-byte the same train/test rows: target-only RF reproduces the October per-seed R² exactly.
- Rerunning TabPFN would cost about 1.5 h of CPU for identical numbers.
