# CLAUDE.md

> Auto-loaded by Claude Code in every session. Read this first.

## Project mission

Map vocal-fold motor inputs (`a_CT`, `a_TA`, `PS`) to `F0`, `SPL`, `ACFL` and `PC` using ML regressors. Train on a cheap source model (BCM, `a_LCA = 0.6`) and **transfer-learn** to expensive targets (TBCM, Beam-Membrane) so we need fewer expensive simulations, and compare against TabPFN. Paper: *Data-efficient surrogates for vocal-fold models* (manuscript on Overleaf).

Work happens on short branches off `main`. On 2026-12-05 every branch was merged into `main` and the repo was reorganized (see the 2026-12-05 entry in `docs/DECISIONS.md`).

## Repo map

| Path | Status | What it is |
|---|---|---|
| `data/` | **paper data (untracked)** | `bcm_source.parquet`, `tbcm_target.parquet`, `bm_target.csv` (+ `extras/`), gitignored. Provenance and filters in `data/README.md` |
| `pipeline/` | **paper code** | Scripts behind the manuscript's numbers (`run_all.sh`), shared `paper_methods.py`, `paths.py`; output in `results/`, `figures/` |
| `matlab/bm/` | paper data gen | BM dataset generation scripts + methodology (solver not included) |
| `exploratory/` | reference | Earlier experiments, structure unchanged: `Beam_Membrane/`, `TBCM/`, `JASA/` (Callum), `VocalFoldRegression/` (Ben), `paper_out/` (Draft 5), `archive/`. Run `exploratory/setup_data.py` first |
| `paper/` | writeup | Older LaTeX copy; Overleaf is canonical |
| `team/` | **shared coordination** | Agile workspace for Ben + Callum: TODO, BOARD, MEETING_NOTES — both Claude workflows read this |
| `docs/` | docs | Architecture, milestones, roadmap, glossary, decisions, `PROJECT_GUIDE.md` (Callum's onboarding; pre-reorg paths) |

> Local-only (untracked, third-party): `exploratory/VocalFoldRegression/Beam+Membrane_ForSean/` (Sean's MATLAB solver — gitignored by name anywhere in the tree; never commit it). `OpenIFEM/`, `glottal_area/` and other root folders on Ben's machine are untracked.

## Stack

- **Python**: `scikit-learn`, `torch` (autoencoders), `tensorflow` / `keras` (legacy NN), `pandas`, `numpy`, `matplotlib`, `joblib`, `scipy`
- **MATLAB**: BM data generation. Two scripts coexist:
  - `matlab/bm/Generate_BM_Dataset.m` + `Generate_BM_Dataset_Extended.m` (current — 5,000 samples, solver `Membrane_Beam_Solver_MyImplementation2`, not in the repo)
  - Sean's `exploratory/VocalFoldRegression/Beam+Membrane_ForSean/Randomly_Generating_Data_Membrane_Beam_Model.m` (older, untracked locally)

## Hard conventions — obey these

1. **Per-domain StandardScalers.** Each domain (male, female, BM, TBCM) fits its own input scaler and its own per-output scalers (one for `F0`, one for `SPL`). Never reuse a scaler across domains — it destroyed early female-BCM transfer results (`exploratory/VocalFoldRegression/BCM Model/NeuralNetwork/interpret.txt`).
2. **Schema is fixed.** Inputs always `[a_CT, a_TA, PS]`. Paper outputs `[F0, SPL, ACFL, PC]`. Don't reorder. (BM has an extra `a_LCA` column we **drop** — a stated limitation, see DECISIONS.)
3. **Reproducibility.** `random_state=42`, `test_size=0.2` train/test split — match every existing script.
4. **Adaptive RF complexity.** For new RF transfer scripts, scale `n_estimators` and `max_depth` by sample count using a `get_model_params(n_samples)` function (pattern in `exploratory/Beam_Membrane/BM_TransferRF.py:51`). Don't hardcode `n_estimators=300` for small-data targets.
5. **Data loading convention.** New code reads datasets from `data/` through `pipeline/paths.py` (`PT.BCM_SOURCE`, `PT.TBCM_TARGET`, `PT.BM_TARGET`) and renames `Ps` → `PS`. Exploratory scripts keep their old per-folder pattern (`pd.read_csv('dataset_*.csv', index_col=0)`) and get their copies from `exploratory/setup_data.py`.
6. **Don't blob-commit binaries.** Datasets are never committed: they live untracked in `data/` (gitignored; Ben shares them directly); `.csv`, `.parquet`, `*.txt`, `*.mat`, `*.ipynb` are gitignored everywhere else, and `pipeline/cache/` is gitignored. `.pkl`/`.keras` are committed selectively.
7. **Append a line to `docs/DECISIONS.md`** whenever you make a non-obvious judgment call (hyperparam choice, weighting, transfer strategy variant, scope change).
8. **No absolute paths.** Resolve data and output paths relative to the script via `os.path.dirname(os.path.abspath(__file__))`. A hardcoded `C:/Users/...` breaks the repo for everyone else.

## Team workflow — `/team/` is shared between Ben and Callum

Ben and Callum coordinate via the `/team/` folder. **Both Claude workflows read it**, so updating it here updates context for both of us. Sync cadence is a few times a week at 1pm. Responsibilities are split per-task via an owner field, not by domain — both contributors can pick up work in either codebase area.

When you (Claude) start a non-trivial task:

1. **Read `team/TODO.md` and `team/BOARD.md` first.** Don't duplicate work that's already in flight, and don't silently take over a task owned by the other person.
2. **If the task isn't on the board, add a row to `team/TODO.md`** with owner, status, priority. Mirror it in `team/BOARD.md`.
3. **When picking it up**, set status to `in-progress` in both files. When finishing, set to `review` (so the other person can ack) or `done` if already acked.
4. **For cross-owner work** (touching the other person's code), don't act unilaterally — write a note in `team/MEETING_NOTES.md` for the next 1pm sync.
5. **Never delete TODO rows.** Items go `done` and migrate to `docs/MILESTONES.md` after a sync cycle. We want a record.

See `team/README.md` for full conventions (owner values, status values, priority labels).

## Interaction conventions

- When you need to ask Ben multiple-choice or preference questions, use the `AskUserQuestion` tool ("planning format" — rendered as chips). Don't ask A/B/C/D in plain text. Inline prose questions are fine only for genuinely open-ended prompts.

## Working style — reduce common LLM coding mistakes

**Tradeoff:** these bias toward caution over speed. For trivial tasks, use judgment.

### 1. Think before coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them — don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

### 2. Simplicity first

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

### 3. Surgical changes

**Touch only what you must. Clean up only your own mess.**

- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it — don't delete it.
- Remove imports/variables/functions that YOUR changes made unused; leave pre-existing dead code alone unless asked.

The test: every changed line should trace directly to the request.

### 4. Goal-driven execution

**Define success criteria. Loop until verified.**

- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan with a verification check per step. Strong success criteria let you loop independently; weak criteria ("make it work") require constant clarification.

## Where to look

- **What's in flight + who owns it → [`team/TODO.md`](team/TODO.md), [`team/BOARD.md`](team/BOARD.md)**
- **Recent meeting decisions → [`team/MEETING_NOTES.md`](team/MEETING_NOTES.md)**
- System design, regressor matrix, transfer methods → [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- What's been done (dated) → [`docs/MILESTONES.md`](docs/MILESTONES.md)
- Strategic research roadmap → [`docs/ROADMAP.md`](docs/ROADMAP.md)
- Term lookup → [`docs/GLOSSARY.md`](docs/GLOSSARY.md)
- Why we chose X → [`docs/DECISIONS.md`](docs/DECISIONS.md)
- Callum's hands-on guide for `exploratory/Beam_Membrane/` and `exploratory/TBCM/` → [`docs/PROJECT_GUIDE.md`](docs/PROJECT_GUIDE.md) (pre-reorg paths)
- What the data is and how it was filtered → [`data/README.md`](data/README.md)

## Contributors

Equal collaborators. Per-task ownership tracked in [`team/TODO.md`](team/TODO.md), not by codebase area — either of us may pick up work in either part of the repo. Author-of-the-original-code listed below for context only.

- **Ben Gladney** — author of `exploratory/VocalFoldRegression/` and `pipeline/` (male/female BCM, RF/NN/PR baselines and transfer).
- **Callum Camazzola** — author of `exploratory/Beam_Membrane/`, `exploratory/TBCM/` and `pipeline/paper_methods.py` (BCM → BM and BCM → TBCM transfer; RF and autoencoder methods). Joined 2026-01.
