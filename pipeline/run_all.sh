#!/usr/bin/env bash
# Regenerates every result in pipeline/results and pipeline/figures, one step at a time.
# Takes about 75 minutes on a 14-core laptop. Each step's output is listed in pipeline/README.md.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p logs
run() { echo "== $*"; python "$@" > "logs/${1%.py}${2:+_$2}.log" 2>&1; }

# Learning-curve cells that depend on the BCM source (a_LCA = 0.6): Table II, source-alone lines
run lca06_source_rf.py
run lca06_transrf.py
run lca06_nn_transfer.py TBCM_blend
run lca06_nn_transfer.py BM_blend
run lca06_nn_transfer.py TBCM_freeze
run lca06_nn_transfer.py BM_freeze
run lca06_table_ii.py

# Activation maps: Table III TransRF columns and the map figures
run maps_source_rf.py
run maps_transrf.py
run maps_table_iii.py

# Learning curves (Figs. 3-4), all eight configurations incl. both TabPFN heads, and the activation maps (Figs. 5-6)
# with Table III. --no-tabpfn keeps the stored TabPFN results (target-only, so the source does not affect them);
# drop the flag to rerun TabPFN as well (local tabpfn 2.0.9, v2 weights, about 1.5 h more on CPU).
run paper_stats.py tbcm --no-tabpfn
run paper_stats.py bm --no-tabpfn
run motor_maps.py --no-tabpfn
run paper_figures.py
echo "done; see results/ and figures/"
