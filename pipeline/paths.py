"""Locations used by every pipeline script, resolved from this file so scripts run from any directory."""
import os
import sys

PIPELINE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(PIPELINE)
DATA = os.path.join(ROOT, 'data')
RESULTS = os.path.join(PIPELINE, 'results')
FIGURES = os.path.join(PIPELINE, 'figures')
CACHE = os.path.join(PIPELINE, 'cache')  # large intermediate arrays, gitignored

BCM_SOURCE = os.path.join(DATA, 'bcm_source.parquet')    # 360,750 rows; the paper uses a_LCA = 0.6 (180,471)
TBCM_TARGET = os.path.join(DATA, 'tbcm_target.parquet')  # 80,751 rows; the paper uses a_LCA = 0.6 (43,102)
BM_TARGET = os.path.join(DATA, 'bm_target.csv')          # 5,000 rows; the paper uses ACFL > 30 (4,647)

for _d in (RESULTS, FIGURES, CACHE):
    os.makedirs(_d, exist_ok=True)

if PIPELINE not in sys.path:
    sys.path.insert(0, PIPELINE)
