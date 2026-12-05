# Step 4. Table II cells that depend on the BCM source (TransRF, NN transfer) and the source-alone reference lines,
# with the a_LCA = 0.6 source. Reads results/transrf_lca06.json and results/nn_lca06_{TBCM,BM}_blend.json;
# writes results/table_ii_lca06.md. Values are means over seeds 42-46 (1,000 test rows each).
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths as PT
import json
import numpy as np

OUT = ['F0', 'SPL', 'ACFL', 'PC']
NAME = {'F0': 'f_o', 'SPL': 'SPL', 'ACFL': 'ACFL', 'PC': 'P_C'}
NS = ['10', '20', '50', '100', '200', '500']
tr = json.load(open(os.path.join(PT.RESULTS, 'transrf_lca06.json')))
nn = {**json.load(open(os.path.join(PT.RESULTS, 'nn_lca06_TBCM_blend.json'))),
      **json.load(open(os.path.join(PT.RESULTS, 'nn_lca06_BM_blend.json')))}
# Same configurations the manuscript used: TBCM with 4 outputs; BM source with 5 outputs (incl. CPP).
CFG = {'TBCM': ('TBCM_lca06_O4', 'TBCM|JASA06_O4|blend'), 'BM': ('BM_lca06_O5', 'BM|O5|blend')}

L = ['# Table II source-dependent cells, BCM source a_LCA = 0.6', '',
     'R^2 at N = 50, mean of seeds 42-46. "NN transfer" is the three-branch NN blend (see README).', '']
for t, (kt, kn) in CFG.items():
    L += [f'## {t}', '', '| Output | RF (target only) | TransRF | NN transfer | Source alone (mean over N) |', '|---|---|---|---|---|']
    for j, o in enumerate(OUT):
        rf = tr[kt]['50']['RF'][j][0]
        trf = tr[kt]['50']['TransRF'][j][0]
        nnt = nn[kn]['50']['r2'][j]
        src = np.mean([tr[kt][n]['SRC'][j][0] for n in NS])
        L.append(f'| {NAME[o]} | {rf:.4f} | {trf:.4f} | {nnt:.4f} | {src:.4f} |')
    L += ['', f'TransRF R^2 by N ({t}):', '', '| Output | ' + ' | '.join(f'N={n}' for n in NS) + ' |', '|---|' + '---|' * len(NS)]
    for j, o in enumerate(OUT):
        L.append(f'| {NAME[o]} | ' + ' | '.join(f'{tr[kt][n]["TransRF"][j][0]:.3f}' for n in NS) + ' |')
    L.append('')
out = os.path.join(PT.RESULTS, 'table_ii_lca06.md')
open(out, 'w', encoding='utf8').write('\n'.join(L))
print('\n'.join(L))
print('wrote', out)
