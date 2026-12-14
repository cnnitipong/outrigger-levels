"""Reproduces the 'extra' k=3 and k=4 entries of results_3d.json and adds the coarse-grid check.
The continuum-optimal designs for standard trusses (omega = 0.15, two-storey separation, no forbidden band)
are found by enumeration on the continuum model and evaluated on the 3D model; the gap is measured against
the one-swap result stored by study.py, and, for k = 3, against the enumerated optimum on the 21-level grid.
Run: python extra_k34.py  (needs results_3d.json from study.py; about one minute)."""
import sys, json, itertools, pathlib
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'continuum'))
import model as M
from study import run

R = json.load(open(HERE / 'results_3d.json'))
std = R['standard']; A, u0 = std['A'], R['u0']
out = {}
for k in (3, 4):
    combs = np.array([c for c in itertools.combinations(range(M.N), k) if all(c[i+1]-c[i] >= 2 for i in range(k-1))])
    best = np.inf; bc = None
    for chunk in np.array_split(combs, max(1, len(combs)//50000)):
        v = M.J_batch(chunk, 0.15); i = int(np.argmin(v))
        if v[i] < best: best, bc = float(v[i]), [int(x) for x in chunk[i]]
    J3 = run((tuple(bc), A))/u0
    ref = std[f'k{k}_swap']['J_polished_3d']
    out[f'k{k}'] = {'cont_opt': bc, 'J_cont': best, 'J_3d': J3, 'J_swap_ref_3d': ref, 'gap_to_swap_pct': 100*(J3/ref-1)}
    print(k, out[f'k{k}'], flush=True)
# coarse grid, k = 3: continuum-optimal triple on the same 21 levels against the enumerated 3D optimum
coarse = list(range(1, M.N, 3)); trip = [c for c in itertools.combinations(coarse, 3)]
vc = M.J_batch(np.array(trip), 0.15); bt = trip[int(np.argmin(vc))]
kc = std['k3_coarse']; a3 = np.array(kc['all_3d']); best3 = float(a3.min())
assert len(a3) == len(trip)
Jbt = float(a3[trip.index(bt)])
out['k3_coarse'] = {'cont_opt': [int(x) for x in bt], 'J_3d': Jbt, 'best_3d': kc['best_3d'], 'gap_to_enum_pct': 100*(Jbt/best3-1)}
print('coarse', out['k3_coarse'])
json.dump(out, open(HERE / 'extra_k34.json', 'w'), indent=1)
