"""Does the top-drift optimum also control the peak inter-storey drift?  B72 continuum model, all designs
enumerated for k = 2 and 3, uniform and triangular load, rigid and beta = 0.15.  Peak inter-storey drift =
max over the 72 storeys of |y(z_s) - y(z_s-1)| / 3.5 m, from the exact deflection profile.  Writes interstorey.json."""
import sys, json, pathlib, itertools
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'continuum'))
import model as M
out = {}
for load in ('uniform', 'triangular'):
    _, y0, *_ = M.deflection_profile([], 0.0, load, npts=73)
    idr0 = np.abs(np.diff(y0)).max()/M.HST
    for beta in (0.0, 0.15):
        for k in (2, 3):
            sets = list(itertools.combinations(range(M.N), k))
            J = M.J_batch(np.array(sets), beta, load)
            P = np.array([np.abs(np.diff(M.deflection_profile(list(s), beta, load, npts=73)[1])).max()/M.HST for s in sets])/idr0
            iJ, iP = int(np.argmin(J)), int(np.argmin(P))
            st = lambda s: sorted(int(71 - i) for i in s)
            r = {'top_opt': st(sets[iJ]), 'idr_opt': st(sets[iP]),
                 'idr_loss_at_top_opt_pct': float(100*(P[iJ]/P[iP] - 1)),
                 'top_loss_at_idr_opt_pct': float(100*(J[iP]/J[iJ] - 1)),
                 'idr_ratio_best': float(P[iP]), 'share_within_1pct_idr': float((P <= 1.01*P[iP]).mean()),
                 'spearman_top_vs_idr': float(np.corrcoef(np.argsort(np.argsort(J)), np.argsort(np.argsort(P)))[0, 1])}
            out[f'{load}_b{beta}_k{k}'] = r
            print(load, beta, k, r, flush=True)
json.dump(out, open(HERE / 'interstorey.json', 'w'), indent=1)
