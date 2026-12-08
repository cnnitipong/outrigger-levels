"""Second 3D check: optimal outrigger levels on a tower with realistic proportions (tower3d.py), against the
continuum model with the same EI, EA_c and d.  Writes results_tower.json.  Run: python study_tower.py

Steps: verification (equilibrium, beam theory, mesh); all 62 single levels and all 1830 pairs (two-storey
separation) for two truss sizes; the effective beta of each size fitted to the 62 singles; all triples for the
realistic size; a one-swap search for k = 4.  The continuum designs use the fitted beta; the rigid designs are the
rigid dynamic program."""
import sys, json, time, pathlib, itertools
import numpy as np
from multiprocessing import Pool
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'continuum'))
import model as M
import tower3d as T
from scipy.optimize import minimize_scalar

# continuum model with the tower's properties (drift ratios do not depend on the load magnitude)
M.EI, M.EAc, M.d = T.EI, T.EAC, T.D
M.S = 1.0/M.EI + 2.0/(M.d**2*M.EAc)
ST = lambda i: int(71 - i)
MSEP = 2
SIZES = {'realistic': 0.10, 'heavy': 0.30}


def run(job):
    idx, A = job
    return T.Tower([ST(i) for i in idx], A_out=A).solve()


def J3(pool, sets, A, u0):
    return np.array(pool.map(run, [(tuple(s), A) for s in sets], chunksize=16))/u0


def sep_ok(c):
    return all(c[i+1]-c[i] >= MSEP for i in range(len(c)-1))


if __name__ == '__main__':
    t0 = time.time(); out = {'alpha': T.ALPHA, 'EI': T.EI, 'EAc': T.EAC, 'd': T.D, 'sizes': SIZES}
    # ---- verification
    v = {}
    m = T.Tower(); u0 = m.solve(); Rx, Mb = m.base_reactions()
    v['equilibrium_rel'] = [abs(Rx + m.F.sum())/m.F.sum(), abs(Mb + (m.F*np.arange(73)*3.5).sum())/(m.F*np.arange(73)*3.5).sum()]
    GA = T.EC/2/(1+T.NU)*2*T.BC*T.TW; ut = T.W*T.H**4/(8*T.EI) + T.W*T.H**2/(2*GA)
    v['u0'] = u0; v['u0_over_H'] = T.H/u0; v['timoshenko'] = ut; v['ratio_nu02'] = u0/ut
    v['ratio_nu0'] = T.Tower(nu=0.0).solve()/ut
    mesh = []
    for nx, nz in [(4, 1), (4, 2), (6, 2), (8, 2), (8, 4), (12, 4)]:
        mb = T.Tower(nx=nx, nz=nz); ub = mb.solve(); nd = mb.ndof()
        up = T.Tower([24, 49], A_out=SIZES['realistic'], nx=nx, nz=nz).solve()
        mesh.append({'nx': nx, 'nz': nz, 'ndof': nd, 'u0': ub, 'J_pair': up/ub})
    v['mesh'] = mesh; out['verify'] = v
    print('verify', json.dumps(v, default=float)[:800], round(time.time()-t0), 's', flush=True)

    singles = [(i,) for i in range(M.N)]
    pairs = [c for c in itertools.combinations(range(M.N), 2) if sep_ok(c)]
    with Pool() as pool:
        for name, A in SIZES.items():
            r = {'A': A}
            j1 = J3(pool, singles, A, u0)
            # effective beta: least squares of the continuum single-outrigger J against the 3D singles
            f = lambda b: float(((M.J_batch(np.array(singles), b) - j1)**2).sum())
            beta = minimize_scalar(f, bounds=(1e-4, 5.0), method='bounded').x
            c1 = M.J_batch(np.array(singles), beta)
            r.update(beta_fit=beta, singles_3d=j1.tolist(), singles_cont=c1.tolist(), singles_max_dev_pct=float(100*np.abs(c1/j1-1).max()))
            j2 = J3(pool, pairs, A, u0); c2 = M.J_batch(np.array(pairs), beta)
            b3 = int(np.argmin(j2)); bc = int(np.argmin(c2))
            Jr, sr = M.dp_rigid(2, msep=MSEP); kr = pairs.index(tuple(sorted(sr)))
            g1 = int(np.argmin(j1)); gp = min((p for p in pairs if g1 in p), key=lambda p: j2[pairs.index(p)])
            r.update(pairs=[list(p) for p in pairs], pairs_3d=j2.tolist(), pairs_cont=c2.tolist(),
                     pearson=float(np.corrcoef(j2, c2)[0, 1]), max_dev_pct=float(100*np.abs(c2/j2-1).max()),
                     best_pair_3d=[[ST(i) for i in pairs[b3]], float(j2[b3])],
                     cont_pair=[[ST(i) for i in pairs[bc]], float(j2[bc]), float(100*(j2[bc]/j2[b3]-1))],
                     rigid_dp_pair=[[ST(i) for i in sr], float(j2[kr]), float(100*(j2[kr]/j2[b3]-1))],
                     sequential_pair=[[ST(i) for i in gp], float(j2[pairs.index(gp)]), float(100*(j2[pairs.index(gp)]/j2[b3]-1))])
            print(name, 'beta', round(beta, 4), 'singles dev %.2f%%' % r['singles_max_dev_pct'], 'r %.4f' % r['pearson'],
                  'best', r['best_pair_3d'], 'cont', r['cont_pair'], 'rigid', r['rigid_dp_pair'], 'seq', r['sequential_pair'], round(time.time()-t0), 's', flush=True)
            out[name] = r
        # ---- all triples, realistic size
        A = SIZES['realistic']; beta = out['realistic']['beta_fit']
        trip = [c for c in itertools.combinations(range(M.N), 3) if sep_ok(c)]
        j3 = J3(pool, trip, A, u0); c3 = M.J_batch(np.array(trip), beta)
        b3 = int(np.argmin(j3)); bc = int(np.argmin(c3)); Jr, sr = M.dp_rigid(3, msep=MSEP); kr = trip.index(tuple(sorted(sr)))
        out['triples'] = {'n': len(trip), 'pearson': float(np.corrcoef(j3, c3)[0, 1]), 'max_dev_pct': float(100*np.abs(c3/j3-1).max()),
                          'best_3d': [[ST(i) for i in trip[b3]], float(j3[b3])],
                          'cont': [[ST(i) for i in trip[bc]], float(j3[bc]), float(100*(j3[bc]/j3[b3]-1))],
                          'rigid_dp': [[ST(i) for i in sr], float(j3[kr]), float(100*(j3[kr]/j3[b3]-1))],
                          'within_1pct_share': float((j3 <= 1.01*j3[b3]).mean())}
        print('triples', {k: v for k, v in out['triples'].items()}, round(time.time()-t0), 's', flush=True)
        # ---- k = 4: continuum optimum (enumerated on the continuum model), rigid DP, one-swap search on 3D
        q4 = np.array([c for c in itertools.combinations(range(M.N), 4) if sep_ok(c)])
        cq = np.concatenate([M.J_batch(ch, beta) for ch in np.array_split(q4, 20)]); cont4 = [int(x) for x in q4[int(np.argmin(cq))]]
        Jr4, sr4 = M.dp_rigid(4, msep=MSEP); sr4 = sorted(int(x) for x in sr4)
        sel = list(cont4); cur = run((tuple(sel), A))/u0; ne = 1; imp = True
        while imp:
            imp = False
            for q in range(4):
                cands = [s for s in range(M.N) if s not in sel and sep_ok(sorted(sel[:q]+[s]+sel[q+1:]))]
                vals = J3(pool, [sorted(sel[:q]+[s]+sel[q+1:]) for s in cands], A, u0); ne += len(cands)
                b = int(np.argmin(vals))
                if vals[b] < cur - 1e-12: sel = sorted(sel[:q]+[cands[b]]+sel[q+1:]); cur = float(vals[b]); imp = True
        jc4 = run((tuple(cont4), A))/u0; jr4 = run((tuple(sr4), A))/u0
        out['k4'] = {'swap': [[ST(i) for i in sel], cur], 'evals': ne,
                     'cont': [[ST(i) for i in cont4], jc4, 100*(jc4/cur-1)], 'rigid_dp': [[ST(i) for i in sr4], jr4, 100*(jr4/cur-1)]}
        print('k4', out['k4'], round(time.time()-t0), 's', flush=True)
    out['u0'] = u0; out['seconds'] = time.time()-t0
    json.dump(out, open(HERE / 'results_tower.json', 'w'), default=float)
    print('done', round(time.time()-t0), 's')
