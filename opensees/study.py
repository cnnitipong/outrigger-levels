"""Optimal outrigger levels on the 3D OpenSees model of B72, against the continuum model and the
dynamic program.  Writes results_3d.json.  Run: python study.py  (uses all cores)."""
import sys, json, time, pathlib, itertools
import numpy as np
from multiprocessing import Pool
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'continuum'))
import model as M
NX, NZ = 4, 2
ST = lambda i: int(71 - i)            # candidate index (from top) -> storey

def run(job):
    import b72_3d as B
    idx, A = job
    return B.Model([ST(i) for i in idx], A_out=A, nx=NX, nz=NZ).solve()

def J3(pool, sets, A, u0):
    return np.array(pool.map(run, [(tuple(s), A) for s in sets], chunksize=8))/u0

if __name__ == '__main__':
    t0 = time.time(); out = {'mesh': [NX, NZ]}
    with Pool() as pool:
        u0 = run(((), 1.0)); out['u0'] = u0
        # --- calibrate the standard member area: single outrigger at storey 36 matches continuum at omega = 0.15
        i36 = 71 - 36; target = M.J([i36], 0.15)
        lo, hi = 0.02, 2.0
        for _ in range(28):
            mid = (lo*hi)**0.5
            if run(((i36,), mid))/u0 > target: lo = mid
            else: hi = mid
        A_std = (lo*hi)**0.5; out['A_std'] = A_std; out['calib_target_J'] = target
        print('A_std', A_std, 'target', target, flush=True)
        singles = [(i,) for i in range(M.N)]
        pairs = [(i, j) for i, j in itertools.combinations(range(M.N), 2) if j - i >= 2]
        coarse = list(range(1, M.N, 3)); triples_c = [c for c in itertools.combinations(coarse, 3)]
        for name, A, om in [('stiff', 5.0, 0.0), ('standard', A_std, 0.15)]:
            r = {'A': A, 'omega': om}
            j1 = J3(pool, singles, A, u0); j2 = J3(pool, pairs, A, u0)
            c1 = M.J_batch(np.array(singles), om); c2 = M.J_batch(np.array(pairs), om)
            r.update(singles_3d=j1.tolist(), singles_cont=c1.tolist(), pairs=pairs, pairs_3d=j2.tolist(), pairs_cont=c2.tolist())
            b = int(np.argmin(j2)); r['best_pair_3d'] = [list(pairs[b]), float(j2[b])]
            Jdp, sdp = M.dp_rigid(2, msep=2); k = pairs.index(tuple(sdp)); r['dp_pair'] = [sdp, float(j2[k]), 100*(j2[k]/j2[b]-1)]
            bc = int(np.argmin(c2)); r['cont_pair'] = [list(pairs[bc]), float(j2[bc]), 100*(j2[bc]/j2[b]-1)]
            g1 = int(np.argmin(j1)); cand = [(q, p) for q, p in enumerate(pairs) if g1 in p]
            gq = min(cand, key=lambda t: j2[t[0]]); r['greedy_pair_3d'] = [list(gq[1]), float(j2[gq[0]]), 100*(j2[gq[0]]/j2[b]-1)]
            r['best_single_3d'] = [g1, float(j1[g1])]
            print(name, 'pairs done', {k_: r[k_] for k_ in ('best_pair_3d', 'dp_pair', 'cont_pair', 'greedy_pair_3d', 'best_single_3d')}, round(time.time()-t0), 's', flush=True)
            # --- k = 3 on a coarse grid of 21 sites: full enumeration on the 3D model
            j3 = J3(pool, triples_c, A, u0); b3 = int(np.argmin(j3))
            Jd3, sd3 = M.dp_rigid(3, msep=2, allowed=coarse); kk = triples_c.index(tuple(sd3))
            r['k3_coarse'] = {'sites': coarse, 'best_3d': [list(triples_c[b3]), float(j3[b3])], 'dp': [sd3, float(j3[kk]), 100*(j3[kk]/j3[b3]-1)],
                              'rank_of_dp': int((j3 < j3[kk]-1e-12).sum())+1, 'n': len(triples_c), 'all_3d': j3.tolist(),
                              'all_cont': M.J_batch(np.array(triples_c), om).tolist()}
            print(name, 'k3 coarse', r['k3_coarse']['best_3d'], r['k3_coarse']['dp'], 'rank', r['k3_coarse']['rank_of_dp'], round(time.time()-t0), 's', flush=True)
            # --- k = 3 and 4 on the full grid: DP then one-swap search on the 3D model
            for k in (3, 4):
                Jd, sel = M.dp_rigid(k, msep=2); cur = run((tuple(sel), A))/u0; start = cur; ne = 1; imp = True
                while imp:
                    imp = False
                    for q in range(k):
                        moves = [sorted(sel[:q]+[s]+sel[q+1:]) for s in range(M.N) if s not in sel]
                        moves = [m_ for m_ in moves if all(m_[a+1]-m_[a] >= 2 for a in range(k-1))]
                        v = J3(pool, moves, A, u0); ne += len(moves); a = int(np.argmin(v))
                        if v[a] < cur - 1e-9: sel, cur, imp = moves[a], float(v[a]), True
                r[f'k{k}_swap'] = {'dp': M.dp_rigid(k, msep=2)[1], 'J_dp_3d': start, 'polished': sel, 'J_polished_3d': cur, 'dp_gap_to_polished_pct': 100*(start/cur-1), 'evals': ne}
                print(name, f'k{k} swap', r[f'k{k}_swap'], round(time.time()-t0), 's', flush=True)
            out[name] = r
            json.dump(out, open(pathlib.Path(__file__).with_name('results_3d.json'), 'w'))
    print('done', round(time.time()-t0), 's')
