"""Optimal outrigger levels on the 3D model of the Jin Mao Tower (jinmao3d.py), against the tapered continuum
model with the same EI(z), EA_c(z), d and wind profile, and against the as-built levels 25, 52 and 86.
Writes results_jinmao.json.  Run: python study_jinmao.py

Candidate levels: storeys 5-87 (two-storey trusses), minimum separation 3 storeys so that trusses never share a
chord floor.  Steps: verification; all 83 single levels (effective outrigger flexibility fitted to them); all
pairs; all triples on every other storey; for three trusses on the full grid, the continuum optimum, the rigid
dynamic program, sequential placement, the as-built set, the best third truss with the lower two as built, and a
one-swap search on the 3D model."""
import sys, json, time, pathlib, itertools
import numpy as np
from multiprocessing import Pool
from scipy.optimize import minimize_scalar
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'continuum'))
from tapered import TaperedTower
import jinmao3d as JM

NS, NZ = 2, 2                       # working mesh, within 0.02 % of a mesh with 6 x 4 elements
A_OUT = 0.15                        # truss member area, assumed
SEP = 3
STOREYS = list(range(5, 88))
ASBUILT = [25, 52, 86]
TC = TaperedTower(JM.H, JM.EI_fun, JM.EAc_fun, JM.D, JM.w_fun)
zs = lambda st: np.array(st, float)*JM.HST


def run(job):
    st, A = job
    return JM.JinMao(list(st), A_out=A, n_side=NS, nz=NZ).solve()


def J3(pool, sets, u0, A=A_OUT):
    return np.array(pool.map(run, [(tuple(s), A) for s in sets], chunksize=8))/u0


def Jc_batch(sets, S):
    """continuum drift ratio for many sets of storeys (vectorised)"""
    sets = np.asarray(sets); a = zs(sets)
    g = np.interp(a, TC.z, TC.G); m = np.interp(a, TC.z, TC.m); r = np.interp(a, TC.z, TC.r)
    A = np.minimum(g[:, :, None], g[:, None, :]) + S*np.eye(sets.shape[1])[None]
    Mo = np.linalg.solve(A, r[..., None])[..., 0]
    return 1.0 - (Mo*m).sum(1)/TC.u0


def ok(c):
    c = sorted(c); return all(c[i+1]-c[i] >= SEP for i in range(len(c)-1))


if __name__ == '__main__':
    t0 = time.time(); out = {'A_out': A_OUT, 'alpha_base': JM.ALPHA0, 'H': JM.H, 'mesh': [NS, NZ], 'sep': SEP}
    m = JM.JinMao(n_side=NS, nz=NZ); u0 = m.solve(); Rx, Mb = m.base_reactions(); zf = np.arange(JM.NST+1)*JM.HST
    out['verify'] = {'u0': u0, 'u0_over_H': JM.H/u0, 'u0_continuum_bending_only': TC.u0, 'equilibrium_rel': [abs(Rx + m.F.sum())/m.F.sum(), abs(Mb + (m.F*zf).sum())/(m.F*zf).sum()]}
    print('verify', out['verify'], flush=True)
    with Pool() as pool:
        singles = [[s] for s in STOREYS]
        j1 = J3(pool, singles, u0)
        GH = TC.G[-1]
        beta = minimize_scalar(lambda b: float(((Jc_batch(singles, b*GH) - j1)**2).sum()), bounds=(1e-4, 5.0), method='bounded', options={'xatol': 1e-6}).x
        S = beta*GH; c1 = Jc_batch(singles, S)
        out['singles'] = {'storeys': STOREYS, 'J3d': j1.tolist(), 'Jcont': c1.tolist(), 'beta_fit': beta, 'max_dev_pct': float(100*np.abs(c1/j1-1).max()),
                          'best_3d': [STOREYS[int(np.argmin(j1))], float(j1.min())]}
        print('singles beta %.4f dev %.2f%% best' % (beta, out['singles']['max_dev_pct']), out['singles']['best_3d'], round(time.time()-t0), 's', flush=True)

        def summarise(sets, j, label, S_=S):
            c = Jc_batch(sets, S_); b = int(np.argmin(j)); bc = int(np.argmin(c))
            k = len(sets[0]); _, sr = None, None
            o, Jr = TC.dp_rigid(zs(STOREYS) if label != 'coarse' else zs(sets_coarse_sites), k, SEP*JM.HST - 1e-6)
            sr = sorted(int(round(x/JM.HST)) for x in o); kr = [list(s) for s in sets].index(sr)
            return {'n': len(sets), 'pearson': float(np.corrcoef(j, c)[0, 1]), 'max_dev_pct': float(100*np.abs(c/j-1).max()),
                    'best_3d': [list(map(int, sets[b])), float(j[b])], 'cont': [list(map(int, sets[bc])), float(j[bc]), float(100*(j[bc]/j[b]-1))],
                    'rigid_dp': [sr, float(j[kr]), float(100*(j[kr]/j[b]-1))], 'within_1pct_share': float((j <= 1.01*j[b]).mean())}

        pairs = [list(c) for c in itertools.combinations(STOREYS, 2) if ok(c)]
        j2 = J3(pool, pairs, u0); out['pairs'] = summarise(pairs, j2, 'full'); out['pairs']['J3d'] = j2.tolist()
        g1 = STOREYS[int(np.argmin(j1))]; cand = [p for p in pairs if g1 in p]; gp = min(cand, key=lambda p: j2[pairs.index(p)])
        out['pairs']['sequential'] = [gp, float(j2[pairs.index(gp)]), float(100*(j2[pairs.index(gp)]/j2.min()-1))]
        print('pairs', {k: v for k, v in out['pairs'].items() if k != 'J3d'}, round(time.time()-t0), 's', flush=True)

        sets_coarse_sites = STOREYS[::2]
        trip_c = [list(c) for c in itertools.combinations(sets_coarse_sites, 3) if ok(c)]
        j3c = J3(pool, trip_c, u0); out['triples_coarse'] = summarise(trip_c, j3c, 'coarse'); out['triples_coarse']['J3d'] = j3c.tolist()
        print('triples coarse', {k: v for k, v in out['triples_coarse'].items() if k != 'J3d'}, round(time.time()-t0), 's', flush=True)

        # full grid, three trusses
        allt = np.array([c for c in itertools.combinations(STOREYS, 3) if ok(c)])
        cc = np.concatenate([Jc_batch(ch, S) for ch in np.array_split(allt, 10)]); cont3 = sorted(int(x) for x in allt[int(np.argmin(cc))])
        o, _ = TC.dp_rigid(zs(STOREYS), 3, SEP*JM.HST - 1e-6); rig3 = sorted(int(round(x/JM.HST)) for x in o)
        seq = []
        for _ in range(3):
            cands = [s for s in STOREYS if s not in seq and ok(seq+[s])]
            v = J3(pool, [sorted(seq+[s]) for s in cands], u0); seq.append(cands[int(np.argmin(v))])
        seq = sorted(seq)
        sel = list(cont3); cur = run((tuple(sel), A_OUT))/u0; ne = 1; imp = True
        while imp:
            imp = False
            for q in range(3):
                cands = [s for s in STOREYS if s not in sel and ok(sel[:q]+[s]+sel[q+1:])]
                v = J3(pool, [sorted(sel[:q]+[s]+sel[q+1:]) for s in cands], u0); ne += len(cands); b = int(np.argmin(v))
                if v[b] < cur - 1e-12: sel = sorted(sel[:q]+[cands[b]]+sel[q+1:]); cur = float(v[b]); imp = True
        third = [s for s in STOREYS if ok([25, 52, s])]
        vt = J3(pool, [sorted([25, 52, s]) for s in third], u0)
        designs = {'continuum_optimum': cont3, 'rigid_dp': rig3, 'sequential_3d': seq, 'as_built': ASBUILT, 'swap_3d': sel}
        Jd = dict(zip(designs, J3(pool, list(designs.values()), u0)))
        best = min(Jd.values())
        out['triples_full'] = {k: [designs[k], float(Jd[k]), float(100*(Jd[k]/best-1)), float(Jc_batch([designs[k]], S)[0])] for k in designs}
        out['triples_full']['swap_evals'] = ne
        out['third_sweep'] = {'storeys': third, 'J3d': vt.tolist(), 'best': [third[int(np.argmin(vt))], float(vt.min())],
                              'Jcont': Jc_batch([sorted([25, 52, s]) for s in third], S).tolist()}
        # as-built penalty with a heavier truss, and for the rigid continuum (planar reconstruction convention)
        out['as_built_heavy'] = {}
        for A in (0.5,):
            uu = J3(pool, [ASBUILT, sel, cont3], u0, A); out['as_built_heavy'][str(A)] = {'J': uu.tolist(), 'gap_pct_vs_swap_design': float(100*(uu[0]/min(uu)-1))}
        print('triples full', out['triples_full'], 'third', out['third_sweep']['best'], 'heavy', out['as_built_heavy'], round(time.time()-t0), 's', flush=True)
    out['u0'] = u0; out['seconds'] = time.time()-t0
    json.dump(out, open(HERE / 'results_jinmao.json', 'w'), default=float)
    print('done', round(time.time()-t0), 's', flush=True)
