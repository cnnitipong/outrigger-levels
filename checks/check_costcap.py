"""Placement and sizing under a cost cap on B72 (Section 6 of the paper).  Continuum model, omega = 0.15 for the
standard class, uniform load, three classes (stiffness x0.5/1.0/1.8, cost 1.0/1.6/2.4), four-level separation,
refuge band excluded, at most four outriggers.  Cost of a design = sum over outriggers of (f + class cost), where f is
a fixed cost per outrigger storey (f = 0 in the main instance).
 1. enumerated optimum and the deterministic greedy + single-move local search at caps 3.2 and 4.8;
 2. where local search ends from EVERY feasible start at cap 3.2 (no sampler);
 3. 30 seeds of local search with random restarts, a genetic algorithm and random sampling;
 4. map of the gap of the deterministic search over the cap, for f = 0, 0.5 and 1.0;
 5. the same search on the 3D OpenSees enumeration (opensees/results_costcap.json), if present.
Writes costcap.json.  Run: python checks/check_costcap.py  (about 40 min; step 2 is the slow one)."""
import sys, json, time, pathlib, itertools
import numpy as np
from multiprocessing import Pool
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'continuum'))
import model as M
import solvers_joint as SV
OM = 0.15; KMAX = 4
ALLOWED = [i for i in range(M.N) if i not in M.FORBID_IDX]
ST = lambda a: int(71 - a)


def cost(dz, f=0.0):
    return sum(f + M.CLASS_COST[c] for _, c in dz)


def feasible(dz, cap, f=0.0):
    lv = sorted(a for a, _ in dz)
    if len(lv) > KMAX or any(a in M.FORBID_IDX for a in lv): return False
    if any(lv[t+1]-lv[t] < M.MSEP for t in range(len(lv)-1)): return False
    return cost(dz, f) <= cap + 1e-9


def enumerate_all(cap, f=0.0, keep=False):
    """every feasible design; returns (best J, best design, count[, designs, J array])"""
    best = (2.0, None); cnt = 0; D = []; Jall = []
    for k in range(1, KMAX+1):
        combs = [c for c in itertools.combinations(ALLOWED, k) if all(c[t+1]-c[t] >= M.MSEP for t in range(k-1))]
        xs = M.X_CAND[np.array(combs)]; b, m, D0 = M.load_terms(xs)
        A0 = M.S*(M.H - np.maximum(xs[:, :, None], xs[:, None, :]))
        for cl in itertools.product(range(3), repeat=k):
            if k*f + M.CLASS_COST[list(cl)].sum() > cap + 1e-9: continue
            So = np.array([M.So_of(OM, M.CLASS_MULT[c]) for c in cl])
            Mo = np.linalg.solve(A0 + np.diag(So)[None], b[..., None])[..., 0]
            Jv = 1 - (Mo*m).sum(1)/D0; cnt += len(combs); i = int(np.argmin(Jv))
            if Jv[i] < best[0]: best = (float(Jv[i]), tuple(zip(map(int, combs[i]), cl)))
            if keep: D += [tuple(zip(c, cl)) for c in combs]; Jall.append(Jv)
    return (best[0], best[1], cnt) + ((D, np.concatenate(Jall)) if keep else ())


def Jc(dz):
    dz = tuple(sorted(dz))
    return M.J([a for a, _ in dz], OM, 'uniform', [c for _, c in dz]) if dz else 1.0


def moves(dz, cap, f):
    lv = [a for a, _ in dz]; out = []
    for t, (a, c) in enumerate(dz):
        out += [dz[:t] + ((a, c2),) + dz[t+1:] for c2 in range(3) if c2 != c]
        out += [dz[:t] + ((a2, c),) + dz[t+1:] for a2 in range(M.N) if a2 != a]
        out.append(dz[:t] + dz[t+1:])
    out += [dz + ((a2, c2),) for a2 in range(M.N) if a2 not in lv for c2 in range(3)]
    return [m for m in out if feasible(m, cap, f)]


def local_search(dz, cap, f, Jfun, cache):
    """single-move local search, improving moves accepted as found, to convergence"""
    def ev(d):
        k = tuple(sorted(d))
        if k not in cache: cache[k] = Jfun(k)
        return cache[k]
    cur = ev(dz)
    while True:
        improved = False
        for m in moves(dz, cap, f):
            v = ev(m)
            if v < cur - 1e-12: dz, cur, improved = m, v, True
        if not improved: return tuple(sorted(dz)), cur


def greedy_ls(cap, f, Jfun, rule='gain'):
    """deterministic: greedy forward addition of the feasible outrigger that most reduces drift (rule 'gain') or that
    most reduces drift per unit of added cost (rule 'ratio'), then local search"""
    cache = {}; dz = (); cur = 1.0
    def ev(d):
        k = tuple(sorted(d))
        if k not in cache: cache[k] = Jfun(k)
        return cache[k]
    while True:
        c = [m for m in moves(dz, cap, f) if len(m) == len(dz)+1]
        if not c: break
        if rule == 'gain': v, m = min((ev(m), m) for m in c)
        else: _, v, m = min(((ev(m) - cur)/(cost(m, f) - cost(dz, f)), ev(m), m) for m in c)
        if v < cur - 1e-12: dz, cur = m, v
        else: break
    g = (tuple(sorted(dz)), cur, len(cache))
    dz, cur = local_search(dz, cap, f, Jfun, cache)
    return {'greedy': [list(map(int, p)) for p in g[0]], 'J_greedy': g[1], 'evals_greedy': g[2],
            'design': [list(map(int, p)) for p in dz], 'J': cur, 'evals': len(cache)}


def responses(dz):
    """base moment of the core [MN m], peak inter-storey drift ratio [%], restraining moments [MN m]"""
    dz = sorted(dz); z, y, Mcore, Mo, D, D0 = M.deflection_profile([a for a, _ in dz], OM, 'uniform', [c for _, c in dz], npts=72*40+1)
    ys = y[::40]; idr = np.diff(ys)/M.HST
    return {'base_moment_MNm': float(Mcore[0])/1e6, 'peak_idr_pct': float(100*idr.max()), 'M_MNm': [float(v)/1e6 for v in Mo],
            'storeys': [ST(a) for a, _ in dz], 'classes': [int(c) for _, c in dz], 'cost': float(cost(dz))}


def campaign(job):
    method, cap, B, seed = job
    o, info = SV.run_joint(method, cap, B, seed)
    return [method, cap, B, seed, float(o.best[0])]


def map_point(job):
    f, cap = job
    Jopt, dopt, cnt = enumerate_all(cap, f)
    g = greedy_ls(cap, f, Jc); g2 = greedy_ls(cap, f, Jc, 'ratio')
    return {'f': f, 'J_ratio': g2['J'], 'ratio': g2['design'], 'gap_ratio_pct': 100*(g2['J']/Jopt - 1), 'cap': cap, 'states': cnt, 'J_opt': Jopt, 'opt': [list(map(int, p)) for p in dopt],
            'J_search': g['J'], 'search': g['design'], 'gap_pct': 100*(g['J']/Jopt - 1), 'evals': g['evals']}


def basins(D, Jarr, cap):
    """end point of local search from every feasible design, on a table of J"""
    tab = {tuple(sorted(d)): float(v) for d, v in zip(D, Jarr)}; tab[()] = 1.0
    end = {}; cache = dict(tab)
    for d in D:
        e, v = local_search(tuple(d), cap, 0.0, tab.__getitem__, cache)
        end[e] = end.get(e, 0) + 1
    return sorted(([[list(map(int, p)) for p in e], tab[e], n] for e, n in end.items()), key=lambda r: -r[2])


if __name__ == '__main__':
    t0 = time.time(); out = {}
    if '--shell' in sys.argv: out = json.load(open(HERE / 'costcap.json'))
    else:
        # 1. certificates and the deterministic search
        for cap in (3.2, 4.8):
            Jopt, dopt, cnt = enumerate_all(cap); g = greedy_ls(cap, 0.0, Jc)
            out[f'cap{cap}'] = {'states': cnt, 'J_opt': Jopt, 'opt': [list(map(int, p)) for p in dopt], 'opt_resp': responses(dopt),
                                'search': g, 'search_resp': responses([tuple(p) for p in g['design']]), 'gap_pct': 100*(g['J']/Jopt - 1)}
            print(cap, cnt, dopt, Jopt, g['design'], g['J'], g['evals'], flush=True)
        r0 = M.deflection_profile([], OM)[2][0]/1e6; out['base_moment_bare_MNm'] = float(r0)
        o, s = out['cap3.2']['opt_resp'], out['cap3.2']['search_resp']
        out['cap3.2']['base_moment_penalty_pct'] = 100*(s['base_moment_MNm']/o['base_moment_MNm'] - 1)
        # 2. basins from every feasible start at cap 3.2
        _, _, cnt, D, Jarr = enumerate_all(3.2, keep=True)
        if '--resume' in sys.argv:      # counts printed by the interrupted run of 2026-12-10 (same code, same table)
            known = [(((13, 0), (29, 0), (43, 0)), 18845), (((18, 1), (40, 1)), 3950), (((28, 2),), 55)]
            bs = [[[list(p) for p in e], float(Jc(e)), n] for e, n in known]; assert sum(b[2] for b in bs) == cnt
        else: bs = basins(D, Jarr, 3.2)
        out['basins_all_starts'] = {'starts': cnt, 'ends': bs[:6], 'n_ends': len(bs)}
        print('basins', [(b[0], b[2]) for b in bs[:5]], len(bs), round(time.time()-t0), 's', flush=True)
        # 2b. the 300 random starts of the sampler used for restarts (number of outriggers first, then a feasible design)
        rng = np.random.default_rng(1); tab = {tuple(sorted(d)): float(v) for d, v in zip(D, Jarr)}; tab[()] = 1.0; cache = dict(tab); end = {}
        for _ in range(1000):
            e, v = local_search(SV.random_feasible_joint(rng, 3.2), 3.2, 0.0, tab.__getitem__, cache); end[e] = end.get(e, 0) + 1
        out['basins_sampler_1000'] = sorted(([[list(map(int, p)) for p in e], n] for e, n in end.items()), key=lambda r: -r[1])
        with Pool(int(next((a[7:] for a in sys.argv if a.startswith('--proc=')), 8))) as pool:
            # 3. campaigns, 30 seeds
            jobs = [(m, cap, B, s) for cap in (3.2, 4.8) for B in (600, 2000) for m in ('greedy+LS', 'GA', 'random') for s in range(30)]
            res = pool.map(campaign, jobs, chunksize=4); camp = {}
            for m, cap, B, s, Jb in res:
                camp.setdefault(f'{cap}|{B}|{m}', []).append(100*(Jb/out[f'cap{cap}']['J_opt'] - 1))
            out['campaign'] = {k: {'gaps_pct': v, 'hits': int(sum(g < 1e-6 for g in v)), 'n': len(v), 'median': float(np.median(v)), 'worst': float(max(v))} for k, v in camp.items()}
            for k, v in out['campaign'].items(): print(k, v['hits'], '/', v['n'], 'median %.3f worst %.3f' % (v['median'], v['worst']), flush=True)
            print('campaign', round(time.time()-t0), 's', flush=True)
            # 4. map over the cap and the fixed cost per outrigger storey
            caps = [round(c, 1) for c in np.arange(1.0, 6.41, 0.2)]
            jobs = [(f, c) for f in (0.0, 0.5, 1.0) for c in caps if c >= 1.0 + f - 1e-9]
            out['map'] = pool.map(map_point, jobs, chunksize=1)
        for f in (0.0, 0.5, 1.0):
            g2 = [p['gap_ratio_pct'] for p in out['map'] if p['f'] == f]; print('  ratio rule: trapped >1 %:', sum(x > 1 for x in g2), 'max %.2f' % max(g2))
            g = [p['gap_pct'] for p in out['map'] if p['f'] == f]
            print('f', f, 'caps', len(g), 'trapped >1 %:', sum(x > 1 for x in g), 'max gap %.2f' % max(g), flush=True)
    # 5. the same search on the 3D enumeration
    p3 = HERE.parent / 'opensees' / 'results_costcap.json'
    if p3.exists():
        R = json.load(open(p3)); D3 = [tuple(tuple(p) for p in d) for d in R['designs']]; tab3 = {tuple(sorted(d)): v for d, v in zip(D3, R['J'])}; tab3[()] = 1.0
        g = greedy_ls(3.2, 0.0, tab3.__getitem__); i = int(np.argmin(R['J'])); bs3 = basins(D3, R['J'], 3.2)
        cont = tuple(tuple(p) for p in out['cap3.2']['opt'])
        out['shell3d'] = {'states': len(D3), 'J_opt': R['J'][i], 'opt': R['designs'][i], 'search': g, 'gap_pct': 100*(g['J']/R['J'][i] - 1),
                          'J_of_continuum_opt': tab3[cont], 'continuum_opt_gap_pct': 100*(tab3[cont]/R['J'][i] - 1),
                          'basins_all_starts': bs3[:6], 'n_ends': len(bs3)}
        g2 = greedy_ls(3.2, 0.0, tab3.__getitem__, 'ratio'); out['shell3d']['search_ratio'] = g2; out['shell3d']['gap_ratio_pct'] = 100*(g2['J']/R['J'][i] - 1)
        print('3D', out['shell3d']['opt'], out['shell3d']['J_opt'], g['design'], g['J'], out['shell3d']['gap_pct'], [(b[0], b[2]) for b in bs3[:4]])
    json.dump(out, open(HERE / 'costcap.json', 'w'), indent=1)
    print('done', round(time.time()-t0), 's')
