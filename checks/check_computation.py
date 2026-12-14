"""Computational performance of the exact dynamic program on B72 (continuum model), for the Computers & Structures
version.  Writes computation.json.

A. N = 62 (the paper's candidate set), uniform load, k = 2..6, rigid (beta = 0) and flexible (beta = 0.15):
   - wall-clock time of the vectorised dynamic program and of exhaustive enumeration (batched linear solves);
   - a genetic algorithm of the kind used in the prior work (Table 1) and a multi-start gradient search on
     continuous heights rounded to the nearest level, each over 50 independent runs:
     share of runs that return the optimum, median and worst gap, evaluations per run.
   Reference optimum: enumeration where it was run; otherwise the best of the dynamic program (rigid: exact),
   one-swap search and every heuristic run (flexible, stated as best known).
B. Scaling: rigid dynamic program on refined candidate grids, N = 62 to 3968, k = 6.
Run: python check_computation.py   (about 5 min on one core)"""
import sys, json, time, pathlib
from math import comb
import numpy as np
from scipy.optimize import minimize
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'continuum'))
import model as M

RNG_SEEDS = range(50)
KS = (2, 3, 4, 5, 6)
BETAS = (0.0, 0.15)
OUT = {}


# ---------------- generic uniform-core functions on any set of depths x (from the top)
def terms(x):
    b, m, D0 = M.load_terms(x, 'uniform'); return b, m, D0


def J_x(sets_x, beta):
    """drift ratio for a (B, k) array of depths"""
    X = np.asarray(sets_x, float); b, m, D0 = terms(X)
    A = M.S*(M.H - np.maximum(X[:, :, None], X[:, None, :])) + M.So_of(beta)*np.eye(X.shape[1])[None]
    Mo = np.linalg.solve(A, b[..., None])[..., 0]
    return 1.0 - (Mo*m).sum(1)/D0


def dp_rigid_x(x, k):
    """vectorised O(N^2 k) chain dynamic program; x = candidate depths.  Returns (J, indices into x)."""
    order = np.argsort(-np.asarray(x))               # ascending height = descending depth
    xs = np.asarray(x, float)[order]; a = M.H - xs
    b, m, D0 = terms(xs); t = M.S*a
    with np.errstate(divide='ignore', invalid='ignore'):
        W = (m[None, :] - m[:, None])*(b[None, :] - b[:, None])/(t[None, :] - t[:, None])
    W[np.tril_indices(len(xs))] = -np.inf
    D = m*b/t; P = []
    for p in range(2, k+1):
        V = D[:, None] + W; arg = V.argmax(0); D = V[arg, np.arange(len(xs))]; P.append(arg)
    j = int(np.argmax(D)); sel = [j]
    for arg in reversed(P):
        j = int(arg[j]); sel.append(j)
    return 1.0 - D.max()/D0, sorted(int(order[s]) for s in sel)


def enumerate_best(k, beta, chunk=400_000):
    from itertools import combinations, islice
    it = combinations(range(M.N), k); best = (2.0, None); n = 0
    while True:
        blk = np.array(list(islice(it, chunk)))
        if blk.size == 0: break
        v = J_x(M.X_CAND[blk], beta); i = int(np.argmin(v)); n += len(blk)
        if v[i] < best[0]: best = (float(v[i]), sorted(map(int, blk[i])))
    return best, n


def fJ(sel, beta):
    return float(J_x(M.X_CAND[np.array([sorted(sel)])], beta)[0])


def swap(sel, beta):
    sel = sorted(sel); cur = fJ(sel, beta); ne = 0; imp = True
    while imp:
        imp = False
        for q in range(len(sel)):
            cands = [s for s in range(M.N) if s not in sel]
            sets = np.array([sorted(sel[:q] + [s] + sel[q+1:]) for s in cands]); v = J_x(M.X_CAND[sets], beta); ne += len(cands)
            b = int(np.argmin(v))
            if v[b] < cur - 1e-14: sel, cur, imp = list(sets[b]), float(v[b]), True
    return cur, sorted(map(int, sel)), ne


# ---------------- genetic algorithm (integer, as in the cited GA studies)
def ga(k, beta, seed, pop=40, gens=100, pm=0.3):
    rng = np.random.default_rng(seed); N = M.N
    def repair(c):
        c = sorted(set(int(min(max(s, 0), N-1)) for s in c))
        while len(c) < k:
            s = int(rng.integers(N))
            if s not in c: c.append(s)
        return sorted(c)
    P = [repair(rng.choice(N, k, replace=False)) for _ in range(pop)]
    f = J_x(M.X_CAND[np.array(P)], beta); ne = pop
    for g in range(gens):
        el = np.argsort(f)[:2]; Q = [P[i] for i in el]
        while len(Q) < pop:
            i1, i2 = rng.integers(pop, size=2); p1 = P[i1] if f[i1] < f[i2] else P[i2]
            i1, i2 = rng.integers(pop, size=2); p2 = P[i1] if f[i1] < f[i2] else P[i2]
            pool = sorted(set(p1) | set(p2)); c = list(rng.choice(pool, k, replace=False))
            for q in range(k):
                if rng.random() < pm:
                    c[q] = int(rng.integers(N)) if rng.random() < 0.3 else c[q] + int(rng.integers(-3, 4))
            Q.append(repair(c))
        P = Q; f = J_x(M.X_CAND[np.array(P)], beta); ne += pop
    i = int(np.argmin(f)); return float(f[i]), sorted(P[i]), ne


# ---------------- multi-start gradient search on continuous heights, rounded to the nearest level
def grad(k, beta, seed):
    rng = np.random.default_rng(1000 + seed); lo, hi = M.X_CAND.min(), M.X_CAND.max(); ne = [0]
    def obj(x):
        ne[0] += 1; return float(J_x(np.sort(x)[None], beta)[0])
    x0 = np.sort(rng.uniform(lo, hi, k)); r = minimize(obj, x0, method='L-BFGS-B', bounds=[(lo, hi)]*k)
    sel = []
    for x in np.sort(r.x):
        order = np.argsort(np.abs(M.X_CAND - x))
        sel.append(int(next(s for s in order if s not in sel)))
    return fJ(sel, beta), sorted(sel), ne[0] + 1


if __name__ == '__main__':
    t00 = time.time()
    # check the vectorised dynamic program against the shipped one
    for k in (2, 3, 4):
        assert abs(dp_rigid_x(M.X_CAND, k)[0] - M.dp_rigid(k)[0]) < 1e-12
    A = {}
    for beta in BETAS:
        for k in KS:
            row = {}
            t = time.perf_counter();
            for _ in range(20): Jdp, sdp = dp_rigid_x(M.X_CAND, k)
            row['dp_ms'] = 1e3*(time.perf_counter() - t)/20
            Jdp_b = fJ(sdp, beta)
            Jsw, ssw, nsw = swap(sdp, beta); row['dp_swap'] = [Jsw, nsw]
            row['n_sets'] = comb(M.N, k)
            if k <= 5:
                t = time.perf_counter(); (Je, se), n = enumerate_best(k, beta); row['enum_s'] = time.perf_counter() - t
                row['enum'] = [Je, se]; ref, how = Je, 'enumeration'
            else:
                row['enum_s_est'] = A[f'{beta}_5']['enum_s']*comb(M.N, 6)/comb(M.N, 5); ref, how = None, 'best known'
            G = [ga(k, beta, s) for s in RNG_SEEDS]; D = [grad(k, beta, s) for s in RNG_SEEDS]
            if ref is None:
                ref = min([Jdp_b, Jsw] + [g[0] for g in G] + [d[0] for d in D])
            gap = lambda v: 100*(v/ref - 1)
            row['reference'] = [ref, how]
            row['dp'] = [Jdp_b, gap(Jdp_b), sdp]; row['dp_swap_gap'] = gap(Jsw)
            for name, R in (('ga', G), ('grad', D)):
                g_ = np.array([gap(r[0]) for r in R])
                row[name] = {'hit_share': float((g_ < 1e-7).mean()), 'median_gap': float(np.median(g_)), 'max_gap': float(g_.max()),
                             'evals_per_run': float(np.mean([r[2] for r in R]))}
            A[f'{beta}_{k}'] = row
            print(f'beta {beta} k {k}: dp {row["dp_ms"]:.2f} ms gap {row["dp"][1]:.3f}% | swap gap {row["dp_swap_gap"]:.4f}% ({nsw} ev) | '
                  f'enum {row.get("enum_s", row.get("enum_s_est")):.2f} s | GA hit {row["ga"]["hit_share"]:.2f} med {row["ga"]["median_gap"]:.3f} max {row["ga"]["max_gap"]:.3f} | '
                  f'grad hit {row["grad"]["hit_share"]:.2f} med {row["grad"]["median_gap"]:.3f} max {row["grad"]["max_gap"]:.3f} | {round(time.time()-t00)} s', flush=True)
    OUT['n62'] = A
    # B. scaling of the dynamic program, k = 6, on refined grids over the same height range
    B = []
    for r in (1, 2, 4, 8, 16, 32, 64):
        x = np.linspace(M.X_CAND.min(), M.X_CAND.max(), 62*r - (r - 1))
        reps = max(1, int(20/r)); t = time.perf_counter()
        for _ in range(reps): Jr, s = dp_rigid_x(x, 6)
        B.append({'N': len(x), 'k': 6, 'seconds': (time.perf_counter() - t)/reps, 'J': Jr, 'n_sets': float(comb(len(x), 6))})
        print('scaling', B[-1], flush=True)
    OUT['scaling'] = B
    OUT['seconds_total'] = time.time() - t00
    json.dump(OUT, open(HERE / 'computation.json', 'w'), indent=1, default=float)
    print('done', round(time.time() - t00), 's')
