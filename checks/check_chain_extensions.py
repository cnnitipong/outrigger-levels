import sys, time, heapq
import numpy as np
from itertools import combinations
import pathlib; ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'continuum'))
import model as M
rng = np.random.default_rng(0)

# ---------- Test 1: base-moment reduction (sum of M) in rigid limit depends only on lowest outrigger
print('== base moment: sum(M) vs r_low/t_low (rigid) ==')
err = 0
for _ in range(2000):
    k = rng.integers(1, 6); idx = sorted(rng.choice(M.N, k, replace=False))
    for load in ('uniform', 'triangular'):
        D, Mv, D0 = M.solve(M.X_CAND[idx], 0.0, load)
        low = max(idx)  # index from top; largest index = lowest
        b, m, _ = M.load_terms(M.X_CAND[[low]], load)
        pred = b[0]/(M.S*M.Z_CAND[low])
        err = max(err, abs(Mv.sum()/pred - 1))
print('max rel err', err)

# general linear functional chain identity: c^T A^-1 r = sum (c_p-c_{p-1})(r_p-r_{p-1})/(t_p-t_{p-1})
err = 0
for _ in range(2000):
    k = rng.integers(1, 6); idx = sorted(rng.choice(M.N, k, replace=False), reverse=True)  # ascending height
    xs = M.X_CAND[idx]; b, m, _ = M.load_terms(xs, 'uniform'); t = M.S*M.Z_CAND[idx]
    c = rng.normal(size=k)
    A = M.S*(M.H - np.maximum.outer(xs, xs))
    lhs = c @ np.linalg.solve(A, b)
    cc = np.r_[0, c]; rr = np.r_[0, b]; tt = np.r_[0, t]
    rhs = (np.diff(cc)*np.diff(rr)/np.diff(tt)).sum()
    err = max(err, abs(lhs/rhs - 1))
print('general functional chain identity max rel err', err)

# ---------- Test 2: flexible-outrigger label DP
def flex_dp(k, omega, load, L=1, msep=1):
    sites = np.arange(M.N)[::-1]            # ascending height
    b, m, D0 = M.load_terms(M.X_CAND[sites], load); t = M.S*M.Z_CAND[sites]
    So = M.So_of(omega); n = len(sites)
    y = m/So; z = b/So; add = m*b/So
    # label: (score_if_terminated, base_val, dpart, yh, zh, path)
    lab = [[[] for _ in range(n)] for _ in range(k+1)]
    for j in range(n):
        dp_ = 1/t[j] + 1/So
        base = add[j]
        lab[1][j] = [(base - y[j]*z[j]/dp_, base, dp_, y[j], z[j], (j,))]
    for p in range(2, k+1):
        for j in range(n):
            cands = []
            for i in range(j):
                if abs(int(sites[j])-int(sites[i])) < msep: continue
                g = 1/(t[j]-t[i])
                for (_, base, dpi, yh, zh, path) in lab[p-1][i]:
                    di = dpi + g
                    nb = base - yh*zh/di + add[j]
                    dj = g + 1/So - g*g/di
                    yj = y[j] + g*yh/di; zj = z[j] + g*zh/di
                    cands.append((nb - yj*zj/dj, nb, dj, yj, zj, path+(j,)))
            lab[p][j] = heapq.nlargest(L, cands, key=lambda c: c[0])
    best = max((l for j in range(n) for l in lab[k][j]), key=lambda c: c[0])
    return 1 - best[0]/D0, sorted(int(sites[q]) for q in best[5])

print('== flexible label DP vs enumeration (gap %) ==')
for load in ('uniform', 'triangular'):
    for om in (0.01, 0.05, 0.15, 0.40, 1.0):
        row = []
        for k in (2, 3, 4):
            Jopt, sopt = M.enumerate_best(k, om, load)
            Jr, sr = M.dp_rigid(k, load); Jr_true = M.J(sr, om, load)
            out = [f'rigidDP {100*(Jr_true/Jopt-1):.3f}']
            for L in (1, 4, 16):
                Jf, sf = flex_dp(k, om, load, L)
                chk = M.J(sf, om, load)
                assert abs(chk-Jf) < 1e-9, (chk, Jf)
                out.append(f'L{L} {100*(Jf/Jopt-1):.4f}')
            row.append(f'k={k}: ' + ' '.join(out))
        print(load[:3], om, ' | '.join(row))
t0=time.time(); flex_dp(4, 0.15, 'uniform', 4); print('time L=4 k=4', time.time()-t0)
# with separation + k=5 spot check against rigid
for ms in (4,):
    for om in (0.05, 0.15):
        Jopt, sopt = M.enumerate_best(3, om, 'uniform', msep=ms)
        print('msep', ms, om, [round(100*(flex_dp(3, om, 'uniform', L, ms)[0]/Jopt-1), 4) for L in (1,4,16)])
