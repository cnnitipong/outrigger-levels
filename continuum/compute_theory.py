"""Continuum results used in the paper: rigid-DP gap against beta, pairwise interactions, pair landscape and
sequential trap, single-outrigger sweeps.  Writes data/theory_paper1.json."""
import sys, json, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'continuum'))
import numpy as np
from itertools import combinations
from model import *

out = {}
rng = np.random.default_rng(0)

# ---------- 2. DP-rigid gap vs beta (full n=62), k=3,4 ----------
dpgap = {}
for beta in [0, 0.001, 0.003, 0.01, 0.03, 0.05, 0.1, 0.15, 0.3, 0.4, 1, 3]:
    row = {}
    for k in (2, 3, 4):
        Jopt, sopt = enumerate_best(k, beta, 'uniform')
        _, sdp = dp_rigid(k, 'uniform')
        Jdp = J(sdp, beta, 'uniform')
        row[str(k)] = {'gap_pct': float((Jdp/Jopt-1)*100), 'opt': [int(v) for v in sopt], 'dp': sdp}
    dpgap[str(beta)] = row
    print('beta', beta, {k: round(v['gap_pct'], 4) for k, v in row.items()})
out['dpgap'] = dpgap

# ---------- 3. interaction matrix (mid, uniform) ----------
omega = 0.15
r = np.array([1 - J([i], omega) for i in range(N)])
pairs = np.array(list(combinations(range(N), 2)))
Jp = J_batch(pairs, omega)
phi_m = np.zeros((N, N))
for (i, j), v in zip(pairs, Jp):
    phi_m[i, j] = phi_m[j, i] = (1 - v) - r[i] - r[j]
out['r'] = r.tolist(); out['phi'] = phi_m.tolist()
sep = np.abs(pairs[:, 0]-pairs[:, 1])
absphi = np.abs(phi_m[pairs[:, 0], pairs[:, 1]])
from scipy.stats import spearmanr
rho_s, p_s = spearmanr(sep, absphi)
out['phi_stats'] = {'all_negative': bool((phi_m[pairs[:, 0], pairs[:, 1]] < 0).all()), 'spearman': float(rho_s), 'p': float(p_s),
                    'sep': sep.tolist(), 'absphi': absphi.tolist()}
# ---------- 4. pair landscape (rigid, uniform) and greedy trap ----------
land = np.full((N, N), np.nan)
Jp0 = J_batch(pairs, 0.0)
for (i, j), v in zip(pairs, Jp0):
    land[i, j] = land[j, i] = v
single0 = np.array([J([i], 0.0) for i in range(N)])
g1 = int(np.argmin(single0)); g2 = int(np.nanargmin(land[g1]))
Jopt2, s2 = enumerate_best(2, 0.0)
out['landscape'] = {'J': land.tolist(), 'greedy': [g1, g2], 'greedyJ': float(land[g1, g2]), 'opt': [int(v) for v in s2], 'optJ': Jopt2,
                    'gap_pct': float((land[g1, g2]/Jopt2-1)*100)}
print('greedy trap', out['landscape']['greedy'], out['landscape']['opt'], out['landscape']['gap_pct'])
# greedy trap vs beta
gt = {}
for beta in [0, 0.05, 0.15, 0.4, 1.0]:
    sing = np.array([J([i], beta) for i in range(N)]); a = int(np.argmin(sing))
    bb = min([j for j in range(N) if j != a], key=lambda j: J([a, j], beta))
    Jo, so = enumerate_best(2, beta)
    gt[str(beta)] = {'greedy': [a, bb], 'gap_pct': float((J([a, bb], beta)/Jo-1)*100), 'opt': [int(v) for v in so]}
out['greedy_trap_vs_beta'] = gt
print(gt)

# ---------- 5. single sweeps ----------
us = np.linspace(0.02, 0.98, 200)
sw = {}
for name, om in OMEGA.items():
    sw[name] = [float(solve([u*H], om)[0]/solve([], om)[2]) for u in us]
out['single_sweep'] = {'u': us.tolist(), 'J': sw}
# single optimum vs beta (continuous)
bl = np.logspace(-3, 2, 40)
uopt = []
for om in bl:
    vals = [solve([u*H], om)[0] for u in us]
    uopt.append(float(us[int(np.argmin(vals))]))
out['uopt_vs_beta'] = {'beta': bl.tolist(), 'u': uopt}

json.dump(out, open(ROOT / 'data' / 'theory_paper1.json', 'w'))
print('done')
