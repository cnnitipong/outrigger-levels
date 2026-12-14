"""Two claims added in revision, computed with an independent discretised continuum model of B72.
(1) With rigid outriggers on a core whose EI is n times larger below 0.3H (columns uniform), how many of the
    1891 pairs of B72 levels interact positively.
(2) At beta = 0.15, with the lowest outrigger fixed, by how much the upper outriggers change the core base moment,
    as a share of the free-cantilever base moment (pairs, uniform load).
Output: review_claims.json"""
import json, pathlib, itertools
import numpy as np
H, EI0, EAc, d, w = 252.0, 3.6e13, 1.2e11, 30.0, 30e3
z = np.linspace(0, H, 252*40 + 1)                     # height above base
lv = np.array([3.5*s for s in range(10, 72)])          # candidate heights, storeys 10..71
Mext = w*(H - z)**2/2


def cumint(f):
    return np.concatenate([[0.0], np.cumsum((f[1:] + f[:-1])/2*np.diff(z))])


def terms(EI):
    G = cumint(1/EI + 2/(d**2*EAc)); m = cumint((H - z)/EI); r = cumint(Mext/EI)
    at = lambda f: np.interp(lv, z, f)
    return at(G), at(m), at(r), G[-1]


def delta(idx, g, m, r, S=0.0):
    idx = list(idx); A = g[np.minimum.outer(idx, idx)] + S*np.eye(len(idx)) if False else None
    gg = np.minimum.outer(g[idx], g[idx]) + S*np.eye(len(idx))
    M = np.linalg.solve(gg, r[idx]); return float(m[idx] @ M), M


out = {}
for n in (1, 2, 5, 10, 30):
    EI = np.where(z < 0.3*H, n*EI0, EI0); g, m, r, GH = terms(EI)
    single = [delta([i], g, m, r)[0] for i in range(len(lv))]
    pos = 0; mx = -np.inf
    for i, j in itertools.combinations(range(len(lv)), 2):
        gam = delta([i, j], g, m, r)[0] - single[i] - single[j]
        pos += gam > 1e-12*abs(single[i]); mx = max(mx, gam)
    u0 = float(cumint(cumint(Mext/EI))[-1]) if False else None
    out[f'step_x{n}'] = {'positive_pairs': int(pos), 'max_gamma': float(mx)}
    print('core x', n, 'below 0.3H: positive pairs', pos, flush=True)
# base moment at beta = 0.15, uniform core
g, m, r, GH = terms(np.full_like(z, EI0)); S = 0.15*GH; M0 = Mext[0]
worst = 0.0; worst_rng = 0.0
for i in range(len(lv)):
    alone = delta([i], g, m, r, S)[1].sum()
    vals = [delta([i, j], g, m, r, S)[1].sum() for j in range(i+1, len(lv))]
    if vals:
        worst = max(worst, max(abs(v - alone) for v in vals)/M0); worst_rng = max(worst_rng, (max(vals) - min(vals))/M0)
out['beta015_pair_vs_lowest_alone_pct'] = 100*worst; out['beta015_range_over_upper_level_pct'] = 100*worst_rng
print('beta 0.15, % of free base moment: pair vs lowest alone, max', 100*worst, '; range over the upper level, max', 100*worst_rng)
json.dump(out, open(pathlib.Path(__file__).with_name('review_claims.json'), 'w'), indent=1)
