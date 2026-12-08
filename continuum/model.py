"""Continuum core-outrigger compatibility model (Smith & Coull) for the B72 benchmark,
plus the analytical chain/Moebius machinery of the theory paper.
Positions x measured from the TOP (x=0 roof, x=H base).
"""
import numpy as np
from itertools import combinations

# ---------------- B72 parameters ----------------
H = 252.0
EI = 3.6e13
EAc = 1.2e11
d = 30.0
w_uni = 30e3          # N/m
w_top = 60e3          # triangular peak at top
S = 1.0/EI + 2.0/(d**2*EAc)
NST = 72
HST = 3.5
CAND_STOREYS = 71 - np.arange(62)        # index i (from top) <-> storey top 71-i ; n=62
X_CAND = H - CAND_STOREYS*HST            # depth from top = 3.5*(i+1)
Z_CAND = CAND_STOREYS*HST                # height above base
N = len(X_CAND)
OMEGA = {'rigid': 0.0, 'low': 0.05, 'mid': 0.15, 'high': 0.40}
CLASS_MULT = np.array([0.5, 1.0, 1.8])   # light/std/heavy multiplier on (EI)_o
CLASS_COST = np.array([1.0, 1.6, 2.4])
FORBID_IDX = np.arange(20, 28)           # storeys 44-51
MSEP = 4


def So_of(omega, mult=1.0):
    return omega*S*H/mult


def load_terms(x, load='uniform'):
    """b_i = int_{x}^{H} Mext/EI, and Delta0, m_i = (H^2-x^2)/(2EI) for uniform;
    general formulas for triangular w(x)=w_top(1-x/H)."""
    x = np.asarray(x, float)
    if load == 'uniform':
        w = w_uni
        b = w*(H**3 - x**3)/(6*EI)
        m = (H**2 - x**2)/(2*EI)
        D0 = w*H**4/(8*EI)
    else:
        wt = w_top
        # Mext(x) = wt*(x^2/2 - x^3/(6H));  int_x^H Mext = wt*[ (H^3-x^3)/6 - (H^4-x^4)/(24H) ]
        b = wt*((H**3 - x**3)/6.0 - (H**4 - x**4)/(24.0*H))/EI
        m = (H**2 - x**2)/(2*EI)     # unit moment removed at x reduces top drift by int_0^x s ds/EI ... careful
        # top drift contribution of restraining moment M at depth x: M * int_0^x (x - s)... use standard: Delta = Delta0 - sum M_i (H^2 - x_i^2)/(2EI)
        D0 = wt*(H**4/8.0 - H**4/30.0)/EI   # int_0^H Mext x dx /EI = wt*(H^4/8 - H^4/30)/EI
    return b, m, D0


def solve(xs, omega=0.15, load='uniform', So_list=None):
    """Return (Delta, M, Delta0) for outriggers at depths xs (any order)."""
    xs = np.asarray(xs, float)
    k = len(xs)
    b, m, D0 = load_terms(xs, load)
    if k == 0:
        return D0, np.zeros(0), D0
    if So_list is None:
        So_list = np.full(k, So_of(omega))
    A = S*(H - np.maximum.outer(xs, xs)) + np.diag(So_list)
    M = np.linalg.solve(A, b)
    D = D0 - np.dot(M, m)
    return D, M, D0


def J(idx, omega=0.15, load='uniform', classes=None):
    idx = list(idx)
    if classes is None:
        So_list = None
    else:
        So_list = np.array([So_of(omega, CLASS_MULT[c]) for c in classes])
    D, M, D0 = solve(X_CAND[idx], omega, load, So_list)
    return D/D0


def Mext_profile(load='uniform'):
    z = np.linspace(0, H, 400)   # height above base
    x = H - z
    if load == 'uniform':
        return z, w_uni*x**2/2
    return z, w_top*(x**2/2 - x**3/(6*H))


def deflection_profile(idx, omega=0.15, load='uniform', classes=None, npts=400):
    """Exact lateral deflection y(z) (z above base) by closed-form double integration of the
    core curvature M_core(z)/EI, with M_core = M_ext - sum_i M_i [z < z_i]."""
    idx = list(idx)
    xs = X_CAND[idx]
    zo = H - xs
    So_list = None if classes is None else np.array([So_of(omega, CLASS_MULT[c]) for c in classes])
    D, M, D0 = solve(xs, omega, load, So_list)
    z = np.linspace(0, H, npts)
    x = H - z
    if load == 'uniform':
        Mext = w_uni*x**2/2
        yext = w_uni*(H**3*z/6 - (H**4 - x**4)/24)/EI
    else:
        Mext = w_top*(x**2/2 - x**3/(6*H))
        yext = w_top*(H**3*z/6 - (H**4 - x**4)/24 - H**3*z/24 + (H**5 - x**5)/(120*H))/EI
    Mcore = Mext.copy()
    y = yext.copy()
    for zi, Mi in zip(zo, M):
        Mcore[z < zi] -= Mi
        y -= Mi*np.where(z <= zi, z**2/2, zi*z - zi**2/2)/EI
    return z, y, Mcore, M, D, D0


# ---------------- analytical chain machinery (theory paper) ----------------
def chain_terms(idx, omega, load='uniform'):
    """t_p = G(a_p) = S*a (uniform core), a = height above base; m,r vectors as in the paper."""
    xs = X_CAND[list(idx)]
    a = H - xs
    b, m, D0 = load_terms(xs, load)
    t = S*a
    return t, m, b


def phi(i, j, load='uniform'):
    """consecutive-pair gain phi(i,j) for i below j (a_i < a_j); site index -1 = base."""
    def mr(s):
        if s < 0:
            return 0.0, 0.0, 0.0
        b, m, _ = load_terms(X_CAND[[s]], load)
        return S*(H - X_CAND[s]), m[0], b[0]
    ti, mi, ri = mr(i)
    tj, mj, rj = mr(j)
    return (mj - mi)*(rj - ri)/(tj - ti)


def dp_rigid(k, load='uniform', msep=1, allowed=None):
    """Exact O(N^2 k) DP for rigid outriggers (Theorem: chain identity). Returns (best drift ratio, index set)."""
    sites = np.arange(N) if allowed is None else np.asarray(allowed)
    order = np.argsort(Z_CAND[sites])          # ascending height above base
    sites = sites[order]
    n = len(sites)
    b, m, D0 = load_terms(X_CAND[sites], load)
    t = S*Z_CAND[sites]
    def arc(i, j):
        if i < 0:
            return m[j]*b[j]/t[j]
        return (m[j]-m[i])*(b[j]-b[i])/(t[j]-t[i])
    NEG = -1e300
    D = np.full((k+1, n), NEG)
    P = np.full((k+1, n), -1, int)
    for j in range(n):
        D[1, j] = arc(-1, j)
    for p in range(2, k+1):
        for j in range(n):
            best, bi = NEG, -1
            for i in range(j):
                if abs(sites[j]-sites[i]) >= msep and D[p-1, i] > NEG:
                    v = D[p-1, i] + arc(i, j)
                    if v > best:
                        best, bi = v, i
            D[p, j], P[p, j] = best, bi
    j = int(np.argmax(D[k]))
    gain = D[k, j]
    sel = []
    p = k
    while p >= 1:
        sel.append(int(sites[j])); j = P[p, j]; p -= 1
    return 1.0 - gain/D0, sorted(sel)


def J_batch(sets, omega=0.0, load='uniform'):
    """Vectorised drift ratio for an array of index sets (B,k)."""
    sets = np.asarray(sets)
    xs = X_CAND[sets]
    b, m, D0 = load_terms(xs, load)
    A = S*(H - np.maximum(xs[:, :, None], xs[:, None, :])) + So_of(omega)*np.eye(sets.shape[1])[None]
    M = np.linalg.solve(A, b[..., None])[..., 0]
    return 1.0 - (M*m).sum(1)/D0


def enumerate_best(k, omega=0.0, load='uniform', allowed=None, msep=1):
    sites = np.arange(N) if allowed is None else np.asarray(allowed)
    best, bset = 2.0, None
    combs = [c for c in combinations(sites, k) if not (msep > 1 and any(c[i+1]-c[i] < msep for i in range(k-1)))]
    vals = J_batch(np.array(combs), omega, load)
    i = int(np.argmin(vals))
    return float(vals[i]), combs[i]


if __name__ == '__main__':
    # validation
    D0 = solve([], 0)[2]
    print('Delta0 uniform', D0)
    # continuous single-outrigger optimum, rigid
    us = np.linspace(0.2, 0.7, 5001)
    vals = [solve([u*H], 0.0)[0] for u in us]
    print('single opt x/H', us[int(np.argmin(vals))])
    # pair on grid
    print('pair enum rigid', enumerate_best(2, 0.0))
    b2, s2 = enumerate_best(2, 0.0)
    print(' positions x/H', X_CAND[list(s2)]/H, 'Delta', b2*D0)
    # greedy
    single = [J([i], 0.0) for i in range(N)]
    g1 = int(np.argmin(single))
    g2 = min([j for j in range(N) if j != g1], key=lambda j: J([g1, j], 0.0))
    print('greedy pair', X_CAND[[g1, g2]]/H, J([g1, g2], 0.0)*D0, 'gap %', (J([g1, g2], 0.0)/b2-1)*100)
    # mid stiffness
    b1m = min(range(N), key=lambda i: J([i], 0.15))
    print('mid single', b1m, J([b1m], 0.15), solve(X_CAND[[b1m]], 0.15)[1]/1e6)
    b2m, s2m = enumerate_best(2, 0.15)
    print('mid pair', s2m, b2m, solve(X_CAND[list(s2m)], 0.15)[1]/1e6)
    print('DP rigid k=2', dp_rigid(2), 'k=3', dp_rigid(3), enumerate_best(3, 0.0))
