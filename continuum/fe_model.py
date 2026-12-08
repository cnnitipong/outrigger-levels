"""Independent discrete-element (finite-element) model of the B72 core-outrigger system.
Core: two-node Euler-Bernoulli beam elements (v, theta per node), one or more per storey.
Columns: two continuous chains of two-node axial rod elements at +-d/2 (u per node).
Outrigger: rigid arm enforced by a quadratic penalty tying column axial displacement to the
core rotation (u+ = -(d/2) theta, u- = +(d/2) theta); flexible arm inserts a rotational spring
of stiffness 1/S_o in series (extra arm-rotation DOF).
Loads: uniform w or triangular (zero at base, w_top at roof), consistent or lumped nodal loads.
Returns top drift, restraining moments (from column-force jumps), core moment diagram, column forces.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'continuum'))
import numpy as np
from model import H, EI, EAc, d, w_uni, w_top, NST, HST, X_CAND, Z_CAND, CLASS_MULT, So_of, S


def build_and_solve(levels_z, So_list=None, load='uniform', epn=1, kappa_factor=1e6, lumped=False):
    """levels_z: outrigger heights above base (m). So_list: rotational flexibilities (None -> rigid).
    epn: elements per storey. Returns dict."""
    ne = NST*epn
    h = HST/epn
    nn = ne + 1
    z = np.arange(nn)*h
    # DOF numbering: core v_j -> 2j, theta_j -> 2j+1 ; col+ u_j -> 2nn + j ; col- u_j -> 3nn + j ; arm DOFs appended
    nc = 2*nn
    nout = len(levels_z)
    flexible = So_list is not None
    ndof = 4*nn + (nout if flexible else 0)
    K = np.zeros((ndof, ndof))
    F = np.zeros(ndof)
    # beam elements
    L = h
    kb = EI/L**3*np.array([[12, 6*L, -12, 6*L], [6*L, 4*L*L, -6*L, 2*L*L], [-12, -6*L, 12, -6*L], [6*L, 2*L*L, -6*L, 4*L*L]])
    def q_at(zz):
        return w_uni if load == 'uniform' else w_top*zz/H
    for e in range(ne):
        dofs = [2*e, 2*e+1, 2*e+2, 2*e+3]
        K[np.ix_(dofs, dofs)] += kb
        q1, q2 = q_at(z[e]), q_at(z[e+1])
        if lumped:
            fe = np.array([(q1+q2)/2*L/2, 0, (q1+q2)/2*L/2, 0])
        else:
            fe = L/60*np.array([21*q1+9*q2, L*(3*q1+2*q2), 9*q1+21*q2, -L*(2*q1+3*q2)])
        F[dofs] += fe
    # rod chains
    kr = EAc/L*np.array([[1, -1], [-1, 1]])
    for chain in (2*nn, 3*nn):
        for e in range(ne):
            dofs = [chain+e, chain+e+1]
            K[np.ix_(dofs, dofs)] += kr
    # outriggers
    kappa = kappa_factor*EAc/L
    for oi, zo in enumerate(levels_z):
        j = int(round(zo/h))
        th = 2*j+1
        if flexible:
            phi = 4*nn + oi
            ks = 1.0/So_list[oi]
            K[th, th] += ks; K[phi, phi] += ks; K[th, phi] -= ks; K[phi, th] -= ks
            rot = phi
        else:
            rot = th
        up, um = 2*nn+j, 3*nn+j
        # penalty (u+ + (d/2) rot)^2 and (u- - (d/2) rot)^2
        for (uu, sgn) in ((up, +1), (um, -1)):
            c = np.zeros(ndof); c[uu] = 1.0; c[rot] = sgn*d/2
            K += kappa*np.outer(c, c)
    # boundary conditions: core v0, theta0, u0 of both chains
    fixed = [0, 1, 2*nn, 3*nn]
    free = np.array([i for i in range(ndof) if i not in fixed])
    U = np.zeros(ndof)
    U[free] = np.linalg.solve(K[np.ix_(free, free)], F[free])
    v = U[0:nc:2]; theta = U[1:nc:2]
    u_p = U[2*nn:3*nn]; u_m = U[3*nn:4*nn]
    N_p = EAc/L*np.diff(u_p); N_m = EAc/L*np.diff(u_m)      # element axial forces (tension +)
    # restraining moments from column-force jumps at outrigger nodes
    M = []
    for zo in levels_z:
        j = int(round(zo/h))
        dN = N_p[j-1] - N_p[j] if j < ne else N_p[j-1]
        M.append(abs(dN)*d)
    # core element-end moments: internal moment at element start/end from k u - f (consistent loads)
    Mstart = np.zeros(ne); Mend = np.zeros(ne)
    for e in range(ne):
        dofs = [2*e, 2*e+1, 2*e+2, 2*e+3]
        q1, q2 = q_at(z[e]), q_at(z[e+1])
        fe = L/60*np.array([21*q1+9*q2, L*(3*q1+2*q2), 9*q1+21*q2, -L*(2*q1+3*q2)])
        end = kb @ U[dofs] - fe
        Mstart[e] = -end[1]; Mend[e] = end[3]
    return dict(z=z, v=v, theta=theta, u_p=u_p, u_m=u_m, N_p=N_p, N_m=N_m, M=np.array(M), Mstart=Mstart, Mend=Mend,
                top=v[-1], ndof=ndof, nfree=len(free), ne=ne)


def fe_J(idx, omega=0.15, load='uniform', classes=None, **kw):
    zs = Z_CAND[list(idx)]
    So_list = None if omega == 0 else np.array([So_of(omega, CLASS_MULT[c] if classes is not None else 1.0) for c in (classes if classes is not None else [0]*len(idx))])
    r = build_and_solve(zs, So_list, load, **kw)
    r0 = build_and_solve([], None, load, **kw)
    return r['top']/r0['top'], r, r0


if __name__ == '__main__':
    from model import J, solve
    r0 = build_and_solve([], None)
    print('bare FE top', r0['top'], 'continuum', solve([], 0)[2], 'ndof', r0['ndof'], r0['nfree'])
    print('base moment FE', r0['Mstart'][0]/1e6, 'expected', w_uni*H**2/2/1e6)
    for idx, om, cl in [([21, 48], 0.0, None), ([18, 40], 0.15, None), ([18, 40], 0.15, [1, 1]), ([28], 0.15, [2]), ([16, 37, 55], 0.0, None)]:
        Jfe, r, _ = fe_J(idx, om, 'uniform', cl)
        Jc = J(idx, om, 'uniform', cl)
        D, M, D0 = solve(X_CAND[idx], om, 'uniform', None if cl is None else np.array([So_of(om, CLASS_MULT[c]) for c in cl]))
        print(idx, om, cl, 'J_FE %.8f J_cont %.8f rel %.2e' % (Jfe, Jc, abs(Jfe/Jc-1)), 'M_FE', r['M']/1e6, 'M_cont', M/1e6)
    # 48-comparison random check
    rng = np.random.default_rng(3)
    worst = 0
    for load in ('uniform', 'triangular'):
        for om in (0.0, 0.15):
            for k in (1, 2, 3, 4):
                for _ in range(3):
                    idx = sorted(rng.choice(62, k, replace=False).tolist())
                    Jfe = fe_J(idx, om, load)[0]; Jc = J(idx, om, load)
                    worst = max(worst, abs(Jfe/Jc-1))
    print('worst relative deviation over 48 random comparisons', worst)
    # penalty sensitivity and lumped convergence
    for kf in (1e4, 1e5, 1e6, 1e7):
        print('kappa', kf, fe_J([21, 48], 0.0, kappa_factor=kf)[0])
    for epn in (1, 2, 4, 8):
        print('epn', epn, 'lumped', fe_J([21, 48], 0.0, epn=epn, lumped=True)[0], 'consistent', fe_J([21, 48], 0.0, epn=epn)[0])
