"""General compatibility model for a vertically tapered core and columns (kernel G), with the
rigid-limit chain / dynamic program, used for the Jin Mao-type case study.
z measured from the base. Wind load w(z) per unit height (any profile)."""
import numpy as np
from itertools import combinations


class TaperedTower:
    def __init__(self, H, EI_fun, EAc_fun, d, w_fun, nz=4001):
        self.H, self.d = H, d
        self.z = np.linspace(0, H, nz)
        self.EI = EI_fun(self.z); self.EAc = EAc_fun(self.z); self.w = w_fun(self.z)
        dz = self.z[1] - self.z[0]
        # external moment about height z: M_ext(z) = int_z^H w(s)(s - z) ds
        # compute by cumulative integration from the top
        wz = self.w
        # shear V(z) = int_z^H w ds ; M(z) = int_z^H V ds
        V = np.flip(np.concatenate([[0], np.cumsum(0.5*(np.flip(wz)[1:]+np.flip(wz)[:-1])*dz)]))
        Mext = np.flip(np.concatenate([[0], np.cumsum(0.5*(np.flip(V)[1:]+np.flip(V)[:-1])*dz)]))
        self.Mext = Mext
        f = 1.0/self.EI + 2.0/(d**2*self.EAc)
        self.G = np.concatenate([[0], np.cumsum(0.5*(f[1:]+f[:-1])*dz)])
        # free rotation r(a) = int_0^a Mext/EI ; drift influence m(a) = int_0^a (H - z)/EI
        g1 = Mext/self.EI; g2 = (H - self.z)/self.EI
        self.r = np.concatenate([[0], np.cumsum(0.5*(g1[1:]+g1[:-1])*dz)])
        self.m = np.concatenate([[0], np.cumsum(0.5*(g2[1:]+g2[:-1])*dz)])
        self.u0 = np.trapezoid(Mext*(H - self.z)/self.EI, self.z)   # bare top drift
        self.Mbase = Mext[0]

    def at(self, arr, a):
        return np.interp(a, self.z, arr)

    def solve(self, a_list, S_list=None):
        a = np.asarray(a_list, float); k = len(a)
        if k == 0:
            return self.u0, np.zeros(0)
        S = np.zeros(k) if S_list is None else np.asarray(S_list, float)
        A = self.at(self.G, np.minimum.outer(a, a)) + np.diag(S)
        rv = self.at(self.r, a); mv = self.at(self.m, a)
        M = np.linalg.solve(A, rv)
        return self.u0 - M @ mv, M

    def J(self, a_list, S_list=None):
        return self.solve(a_list, S_list)[0]/self.u0

    def dp_rigid(self, sites_z, k, min_sep_m=0.0):
        """Exact O(N^2 k) chain DP on rigid outriggers at candidate heights sites_z (any order)."""
        sites = np.sort(np.asarray(sites_z, float)); n = len(sites)
        t = self.at(self.G, sites); mv = self.at(self.m, sites); rv = self.at(self.r, sites)
        def arc(i, j):
            if i < 0:
                return mv[j]*rv[j]/t[j]
            return (mv[j]-mv[i])*(rv[j]-rv[i])/(t[j]-t[i])
        NEG = -1e300
        D = np.full((k+1, n), NEG); P = np.full((k+1, n), -1, int)
        for j in range(n):
            D[1, j] = arc(-1, j)
        for p in range(2, k+1):
            for j in range(n):
                for i in range(j):
                    if sites[j]-sites[i] >= min_sep_m and D[p-1, i] > NEG:
                        v = D[p-1, i] + arc(i, j)
                        if v > D[p, j]:
                            D[p, j], P[p, j] = v, i
        j = int(np.argmax(D[k])); sel = []; p = k
        while p >= 1:
            sel.append(sites[j]); j = P[p, j]; p -= 1
        return sorted(sel), 1.0 - D[k].max()/self.u0

    def enumerate(self, sites_z, k, min_sep_m=0.0, S=0.0):
        sites = np.sort(np.asarray(sites_z, float))
        best = (2.0, None)
        for c in combinations(sites, k):
            if any(c[i+1]-c[i] < min_sep_m for i in range(k-1)):
                continue
            v = self.J(c, [S]*k)
            if v < best[0]:
                best = (v, c)
        return best
