"""Three-dimensional OpenSees model of the Jin Mao Tower as published (the third 3D check).

Geometry follows the published description used in the planar reconstruction (Section 4.5), now in 3D:
  88 storeys of equal height over a 370 m roof height;
  octagonal concrete core, 27 m across the flats at the wall centre-line, walls tapering linearly from
  0.85 m at the base to 0.45 m at the roof (interior cross-walls and the hotel atrium are not modelled);
  eight composite mega-columns, two on each face of a 48 m square, tapering linearly from 1.5 m x 5.0 m to
  1.0 m x 3.5 m; the four on the faces normal to the wind (x = +-24 m, y = +-5.59 m) are engaged by outriggers;
  two-storey X-braced steel outrigger trusses in the planes y = +-5.59 m, from the core vertices to those columns;
  rigid floor diaphragms, engaged columns released at chord floors;
  wind on the 54 m face with a power-law profile, pressure proportional to (z/H)^0.44.
E = 34 GPa for core and columns, 200 GPa for the trusses.  Units N, m.  x = wind direction.
Assumed, not published: column spacing, member areas of the trusses, wind magnitude, equal storey heights."""
import numpy as np
import openseespy.opensees as ops

H, NST = 370.0, 88
HST = H/NST
BF = 27.0                                   # across flats, wall centre-line
SIDE = BF*np.tan(np.pi/8)                   # octagon side length
YV = SIDE/2                                 # vertex ordinate on the flats x = +-BF/2
EC, NU, ES = 34e9, 0.2, 200e9
XC = 24.0; D = 2*XC
TW = None                                   # varies with height; see t_wall
QTOP = 3.0e3*54.0                           # N/m at the roof
t_wall = lambda z: 0.85 + (0.45-0.85)*z/H
col_b = lambda z: 1.5 + (1.0-1.5)*z/H
col_d = lambda z: 5.0 + (3.5-5.0)*z/H
w_fun = lambda z: QTOP*np.maximum(np.asarray(z)/H, 0.02)**0.44
ACOL = col_b(0)*col_d(0)                    # used only for stress display at the base


def octagon(n_side):
    """perimeter points, counter-clockwise, n_side elements per side"""
    v = [(BF/2, -YV), (BF/2, YV), (YV, BF/2), (-YV, BF/2), (-BF/2, YV), (-BF/2, -YV), (-YV, -BF/2), (YV, -BF/2)]
    pts = []
    for k in range(8):
        a, b = np.array(v[k]), np.array(v[(k+1) % 8])
        for j in range(n_side):
            pts.append(tuple(a + (b-a)*j/n_side))
    return pts, v


def I_coeff():
    """second moment of the thin-walled octagon about the y axis, per unit wall thickness"""
    _, v = octagon(1); c = 0.0
    for k in range(8):
        (x1, y1), (x2, y2) = v[k], v[(k+1) % 8]; L = np.hypot(x2-x1, y2-y1)
        c += L*(x1*x1 + x1*x2 + x2*x2)/3
    return c


CI = I_coeff()
EI_fun = lambda z: EC*CI*t_wall(z)
EAc_fun = lambda z: 2*EC*col_b(z)*col_d(z)
ALPHA0 = 2*EI_fun(0)/(D**2*EAc_fun(0))


class JinMao:
    def __init__(self, outriggers=(), A_out=0.15, n_side=3, nz=2, depth=1, nu=NU):
        self.out = list(outriggers); self.ns, self.nz, self.depth, self.nu = n_side, nz, depth, nu
        self.A = list(np.broadcast_to(A_out, len(self.out))) if self.out else []
        self._build()

    def _build(self):
        ops.wipe(); ops.model('basic', '-ndm', 3, '-ndf', 6)
        nz = self.nz; per, verts = octagon(self.ns); self.per = per; npn = len(per); nlev = NST*nz + 1
        self.zl = np.array([(l // nz)*HST + (l % nz)*HST/nz for l in range(nlev)])
        self.cn = np.zeros((nlev, npn), int); tag = 0
        for l, z in enumerate(self.zl):
            for p, (x, y) in enumerate(per):
                tag += 1; ops.node(tag, float(x), float(y), float(z)); self.cn[l, p] = tag
                if l == 0: ops.fix(tag, 1, 1, 1, 1, 1, 1)
        ops.nDMaterial('ElasticIsotropic', 1, EC, self.nu)
        for f in range(NST):
            ops.section('PlateFiber', 1+f, 1, float(t_wall((f+0.5)*HST)))
        self.shell = []; et = 0
        for l in range(nlev-1):
            sec = 1 + l // nz
            for p in range(npn):
                q = (p+1) % npn; et += 1
                ops.element('ShellMITC4', et, int(self.cn[l, p]), int(self.cn[l, q]), int(self.cn[l+1, q]), int(self.cn[l+1, p]), sec)
                self.shell.append((et, l, p))
        self.colxy = [(-XC, -YV), (XC, -YV), (XC, YV), (-XC, YV), (-YV, -XC), (YV, -XC), (YV, XC), (-YV, XC)]
        nc = 8; self.col = np.zeros((NST+1, nc), int)
        for f in range(NST+1):
            for c, (x, y) in enumerate(self.colxy):
                tag += 1; ops.node(tag, float(x), float(y), f*HST); self.col[f, c] = tag
                if f == 0: ops.fix(tag, 1, 1, 1, 1, 1, 1)
        ops.geomTransf('Linear', 1, 1.0, 0.0, 0.0)
        self.colele = np.zeros((NST, nc), int); self.colA = np.zeros(NST)
        for f in range(NST):
            zm = (f+0.5)*HST; b, dd = col_b(zm), col_d(zm); A = b*dd; self.colA[f] = A
            I1, I2 = b*dd**3/12, dd*b**3/12
            for c in range(nc):
                et += 1; ops.element('elasticBeamColumn', et, int(self.col[f, c]), int(self.col[f+1, c]), A, EC, EC/2/(1+NU), I1+I2, I1, I2, 1)
                self.colele[f, c] = et
        vidx = {(1, -1): per.index((BF/2, -YV)), (1, 1): per.index((BF/2, YV)),
                (-1, 1): per.index((-BF/2, YV)), (-1, -1): per.index((-BF/2, -YV))}
        colidx = {(-1, -1): 0, (1, -1): 1, (1, 1): 2, (-1, 1): 3}
        self.truss = []; chord = set(); mat = 10
        for s_, A in zip(self.out, self.A):
            fb, ft = s_-self.depth, s_+self.depth; chord |= {fb, ft}
            for key in vidx:
                cb, ctp = int(self.cn[fb*nz, vidx[key]]), int(self.cn[ft*nz, vidx[key]])
                ob, ot = int(self.col[fb, colidx[key]]), int(self.col[ft, colidx[key]])
                for (a, b, kind) in [(cb, ob, 'chord'), (ctp, ot, 'chord'), (cb, ot, 'diag'), (ctp, ob, 'diag')]:
                    et += 1; mat += 1; ops.uniaxialMaterial('Elastic', mat, ES)
                    ops.element('Truss', et, a, b, float(A), mat); self.truss.append((et, a, b, kind, s_))
        self.master = np.zeros(NST+1, int)
        for f in range(1, NST+1):
            tag += 1; ops.node(tag, 0.0, 0.0, f*HST); ops.fix(tag, 0, 0, 1, 1, 1, 0); self.master[f] = tag
            slaves = [int(t) for t in self.cn[f*nz]] + [int(t) for t in self.col[f, 4:]]
            if f not in chord: slaves += [int(t) for t in self.col[f, :4]]
            ops.rigidDiaphragm(3, tag, *slaves)
        ops.timeSeries('Linear', 1); ops.pattern('Plain', 1, 1)
        zf = np.arange(NST+1)*HST
        self.F = np.zeros(NST+1)
        for f in range(1, NST+1):
            lo, hi = zf[f] - HST/2, min(zf[f] + HST/2, H)
            zz = np.linspace(lo, hi, 21); self.F[f] = np.trapezoid(w_fun(zz), zz)
            ops.load(int(self.master[f]), float(self.F[f]), 0, 0, 0, 0, 0)

    def solve(self):
        ops.constraints('Transformation'); ops.numberer('RCM'); ops.system('UmfPack')
        ops.test('NormDispIncr', 1e-10, 5); ops.algorithm('Linear'); ops.integrator('LoadControl', 1.0)
        ops.analysis('Static'); assert ops.analyze(1) == 0
        ops.reactions()
        self.ux = np.array([0.0] + [ops.nodeDisp(int(t), 1) for t in self.master[1:]])
        return self.ux[-1]

    def base_reactions(self):
        Rx = 0.0; M = 0.0
        for p, (x, y) in enumerate(self.per):
            r = ops.nodeReaction(int(self.cn[0, p])); Rx += r[0]; M += -r[2]*x + r[4]
        for c, (x, y) in enumerate(self.colxy):
            r = ops.nodeReaction(int(self.col[0, c])); Rx += r[0]; M += -r[2]*x + r[4]
        return Rx, M

    def ndof(self):
        return ops.systemSize()


if __name__ == '__main__':
    import time
    print(f'storey {HST:.3f} m, octagon side {SIDE:.2f} m, I coeff {CI:.1f} m^3, EI base {EI_fun(0):.3e}, EAc base {EAc_fun(0):.3e}, alpha base {ALPHA0:.3f}')
    t = time.time(); m = JinMao(); u0 = m.solve(); print('bare', u0, 'H/', H/u0, 'ndof', m.ndof(), 'time %.2f' % (time.time()-t))
    Rx, M = m.base_reactions(); zf = np.arange(NST+1)*HST
    print('equilibrium', abs(Rx + m.F.sum())/m.F.sum(), abs(M + (m.F*zf).sum())/(m.F*zf).sum())
    t = time.time(); u = JinMao([25, 52, 86]).solve(); print('as built J', u/u0, 'time %.2f' % (time.time()-t))
