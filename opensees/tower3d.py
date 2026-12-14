"""Three-dimensional OpenSees model of a tower with realistic proportions (the second 3D check).

Same modelling as b72_3d.py (ShellMITC4 box core, elastic beam-column mega-columns, two-storey X-braced steel
outrigger trusses, rigid floor diaphragms with the outrigger columns released at chord floors), but with the
proportions of a real 72-storey office tower:
  plan 45 m x 45 m, core 24 m x 24 m between wall centre-lines with 0.6 m walls,
  eight 2.5 m x 2.5 m mega-columns, four at (+-21, +-12) engaged by outriggers in the planes y = +-12 m,
  four at (+-12, +-21) on the other faces (not engaged under load in x),
  wind 2.0 kPa on the 45 m face = 90 kN/m, uniform over the height.
Units: N, m.  x = load direction, z = vertical.
"""
import numpy as np
import openseespy.opensees as ops

H, NST, HST = 252.0, 72, 3.5
BC, TW = 24.0, 0.60                 # core centre-line width, wall thickness
EC, NU = 36e9, 0.2
ES = 200e9
XC, YC = 21.0, 12.0                 # outrigger columns at (+-XC, +-YC)
BCOL = 2.5; ACOL = BCOL**2; ICOL = BCOL**4/12
W = 90e3                            # N/m
D = 2*XC                            # distance between the two engaged column lines
EI = EC*(BC**3*TW/6 + BC*TW*BC**2/2)          # thin-walled box
EAC = 2*ACOL*EC                     # per engaged column line (two columns)
ALPHA = 2*EI/(D**2*EAC)


class Tower:
    def __init__(self, outriggers=(), A_out=0.10, nx=6, nz=2, depth=1, nu=NU):
        self.out = list(outriggers); self.nx, self.nz, self.depth, self.nu = nx, nz, depth, nu
        self.A = list(np.broadcast_to(A_out, len(self.out))) if self.out else []
        self._build()

    def _build(self):
        ops.wipe(); ops.model('basic', '-ndm', 3, '-ndf', 6)
        nx, nz = self.nx, self.nz
        s = np.linspace(-BC/2, BC/2, nx+1)
        per = [(x, -BC/2) for x in s[:-1]] + [(BC/2, y) for y in s[:-1]] + \
              [(x, BC/2) for x in s[::-1][:-1]] + [(-BC/2, y) for y in s[::-1][:-1]]
        self.per = per; npn = len(per); nlev = NST*nz + 1
        self.zl = np.array([(l // nz)*HST + (l % nz)*HST/nz for l in range(nlev)])
        self.cn = np.zeros((nlev, npn), int); tag = 0
        for l, z in enumerate(self.zl):
            for p, (x, y) in enumerate(per):
                tag += 1; ops.node(tag, x, y, float(z)); self.cn[l, p] = tag
                if l == 0: ops.fix(tag, 1, 1, 1, 1, 1, 1)
        ops.nDMaterial('ElasticIsotropic', 1, EC, self.nu); ops.section('PlateFiber', 1, 1, TW)
        self.shell = []; et = 0
        for l in range(nlev-1):
            for p in range(npn):
                q = (p+1) % npn; et += 1
                ops.element('ShellMITC4', et, int(self.cn[l, p]), int(self.cn[l, q]), int(self.cn[l+1, q]), int(self.cn[l+1, p]), 1)
                self.shell.append((et, l, p))
        # eight mega-columns: 0-3 engaged (outrigger planes y = +-YC), 4-7 on the other faces
        self.colxy = [(-XC, -YC), (XC, -YC), (XC, YC), (-XC, YC), (-YC, -XC), (YC, -XC), (YC, XC), (-YC, XC)]
        nc = len(self.colxy); self.col = np.zeros((NST+1, nc), int)
        for f in range(NST+1):
            for c, (x, y) in enumerate(self.colxy):
                tag += 1; ops.node(tag, x, y, f*HST); self.col[f, c] = tag
                if f == 0: ops.fix(tag, 1, 1, 1, 1, 1, 1)
        ops.geomTransf('Linear', 1, 1.0, 0.0, 0.0)
        self.colele = np.zeros((NST, nc), int)
        for f in range(NST):
            for c in range(nc):
                et += 1; ops.element('elasticBeamColumn', et, int(self.col[f, c]), int(self.col[f+1, c]), ACOL, EC, EC/2/(1+NU), 2.25*ICOL, ICOL, ICOL, 1)
                self.colele[f, c] = et
        corner = {(-1, -1): per.index((-BC/2, -BC/2)), (1, -1): per.index((BC/2, -BC/2)),
                  (1, 1): per.index((BC/2, BC/2)), (-1, 1): per.index((-BC/2, BC/2))}
        colidx = {(-1, -1): 0, (1, -1): 1, (1, 1): 2, (-1, 1): 3}
        self.truss = []; chord_floors = set(); mat = 10
        for s_, A in zip(self.out, self.A):
            fb, ft = s_-self.depth, s_+self.depth; chord_floors |= {fb, ft}
            for key in corner:
                cb, ctp = int(self.cn[fb*nz, corner[key]]), int(self.cn[ft*nz, corner[key]])
                ob, ot = int(self.col[fb, colidx[key]]), int(self.col[ft, colidx[key]])
                for (a, b, kind) in [(cb, ob, 'chord'), (ctp, ot, 'chord'), (cb, ot, 'diag'), (ctp, ob, 'diag')]:
                    et += 1; mat += 1; ops.uniaxialMaterial('Elastic', mat, ES)
                    ops.element('Truss', et, a, b, float(A), mat); self.truss.append((et, a, b, kind, s_))
        self.master = np.zeros(NST+1, int)
        for f in range(1, NST+1):
            tag += 1; ops.node(tag, 0.0, 0.0, f*HST); ops.fix(tag, 0, 0, 1, 1, 1, 0); self.master[f] = tag
            slaves = [int(t) for t in self.cn[f*nz]] + [int(t) for t in self.col[f, 4:]]
            if f not in chord_floors: slaves += [int(t) for t in self.col[f, :4]]
            ops.rigidDiaphragm(3, tag, *slaves)
        ops.timeSeries('Linear', 1); ops.pattern('Plain', 1, 1)
        self.F = np.array([0.0] + [W*HST*(0.5 if f == NST else 1.0) for f in range(1, NST+1)])
        for f in range(1, NST+1):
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

    def col_axial(self):
        return np.array([[ops.eleResponse(int(self.colele[f, c]), 'localForce')[6] for c in range(len(self.colxy))] for f in range(NST)])

    def ndof(self):
        return ops.systemSize()


if __name__ == '__main__':
    import time
    print(f'EI {EI:.3e}  EAc per line {EAC:.3e}  d {D}  alpha {ALPHA:.3f}')
    t = time.time(); m = Tower(); u0 = m.solve(); print('bare top drift', u0, 'H/', H/u0, 'ndof', m.ndof(), 'time %.1f' % (time.time()-t))
    GA = EC/2/(1+NU)*2*BC*TW; ut = W*H**4/(8*EI) + W*H**2/(2*GA); print('Timoshenko', ut, 'ratio', u0/ut)
    Rx, M = m.base_reactions(); print('base shear', Rx, 'applied', m.F.sum(), 'moment', M, 'applied', (m.F*np.arange(NST+1)*HST).sum())
    for A in (0.05, 0.10, 0.20):
        t = time.time(); u = Tower([36], A_out=A).solve(); print('single @36, A', A, 'J', u/u0, 'time %.1f' % (time.time()-t))
