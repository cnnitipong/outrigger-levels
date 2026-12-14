"""Three-dimensional OpenSees model of the B72 benchmark.

Core: closed square box of four-node shell elements (ShellMITC4).
Columns: four mega-columns (elastic beam-columns) at (+-15, +-6) m.
Outriggers: two-storey X-braced steel trusses in the planes y = +-6 m, from the
core corners to the columns, centred on the outrigger storey.
Floors: rigid in-plane diaphragms (columns released at outrigger chord floors,
so that the chords carry axial force).
Units: N, m.  x = load direction, z = vertical.
"""
import numpy as np
import openseespy.opensees as ops

H, NST, HST = 252.0, 72, 3.5
EI_T, EAC_T, D = 3.6e13, 1.2e11, 30.0           # continuum targets (core EI, EA per column line, line spacing)
W = 30e3                                          # uniform wind load, N/m
BC = 12.0                                         # core centre-line width
EC, NU = 36e9, 0.2                                # concrete
TW = EI_T/EC/(BC**3/6 + BC*BC**2/2)               # wall thickness from thin-walled box I = b^3 t/6 + b^3 t/2
ES = 200e9                                        # steel (outrigger trusses)
YCOL = BC/2
ACOL = EAC_T/2/EC                                 # two columns per line
ICOL = ACOL**2/12                                 # square section


class Model:
    def __init__(self, outriggers=(), A_out=0.2, nx=4, nz=1, depth=1, load='uniform'):
        """outriggers: iterable of storeys s (truss between floors s-depth and s+depth);
        A_out: member area (scalar or one per outrigger); nx: shell elements per wall;
        nz: shell elements per storey."""
        self.out = list(outriggers); self.nx, self.nz, self.depth = nx, nz, depth
        self.A = list(np.broadcast_to(A_out, len(self.out))) if self.out else []
        self.load = load
        self._build()

    # ---------------------------------------------------------------- build
    def _build(self):
        ops.wipe(); ops.model('basic', '-ndm', 3, '-ndf', 6)
        nx, nz = self.nx, self.nz
        # perimeter points of the core, counter-clockwise from (-6,-6)
        s = np.linspace(-BC/2, BC/2, nx+1)
        per = [(x, -BC/2) for x in s[:-1]] + [(BC/2, y) for y in s[:-1]] + \
              [(x, BC/2) for x in s[::-1][:-1]] + [(-BC/2, y) for y in s[::-1][:-1]]
        self.per = per; npn = len(per)
        nlev = NST*nz + 1
        self.zl = np.array([(l // nz)*HST + (l % nz)*HST/nz for l in range(nlev)])
        self.cn = np.zeros((nlev, npn), int)      # core node tags
        tag = 0
        for l, z in enumerate(self.zl):
            for p, (x, y) in enumerate(per):
                tag += 1; ops.node(tag, x, y, float(z)); self.cn[l, p] = tag
                if l == 0: ops.fix(tag, 1, 1, 1, 1, 1, 1)
        ops.nDMaterial('ElasticIsotropic', 1, EC, NU)
        ops.section('PlateFiber', 1, 1, TW)
        self.shell = []; et = 0
        for l in range(nlev-1):
            for p in range(npn):
                q = (p+1) % npn; et += 1
                ops.element('ShellMITC4', et, int(self.cn[l, p]), int(self.cn[l, q]), int(self.cn[l+1, q]), int(self.cn[l+1, p]), 1)
                self.shell.append((et, l, p))
        # columns
        self.colxy = [(-D/2, -YCOL), (D/2, -YCOL), (D/2, YCOL), (-D/2, YCOL)]
        self.col = np.zeros((NST+1, 4), int)
        for f in range(NST+1):
            for c, (x, y) in enumerate(self.colxy):
                tag += 1; ops.node(tag, x, y, f*HST); self.col[f, c] = tag
                if f == 0: ops.fix(tag, 1, 1, 1, 1, 1, 1)
        ops.geomTransf('Linear', 1, 1.0, 0.0, 0.0)
        self.colele = np.zeros((NST, 4), int)
        for f in range(NST):
            for c in range(4):
                et += 1; ops.element('elasticBeamColumn', et, int(self.col[f, c]), int(self.col[f+1, c]), ACOL, EC, EC/2/(1+NU), 2.25*ICOL, ICOL, ICOL, 1)
                self.colele[f, c] = et
        # outrigger trusses: core corner (+-6, +-6) to column (+-15, +-6)
        corner = {(-1, -1): per.index((-BC/2, -BC/2)), (1, -1): per.index((BC/2, -BC/2)),
                  (1, 1): per.index((BC/2, BC/2)), (-1, 1): per.index((-BC/2, BC/2))}
        colidx = {(-1, -1): 0, (1, -1): 1, (1, 1): 2, (-1, 1): 3}
        self.truss = []; chord_floors = set(); mat = 10
        for s_, A in zip(self.out, self.A):
            fb, ft = s_-self.depth, s_+self.depth
            chord_floors |= {fb, ft}
            for key in corner:
                cb, ctp = int(self.cn[fb*nz, corner[key]]), int(self.cn[ft*nz, corner[key]])
                ob, ot = int(self.col[fb, colidx[key]]), int(self.col[ft, colidx[key]])
                for (a, b, kind) in [(cb, ob, 'chord'), (ctp, ot, 'chord'), (cb, ot, 'diag'), (ctp, ob, 'diag')]:
                    et += 1; mat += 1; ops.uniaxialMaterial('Elastic', mat, ES)
                    ops.element('Truss', et, a, b, float(A), mat)
                    self.truss.append((et, a, b, kind, s_))
        # floor diaphragms
        self.master = np.zeros(NST+1, int)
        for f in range(1, NST+1):
            tag += 1; ops.node(tag, 0.0, 0.0, f*HST); ops.fix(tag, 0, 0, 1, 1, 1, 0); self.master[f] = tag
            slaves = [int(t) for t in self.cn[f*nz]]
            if f not in chord_floors: slaves += [int(t) for t in self.col[f]]
            ops.rigidDiaphragm(3, tag, *slaves)
        # load
        ops.timeSeries('Linear', 1); ops.pattern('Plain', 1, 1)
        self.F = np.zeros(NST+1)
        for f in range(1, NST+1):
            z = f*HST
            if self.load == 'uniform':
                q = W
            else:   # triangular, peak 2W at top (same base shear)
                q = 2*W*z/H
            self.F[f] = q*HST*(0.5 if f == NST else 1.0)
            ops.load(int(self.master[f]), float(self.F[f]), 0, 0, 0, 0, 0)

    # ---------------------------------------------------------------- solve
    def solve(self):
        ops.constraints('Transformation'); ops.numberer('RCM'); ops.system('UmfPack')
        ops.test('NormDispIncr', 1e-10, 5); ops.algorithm('Linear'); ops.integrator('LoadControl', 1.0)
        ops.analysis('Static'); ok = ops.analyze(1)
        assert ok == 0
        ops.reactions()
        self.ux = np.array([0.0] + [ops.nodeDisp(int(t), 1) for t in self.master[1:]])
        return self.ux[-1]

    def col_axial(self):
        """axial force (tension +) in each column element, shape (NST, 4)"""
        N = np.zeros((NST, 4))
        for f in range(NST):
            for c in range(4):
                N[f, c] = ops.eleResponse(int(self.colele[f, c]), 'localForce')[6]
        return N

    def base_reactions(self):
        Rx = Rz_M = 0.0; Mcore = 0.0; Mcol = 0.0
        for p, (x, y) in enumerate(self.per):
            r = ops.nodeReaction(int(self.cn[0, p])); Rx += r[0]; Mcore += -r[2]*x + r[4]
        for c, (x, y) in enumerate(self.colxy):
            r = ops.nodeReaction(int(self.col[0, c])); Rx += r[0]; Mcol += -r[2]*x + r[4]
        return Rx, Mcore, Mcol

    def truss_forces(self):
        return [(k, s_, ops.eleResponse(et, 'axialForce')[0]) for et, a, b, k, s_ in self.truss]

    def ndof(self):
        return ops.systemSize()


def top_drift(outriggers=(), **kw):
    m = Model(outriggers, **kw); return m.solve()


if __name__ == '__main__':
    import time
    print(f'wall thickness {TW:.4f} m, column area {ACOL:.3f} m2 each')
    t = time.time(); m = Model(); u0 = m.solve(); print('bare core: top drift', u0, 'ndof', m.ndof(), 'time', time.time()-t)
    ueb = W*H**4/(8*EI_T); GA = EC/2/(1+NU)*2*BC*TW
    print('Euler-Bernoulli', ueb, ' + shear', ueb + W*H**2/(2*GA), ' ratio FE/Timoshenko', u0/(ueb + W*H**2/(2*GA)))
    Rx, Mc, Mcol = m.base_reactions(); print('base shear', Rx, 'applied', m.F.sum(), 'M core', Mc, 'M col', Mcol, 'applied M', (m.F*np.arange(NST+1)*HST).sum())
    for A in (0.05, 0.2, 5.0):
        m = Model([36], A_out=A); u = m.solve(); print('outrigger @36, A', A, 'J', u/u0)
    m = Model([24, 49], A_out=5.0); u = m.solve(); print('pair J', u/u0); N = m.col_axial(); print('col axial at base', N[0], 'jumps at', [(f, round((N[f-1,1]-N[f,1])/1e6,2)) for f in range(1,NST) if abs(N[f-1,1]-N[f,1])>1e4])
    Rx, Mc, Mcol = m.base_reactions(); print('base shear', Rx, 'M core', Mc/1e6, 'M col', Mcol/1e6, 'sum', (Mc+Mcol)/1e6)
