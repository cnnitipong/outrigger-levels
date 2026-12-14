"""Stress check of the two three-dimensional models: realistic tower (bare core and best pair) and Jin Mao
(bare core and as built).  Vertical stress S33 in the core walls and columns and the truss forces are read from
the solved models; the base wall stress of the bare core is compared with beam theory, and the moment of the
wall and column stresses on horizontal cuts is compared with the moment of the applied wind load.
Needs results_tower.json and results_jinmao.json.  Writes stress_check.json.  Run: python stress_check.py"""
import json, pathlib
import numpy as np
import openseespy.opensees as ops
import tower3d as T, jinmao3d as JM
HERE = pathlib.Path(__file__).parent
check = {}


def snapshot(m, mod):
    """Collect geometry, displacements and stresses from the model just solved.
    mod: the model module (tower3d or jinmao3d) supplying the wall thickness, NST and the column area."""
    d = lambda t: np.array(ops.nodeDisp(int(t))[:3]); x = lambda t: np.array(ops.nodeCoord(int(t)))
    s = {'quads': [], 'lines': []}
    for et, l, p in m.shell:
        q = (p+1) % m.cn.shape[1]
        nd = [m.cn[l, p], m.cn[l, q], m.cn[l+1, q], m.cn[l+1, p]]
        xyz = np.array([x(t) for t in nd])
        tw = mod.TW if getattr(mod, 'TW', None) else mod.t_wall(xyz[:, 2].mean())
        st = np.array(ops.eleResponse(et, 'stresses')).reshape(4, 8).mean(0)/tw
        mises = np.sqrt(st[0]**2 - st[0]*st[1] + st[1]**2 + 3*st[2]**2)
        s['quads'].append((np.array([x(t) for t in nd]), np.array([d(t) for t in nd]), {'S33': st[1], 'Mises': mises}))
    for f in range(mod.NST):
        for c in range(m.col.shape[1]):
            a, b = m.col[f, c], m.col[f+1, c]
            sig = ops.eleResponse(int(m.colele[f, c]), 'localForce')[6]/(m.colA[f] if hasattr(m, 'colA') else mod.ACOL)
            s['lines'].append((np.array([x(a), x(b)]), np.array([d(a), d(b)]), {'S33': sig, 'Mises': abs(sig)}, 1.3))
    Aof = dict(zip(m.out, m.A))
    for et, a, b, kind, st_ in m.truss:
        sig = ops.eleResponse(et, 'axialForce')[0]/Aof[st_]
        s['lines'].append((np.array([x(a), x(b)]), np.array([d(a), d(b)]), {'S33': sig, 'Mises': abs(sig)}, 0.7))
    return s


def truss_summary(m, storey):
    f = [(k, ops.eleResponse(et, 'axialForce')[0]) for et, a, b, k, s_ in m.truss if s_ == storey]
    return max(abs(v) for k, v in f if k == 'diag'), max(abs(v) for k, v in f if k == 'chord')


def base_wall_stress(snap):
    """largest |S33| over the shell elements of the lowest row"""
    zmin = min(q[0][:, 2].min() for q in snap['quads'])
    return max(abs(q[2]['S33']) for q in snap['quads'] if q[0][:, 2].min() < zmin + 1e-6)


def section_check(m, mod, levels):
    """Equilibrium of the plotted stresses: at the mid-height of shell rows, the moment of the wall membrane force
    N22 (the S33 shown, times thickness) and of the column axial forces about the core centre, against the moment
    of the applied storey loads above the cut.  Returns [z, applied, walls+columns+trusses, error %, error % with column bending, wall share]."""
    out = []
    for l in levels:
        z = (l + 0.5)*mod.HST/m.nz; Mw = 0.0
        for et, ll, p in m.shell:
            if ll != l: continue
            q = (p+1) % m.cn.shape[1]
            a, b = np.array(ops.nodeCoord(int(m.cn[l, p]))), np.array(ops.nodeCoord(int(m.cn[l, q])))
            n22 = np.array(ops.eleResponse(et, 'stresses')).reshape(4, 8)[:, 1]      # at the 2 x 2 Gauss points
            xg = (a[0]+b[0])/2 + np.array([-1, 1, 1, -1])/np.sqrt(3)*(b[0]-a[0])/2
            Mw += -(n22*xg).sum()*np.linalg.norm(b-a)/4
        f = int(z // mod.HST); Mc = 0.0
        for c, (x, y) in enumerate(m.colxy):
            Mc += -ops.eleResponse(int(m.colele[f, c]), 'localForce')[6]*x
        Mt = 0.0
        for et, ta, tb, kind, s_ in m.truss:
            A_, B_ = np.array(ops.nodeCoord(int(ta))), np.array(ops.nodeCoord(int(tb)))
            if (A_[2] - z)*(B_[2] - z) < 0:
                e = (B_ - A_)/np.linalg.norm(B_ - A_); N = ops.eleResponse(et, 'axialForce')[0]
                xi = A_[0] + (B_[0] - A_[0])*(z - A_[2])/(B_[2] - A_[2])
                Mt += -N*abs(e[2])*np.sign(e[2])*np.sign(B_[2]-A_[2])*xi
        Mb = 0.0
        for c in range(len(m.colxy)):
            lf = ops.eleResponse(int(m.colele[f, c]), 'force')       # global end forces, node i then node j
            Mb += -0.5*(lf[4] - lf[10])                                # moment about global y at mid-storey
        Mc += Mt
        zf = np.arange(mod.NST+1)*mod.HST; Ma = float((m.F*np.clip(zf - z, 0, None)).sum())
        out.append([round(z, 2), Ma, Mw + Mc, round(100*((Mw + Mc)/Ma - 1), 2), round(100*((Mw + Mc + Mb)/Ma - 1), 2), round(Mw/(Mw + Mc), 3)])
    return out


def stresses(name, mod, model0, model1, storey, zone):
    """solve the bare and the braced model; record the equilibrium checks and the largest truss stress within
    +-zone [m] of the truss at the given storey.  The key prefix `name` is the figure panel of the paper."""
    nl = mod.NST*2; levels = [0, nl//4, nl//2, 3*nl//4]
    m0 = model0(); m0.solve(); s0 = snapshot(m0, mod); eq0 = section_check(m0, mod, levels)
    m1 = model1(); m1.solve(); s1 = snapshot(m1, mod); dmax, cmax = truss_summary(m1, storey); eq1 = section_check(m1, mod, levels)
    check[name + '_equilibrium'] = {'bare': eq0, 'outriggers': eq1}
    wall0 = [q[2]['S33'] for q in s0['quads']]; vm = max(abs(min(wall0)), abs(max(wall0)))
    zc = storey*mod.HST; zl = (zc - zone, zc + zone)
    ts = [abs(L[2]['S33']) for L in s1['lines'] if L[3] < 1.0 and zl[0] <= L[0][:, 2].min() and L[0][:, 2].max() <= zl[1]]
    check[name + '_truss_stress_MPa'] = max(ts)/1e6
    return s0, s1, (dmax, cmax), vm


# ---- realistic tower: no outrigger and the best pair
R = json.load(open(HERE / 'results_tower.json')); A = R['sizes']['realistic']; pair = sorted(R['realistic']['best_pair_3d'][0])
s0, s1, tf, vm = stresses('fig21_e', T, lambda: T.Tower([], A_out=A), lambda: T.Tower(pair, A_out=A), pair[0], 14.0)
M = T.W*T.H**2/2; I = T.TW*(T.BC**3/6 + T.BC**3/2)
z1 = T.H/(T.NST*2)/2                      # centre of the lowest shell row (nz = 2 per storey)
Mz = T.W*(T.H - z1)**2/2
check['tower'] = {'pair': pair, 'wall_base_fe_MPa': base_wall_stress(s0)/1e6, 'wall_base_beam_MPa': Mz*(T.BC/2)/I/1e6,
                  'wall_base_outrigger_MPa': base_wall_stress(s1)/1e6, 'truss_diag_chord_MN': [x/1e6 for x in tf], 'scale_MPa': vm/1e6}

# ---- Jin Mao: no outrigger and as built
RJ = json.load(open(HERE / 'results_jinmao.json')); AJ = RJ['A_out']; ab = RJ['triples_full']['as_built'][0]
s0, s1, tf, vm = stresses('fig22_e', JM, lambda: JM.JinMao([], A_out=AJ, n_side=4, nz=2), lambda: JM.JinMao(ab, A_out=AJ, n_side=4, nz=2), ab[0], 16.0)
z1 = JM.HST/4; zz = np.linspace(z1, JM.H, 4001); Mz = np.trapezoid(JM.w_fun(zz)*(zz - z1), zz)
check['jinmao'] = {'as_built': ab, 'wall_base_fe_MPa': base_wall_stress(s0)/1e6, 'wall_base_beam_MPa': Mz*(np.hypot(JM.BF/2, JM.YV))/(JM.CI*JM.t_wall(z1))/1e6,
                   'wall_base_beam_flat_MPa': Mz*(JM.BF/2)/(JM.CI*JM.t_wall(z1))/1e6,
                   'wall_base_outrigger_MPa': base_wall_stress(s1)/1e6, 'truss_diag_chord_MN': [x/1e6 for x in tf], 'scale_MPa': vm/1e6}
json.dump(check, open(HERE / 'stress_check.json', 'w'), indent=1)
print(json.dumps(check, indent=1))
