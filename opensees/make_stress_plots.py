"""Vertical stress (S33) in the core walls and columns, and truss forces, for the realistic tower (fig21_e) and
the Jin Mao model (fig22_e).  Each figure: full height with no outrigger and with outriggers, on a common
symmetric scale, plus a detail at the lowest truss on its own scale.  Also prints a beam-theory check of the
base wall stress of the bare core.  Needs results_tower.json and results_jinmao.json."""
import json, pathlib
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import openseespy.opensees as ops
import tower3d as T, jinmao3d as JM, abaqus_plot as P
HERE = pathlib.Path(__file__).parent; OUT = HERE.parent / 'figures'; OUT.mkdir(exist_ok=True)
AZ, EL = -58, 18
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7})
check = {}


def save(fig, name):
    fig.savefig(OUT / f'{name}.png', dpi=400); fig.savefig(OUT / f'{name}.pdf'); plt.close(fig); print('wrote', name)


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


def figure(name, mod, model0, model1, lab1, storey, zone, step):
    nl = mod.NST*2; levels = [0, nl//4, nl//2, 3*nl//4]
    m0 = model0(); m0.solve(); s0 = P.snapshot(m0, mod); eq0 = section_check(m0, mod, levels)
    m1 = model1(); m1.solve(); s1 = P.snapshot(m1, mod); dmax, cmax = truss_summary(m1, storey); eq1 = section_check(m1, mod, levels)
    check[name + '_equilibrium'] = {'bare': eq0, 'outriggers': eq1}
    wall0 = [q[2]['S33'] for q in s0['quads']]; vm = max(abs(min(wall0)), abs(max(wall0)))
    fig = plt.figure(figsize=(6.4, 4.8))
    for k, (s, lab) in enumerate([(s0, 'no outrigger'), (s1, lab1)]):
        ax = fig.add_axes([0.17 + 0.19*k, 0.06, 0.21, 0.92])
        P.render(ax, s, 'S33', scale=0, vmin=-vm, vmax=vm, azim=AZ, elev=EL, lw=0.02, truss_grey=True)
        fig.text(0.275 + 0.19*k, 0.03, lab, fontsize=6, ha='center')
    P.legend(fig, 'S, S33 [MPa]', -vm, vm, x=0.01, y=0.975, unit_scale=1e-6, bh=0.022, bw=0.014)
    P.triad(fig, AZ, EL, x=0.04, y=0.10)
    P.stateblock(fig, [step, 'Primary Var: S, S33', '(vertical stress in', 'walls and columns;', 'trusses grey here)'], x=0.01, y=0.40)
    zc = storey*mod.HST; zl = (zc - zone, zc + zone)
    ax = fig.add_axes([0.70, 0.08, 0.30, 0.88])
    ts = [abs(L[2]['S33']) for L in s1['lines'] if L[3] < 1.0 and zl[0] <= L[0][:, 2].min() and L[0][:, 2].max() <= zl[1]]
    tmax = max(ts)
    vz = P.sym_range(s1, 'S33', zl); v = P.render(ax, s1, 'S33', scale=0, vmin=-vz, vmax=vz, azim=AZ, elev=EL, zlim=zl, lw=0.15, truss_range=(-tmax, tmax))
    P.legend(fig, 'S, S33 [MPa]', *v, x=0.585, y=0.975, unit_scale=1e-6, bh=0.022, bw=0.014, fs=5.8)
    P.legend(fig, 'truss, S11 [MPa]', -tmax, tmax, cmap='div', x=0.80, y=0.36, unit_scale=1e-6, bh=0.022, bw=0.014, fs=5.8)
    check[name + '_truss_stress_MPa'] = tmax/1e6
    P.stateblock(fig, [f'detail, truss at storey {storey}', f'diagonals {dmax/1e6:.1f} MN', f'chords {cmax/1e6:.1f} MN'], x=0.585, y=0.03, fs=6)
    fig.lines.append(plt.Line2D([0.575, 0.575], [0.03, 0.97], transform=fig.transFigure, color='#999999', lw=0.5))
    save(fig, name)
    return s0, s1, (dmax, cmax), vm


# ---- realistic tower: no outrigger and the best pair
R = json.load(open(HERE / 'results_tower.json')); A = R['sizes']['realistic']; pair = sorted(R['realistic']['best_pair_3d'][0])
s0, s1, tf, vm = figure('fig21_e', T, lambda: T.Tower([], A_out=A), lambda: T.Tower(pair, A_out=A),
                        'storeys ' + ', '.join(map(str, pair)), pair[0], 14.0, 'Step: wind, uniform')
M = T.W*T.H**2/2; I = T.TW*(T.BC**3/6 + T.BC**3/2)
z1 = T.H/(T.NST*2)/2                      # centre of the lowest shell row (nz = 2 per storey)
Mz = T.W*(T.H - z1)**2/2
check['tower'] = {'pair': pair, 'wall_base_fe_MPa': base_wall_stress(s0)/1e6, 'wall_base_beam_MPa': Mz*(T.BC/2)/I/1e6,
                  'wall_base_outrigger_MPa': base_wall_stress(s1)/1e6, 'truss_diag_chord_MN': [x/1e6 for x in tf], 'scale_MPa': vm/1e6}

# ---- Jin Mao: no outrigger and as built
RJ = json.load(open(HERE / 'results_jinmao.json')); AJ = RJ['A_out']; ab = RJ['triples_full']['as_built'][0]
s0, s1, tf, vm = figure('fig22_e', JM, lambda: JM.JinMao([], A_out=AJ, n_side=4, nz=2), lambda: JM.JinMao(ab, A_out=AJ, n_side=4, nz=2),
                        'as built, ' + ', '.join(map(str, ab)), ab[0], 16.0, 'Step: wind, power law')
z1 = JM.HST/4; zz = np.linspace(z1, JM.H, 4001); Mz = np.trapezoid(JM.w_fun(zz)*(zz - z1), zz)
check['jinmao'] = {'as_built': ab, 'wall_base_fe_MPa': base_wall_stress(s0)/1e6, 'wall_base_beam_MPa': Mz*(np.hypot(JM.BF/2, JM.YV))/(JM.CI*JM.t_wall(z1))/1e6,
                   'wall_base_beam_flat_MPa': Mz*(JM.BF/2)/(JM.CI*JM.t_wall(z1))/1e6,
                   'wall_base_outrigger_MPa': base_wall_stress(s1)/1e6, 'truss_diag_chord_MN': [x/1e6 for x in tf], 'scale_MPa': vm/1e6}
json.dump(check, open(HERE / 'stress_check.json', 'w'), indent=1)
print(json.dumps(check, indent=1))
