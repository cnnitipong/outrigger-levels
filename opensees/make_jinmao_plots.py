"""Figures for the 3D Jin Mao model: fig22_a-d.  Needs results_jinmao.json."""
import json, pathlib
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import jinmao3d as JM, abaqus_plot as P
HERE = pathlib.Path(__file__).parent; OUT = HERE.parent / 'figures'; OUT.mkdir(exist_ok=True)
R = json.load(open(HERE / 'results_jinmao.json')); A = R['A_out']; NS, NZ = R['mesh']
AZ, EL = -58, 18
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7})


def save(fig, name):
    fig.savefig(OUT / f'{name}.png', dpi=400); fig.savefig(OUT / f'{name}.pdf'); plt.close(fig); print('wrote', name)


TF = R['triples_full']
designs = [([], 'no outrigger'), (TF['as_built'][0], 'as built'), (TF['swap_3d'][0], 'best found, 3D'),
           (TF['continuum_optimum'][0], 'continuum optimum'), (TF['rigid_dp'][0], 'rigid dynamic program')]
snaps, Js = [], []
for st, lab in designs:
    m = JM.JinMao(st, A_out=A, n_side=4, nz=2); u = m.solve(); snaps.append(P.snapshot(m, JM)); Js.append(u)
u0 = Js[0]

# (a) mesh of the as-built model and the plan
mb = JM.JinMao(TF['as_built'][0], A_out=A, n_side=4, nz=2); mb.solve(); sb = P.snapshot(mb, JM)
fig = plt.figure(figsize=(3.1, 5.6))
ax = fig.add_axes([0.0, 0.02, 0.50, 0.96]); P.render(ax, sb, None, scale=0, azim=AZ, elev=EL, lw=0.03)
axp = fig.add_axes([0.55, 0.55, 0.42, 0.40]); axp.set_aspect('equal')
_, v = JM.octagon(1); v = np.array(v + [v[0]]); axp.plot(v[:, 0], v[:, 1], color='#000000', lw=1.6)
axp.add_patch(plt.Rectangle((-27, -27), 54, 54, fill=False, lw=0.6, ls='--', ec='#777777'))
for i, (x, y) in enumerate(mb.colxy):
    b, d = JM.col_b(0), JM.col_d(0); w_, h_ = (b, d) if i < 4 else (d, b)
    axp.add_patch(plt.Rectangle((x-w_/2, y-h_/2), w_, h_, fc='#000000' if i < 4 else '#999999', ec='none'))
for sx in (-1, 1):
    for sy in (-1, 1):
        axp.plot([sx*JM.BF/2, sx*JM.XC], [sy*JM.YV, sy*JM.YV], color='#000000', lw=1.0)
axp.annotate('', xy=(-31, -31), xytext=(-22, -31), arrowprops=dict(arrowstyle='<-', lw=0.6)); axp.text(-26.5, -36, 'wind', ha='center', fontsize=6)
axp.set_xlim(-33, 30); axp.set_ylim(-38, 30); axp.axis('off'); axp.set_title('plan at the base', fontsize=6.5)
P.triad(fig, AZ, EL, x=0.06, y=0.06)
P.stateblock(fig, ['OpenSees 3.8  Jin Mao-3D', f'core: {len(mb.shell)} ShellMITC4', f'columns: {JM.NST*8} beam-column',
                   f'outriggers: {len(mb.truss)} truss', f'{mb.ndof()} equations', 'as-built storeys 25, 52, 86'], x=0.56, y=0.30)
save(fig, 'fig22_a')

# (b) lateral displacement of five designs
SC = 25
fig = plt.figure(figsize=(6.4, 4.8))
for k, (s, (st, lab)) in enumerate(zip(snaps, designs)):
    ax = fig.add_axes([0.13 + 0.175*k, 0.12, 0.19, 0.85]); P.render(ax, s, 'U1', scale=SC, vmin=0, vmax=u0, azim=AZ, elev=EL, lw=0.015)
    fig.text(0.225 + 0.175*k, 0.075, lab, fontsize=6, ha='center')
    fig.text(0.225 + 0.175*k, 0.045, ', '.join(map(str, st)) if st else '', fontsize=6, ha='center')
    fig.text(0.225 + 0.175*k, 0.015, f'J = {Js[k]/u0:.3f}', fontsize=6, ha='center')
P.legend(fig, 'U, U1 [m]', 0, u0, x=0.01, y=0.975, bh=0.022, bw=0.014); P.triad(fig, AZ, EL, x=0.03, y=0.12)
P.stateblock(fig, ['Step: wind, power law', 'Primary Var: U, U1', 'Deformation Scale', f'Factor: {SC:+.1e}'], x=0.01, y=0.42)
save(fig, 'fig22_b')

# (c) third truss with the lower two as built: 3D and continuum
T3 = R['third_sweep']; st = np.array(T3['storeys']); j3 = np.array(T3['J3d']); jc = np.array(T3['Jcont'])
fig, ax = plt.subplots(figsize=(3.1, 2.6))
def broken(x, y):
    xs, ys = [], []
    for i in range(len(x)):
        if i and x[i]-x[i-1] > 1: xs.append(np.nan); ys.append(np.nan)
        xs.append(x[i]); ys.append(y[i])
    return xs, ys
ax.plot(*broken(st, j3), color='#000000', lw=1.1, label='3D OpenSees')
ax.plot(*broken(st, jc), color='#888888', lw=1.0, ls='--', label='continuum, fitted β')
b = T3['best']; ax.plot(b[0], b[1], 'o', mfc='white', mec='#000000', ms=4.5)
ax.annotate(f'best third, storey {b[0]}', xy=(b[0], b[1]), xytext=(0.30, 0.20), textcoords='axes fraction', fontsize=6.5,
            arrowprops=dict(arrowstyle='->', lw=0.6))
ax.axvline(86, color='#888888', lw=0.8, ls=':'); ax.text(85, ax.get_ylim()[1], 'as built', fontsize=6.5, ha='right', va='top')
ax.set_xlabel('storey of third truss (lower two at 25, 52)'); ax.set_ylabel('drift ratio J'); ax.legend(fontsize=6.5, frameon=False, loc='upper center')
fig.tight_layout(); save(fig, 'fig22_c')

# (d) gap to the best design on the 3D model
fig, ax = plt.subplots(figsize=(3.1, 2.6))
keys = [('continuum_optimum', 'continuum,\nfitted β'), ('rigid_dp', 'rigid dynamic\nprogram'), ('sequential_3d', 'sequential\non 3D'), ('as_built', 'as built')]
vals = [TF[k][2] for k, _ in keys]
ax.bar(range(len(keys)), vals, 0.6, color=['#000000', '#ffffff', '#999999', '#cccccc'], edgecolor='#000000', lw=0.5, hatch=['', '///', '', '...'])
for i, v in enumerate(vals): ax.text(i, v + 0.05, f'{v:.2f}', ha='center', fontsize=6.5)
ax.set_xticks(range(len(keys))); ax.set_xticklabels([l for _, l in keys], fontsize=6.3)
ax.set_ylabel('gap to best 3D design, k = 3 [%]'); ax.set_ylim(0, max(vals)*1.3 + 0.1)
fig.tight_layout(); save(fig, 'fig22_d')
