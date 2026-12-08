"""Figures for the second 3D model (realistic proportions): fig21_a-d.  Needs results_tower.json."""
import json, pathlib
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tower3d as T, abaqus_plot as P
HERE = pathlib.Path(__file__).parent; OUT = HERE.parent / 'figures'; OUT.mkdir(exist_ok=True)
R = json.load(open(HERE / 'results_tower.json'))
A = R['sizes']['realistic']; re = R['realistic']
AZ, EL = -58, 18
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7})


def save(fig, name):
    fig.savefig(OUT / f'{name}.png', dpi=400); fig.savefig(OUT / f'{name}.pdf'); plt.close(fig); print('wrote', name)


single = int(np.argmin(re['singles_3d'])); single_st = [71 - single]
pair = sorted(re['best_pair_3d'][0]); trip = sorted(R['triples']['best_3d'][0]); quad = sorted(R['k4']['swap'][0])
designs = [([], 'no outrigger'), (single_st, f'storey {single_st[0]}'), (pair, 'storeys ' + ', '.join(map(str, pair))),
           (trip, 'storeys ' + ', '.join(map(str, trip))), (quad, 'storeys ' + ', '.join(map(str, quad)))]
snaps = []; Js = []
for st, lab in designs:
    m = T.Tower(st, A_out=A); u = m.solve(); snaps.append(P.snapshot(m, T)); Js.append(u)
u0 = Js[0]; nd = m.ndof(); nshell = len(m.shell); ntr = len(m.truss)

# (a) mesh with the best pair, and the plan
mp = T.Tower(pair, A_out=A); mp.solve(); sp = P.snapshot(mp, T)
fig = plt.figure(figsize=(3.1, 5.6))
ax = fig.add_axes([0.0, 0.02, 0.50, 0.96]); P.render(ax, sp, None, scale=0, azim=AZ, elev=EL, lw=0.04)
axp = fig.add_axes([0.55, 0.55, 0.42, 0.40]); axp.set_aspect('equal')
axp.add_patch(plt.Rectangle((-22.5, -22.5), 45, 45, fill=False, lw=0.6, ls='--', ec='#777777'))
axp.add_patch(plt.Rectangle((-T.BC/2, -T.BC/2), T.BC, T.BC, fill=False, lw=1.6, ec='#000000'))
for i, (x, y) in enumerate(mp.colxy):
    axp.add_patch(plt.Rectangle((x-1.25, y-1.25), 2.5, 2.5, fc='#000000' if i < 4 else '#999999', ec='none'))
for sx in (-1, 1):
    for sy in (-1, 1):
        axp.plot([sx*T.BC/2, sx*T.XC], [sy*T.YC, sy*T.YC], color='#000000', lw=1.0)
axp.annotate('', xy=(-26, -27), xytext=(-18, -27), arrowprops=dict(arrowstyle='<-', lw=0.6)); axp.text(-22, -31, 'wind', ha='center', fontsize=6)
axp.set_xlim(-28, 28); axp.set_ylim(-33, 26); axp.axis('off'); axp.set_title('plan, 45 m x 45 m', fontsize=6.5)
P.triad(fig, AZ, EL, x=0.06, y=0.06)
P.stateblock(fig, ['OpenSees 3.8  tower-3D', f'core: {nshell} ShellMITC4', f'columns: {T.NST*8} beam-column', f'outriggers: {len(mp.truss)} truss',
                   f'{mp.ndof()} equations', f'alpha = {T.ALPHA:.2f}'], x=0.56, y=0.30)
save(fig, 'fig21_a')

# (b) lateral displacement of five designs at a common scale
SC = 120
fig = plt.figure(figsize=(6.4, 4.6))
for k, (s, (st, lab)) in enumerate(zip(snaps, designs)):
    ax = fig.add_axes([0.13 + 0.175*k, 0.10, 0.19, 0.86]); P.render(ax, s, 'U1', scale=SC, vmin=0, vmax=u0, azim=AZ, elev=EL, lw=0.02)
    fig.text(0.225 + 0.175*k, 0.055, lab, fontsize=6, ha='center'); fig.text(0.225 + 0.175*k, 0.025, f'J = {Js[k]/u0:.3f}', fontsize=6, ha='center')
P.legend(fig, 'U, U1 [m]', 0, u0, x=0.01, y=0.975, bh=0.022, bw=0.014); P.triad(fig, AZ, EL, x=0.03, y=0.10)
P.stateblock(fig, ['Step: wind, uniform', 'Primary Var: U, U1', 'Deformation Scale', f'Factor: {SC:+.1e}'], x=0.01, y=0.40)
save(fig, 'fig21_b')

# (c) 3D against continuum, all pairs, two truss sizes
fig, ax = plt.subplots(figsize=(3.1, 2.9))
for name, mk, col in (('heavy', 'o', '#bbbbbb'), ('realistic', 's', '#444444')):
    r = R[name]
    ax.scatter(r['pairs_cont'], r['pairs_3d'], s=1.2, marker=mk, color=col, lw=0,
               label=f"{'heavy' if name == 'heavy' else 'realistic'} trusses, beta = {r['beta_fit']:.2f}, r = {r['pearson']:.4f}")
lo = min(min(R[n]['pairs_3d']) for n in ('heavy', 'realistic')); hi = max(max(R[n]['pairs_3d']) for n in ('heavy', 'realistic'))
ax.plot([lo*0.97, hi*1.02], [lo*0.97, hi*1.02], color='#444444', lw=0.6)
ax.set_xlabel('drift ratio J, continuum'); ax.set_ylabel('drift ratio J, 3D OpenSees'); ax.legend(fontsize=5.8, frameon=False, markerscale=4, loc='upper left')
fig.tight_layout(); save(fig, 'fig21_c')

# (d) gap to the best design on the 3D model, by how the levels were chosen
fig, ax = plt.subplots(figsize=(3.1, 2.6))
rows = [('continuum, fitted beta', [re['cont_pair'][2], R['triples']['cont'][2], R['k4']['cont'][2]]),
        ('rigid dynamic program', [re['rigid_dp_pair'][2], R['triples']['rigid_dp'][2], R['k4']['rigid_dp'][2]]),
        ('sequential on 3D model', [re['sequential_pair'][2], np.nan, np.nan])]
x = np.arange(3); w = 0.26
for i, ((lab, v), hatch, fc) in enumerate(zip(rows, ['', '///', ''], ['#000000', '#ffffff', '#999999'])):
    ax.bar(x + (i-1)*w, np.nan_to_num(v), w*0.9, color=fc, edgecolor='#000000', lw=0.5, hatch=hatch, label=lab)
    for xi, vi in zip(x + (i-1)*w, v):
        if not np.isnan(vi): ax.text(xi, vi + 0.03, f'{vi:.2f}', ha='center', fontsize=5.5)
ax.set_xticks(x); ax.set_xticklabels(['k = 2\n(enumerated)', 'k = 3\n(enumerated)', 'k = 4\n(one-swap)'])
ax.set_ylabel('gap to best 3D design [%]'); ax.legend(fontsize=6, frameon=False, loc='upper right')
ax.set_ylim(0, max(np.nanmax(v) for _, v in rows)*1.35)
fig.tight_layout(); save(fig, 'fig21_d')
