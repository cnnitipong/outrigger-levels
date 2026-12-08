"""Figures for the 3D OpenSees study (Abaqus/Viewer-style contours + verification charts).
Run after study.py and verify.py:  python make_plots.py"""
import json, pathlib, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
import b72_3d as B, abaqus_plot as P
HERE = pathlib.Path(__file__).parent; OUT = HERE.parent / 'figures'; OUT.mkdir(exist_ok=True)
R = json.load(open(HERE / 'results_3d.json')); V = json.load(open(HERE / 'verify_3d.json'))
ST = lambda i: int(71 - i)
A_std = R['A_std']; pair = sorted(ST(i) for i in R['standard']['best_pair_3d'][0])
NX, NZ = 8, 4; AZ, EL = -58, 18
def save(fig, name):
    fig.savefig(OUT / f'{name}.png', dpi=400); fig.savefig(OUT / f'{name}.pdf'); plt.close(fig); print('wrote', name)

m0 = B.Model(nx=NX, nz=NZ); u0 = m0.solve(); s0 = P.snapshot(m0); ndof = m0.ndof()
m1 = B.Model(pair, A_out=A_std, nx=NX, nz=NZ); u1 = m1.solve(); s1 = P.snapshot(m1)
nshell, ncol, ntr = len(m1.shell), B.NST*4, len(m1.truss)

# ---- (a) mesh: whole model and a zoom on the lower outrigger
fig = plt.figure(figsize=(3.1, 5.6))
ax = fig.add_axes([0.0, 0.02, 0.42, 0.96]); P.render(ax, s1, None, scale=0, azim=AZ, elev=EL, lw=0.05)
ax = fig.add_axes([0.40, 0.30, 0.60, 0.66]); zc = pair[0]*B.HST; P.render(ax, s1, None, scale=0, azim=AZ, elev=EL, zlim=(zc-17.5, zc+17.5), lw=0.25)
P.triad(fig, AZ, EL, x=0.50, y=0.20)
P.stateblock(fig, [f'OpenSees 3.8  B72-3D', f'core: {nshell} ShellMITC4', f'columns: {ncol} beam-column', f'outriggers: {ntr} truss', f'{ndof} equations'], x=0.44, y=0.03)
save(fig, 'fig18_a')

# ---- (b) lateral displacement, bare core and optimal pair, common scale
SC = 60
fig = plt.figure(figsize=(3.1, 5.6))
for k, (s, lab) in enumerate([(s0, 'no outrigger'), (s1, f'storeys {pair[0]}, {pair[1]}')]):
    ax = fig.add_axes([0.30+0.34*k, 0.05, 0.36, 0.93]); P.render(ax, s, 'U1', scale=SC, vmin=0, vmax=u0, azim=AZ, elev=EL, lw=0.03)
    fig.text(0.48+0.34*k, 0.035, lab, fontsize=6.5, ha='center')
P.legend(fig, 'U, U1 [m]', 0, u0, x=0.015, y=0.975); P.triad(fig, AZ, EL, x=0.07, y=0.12)
P.stateblock(fig, ['Step: wind, uniform', 'Primary Var: U, U1', f'Deformation Scale', f'Factor: {SC:+.1e}'], x=0.015, y=0.60)
save(fig, 'fig18_b')

# ---- (c) vertical stress in the core walls and columns, bare core and optimal pair
vals = [q[2]['S33'] for q in s0['quads']]; vm = max(abs(min(vals)), abs(max(vals)))
fig = plt.figure(figsize=(3.1, 5.6))
for k, (s, lab) in enumerate([(s0, 'no outrigger'), (s1, f'storeys {pair[0]}, {pair[1]}')]):
    ax = fig.add_axes([0.30+0.34*k, 0.05, 0.36, 0.93]); P.render(ax, s, 'S33', scale=0, vmin=-vm, vmax=vm, azim=AZ, elev=EL, lw=0.03, truss_grey=True)
    fig.text(0.48+0.34*k, 0.035, lab, fontsize=6.5, ha='center')
P.legend(fig, 'S, S33 [MPa]', -vm, vm, x=0.015, y=0.975, unit_scale=1e-6); P.triad(fig, AZ, EL, x=0.07, y=0.12)
P.stateblock(fig, ['Step: wind, uniform', 'Primary Var: S, S33', '(vertical stress,', 'concrete members)'], x=0.015, y=0.60)
save(fig, 'fig18_c')

# ---- (d) zoom: wall stress and truss forces at the lower outrigger
fig = plt.figure(figsize=(3.1, 3.3))
ax = fig.add_axes([0.26, 0.02, 0.74, 0.96])
zl = (zc-21, zc+21); sub = [q[2]['S33'] for q in s1['quads'] if zl[0] <= q[0][:, 2].min() and q[0][:, 2].max() <= zl[1]]
tmax = max(abs(L[2]['S33']) for L in s1['lines'] if L[3] < 1.0 and zl[0] <= L[0][:, 2].min() and L[0][:, 2].max() <= zl[1])
vz = P.sym_range(s1, 'S33', zl); v = P.render(ax, s1, 'S33', scale=0, vmin=-vz, vmax=vz, azim=AZ, elev=EL, zlim=zl, lw=0.2, truss_range=(-tmax, tmax))
P.legend(fig, 'S, S33 [MPa]', *v, x=0.012, y=0.97, unit_scale=1e-6, bh=0.026, bw=0.028, fs=6)
P.legend(fig, 'truss, S11 [MPa]', -tmax, tmax, cmap='div', x=0.012, y=0.555, unit_scale=1e-6, bh=0.026, bw=0.028, fs=6)
tf = m1.truss_forces(); dmax = max(abs(f) for k_, s_, f in tf if k_ == 'diag' and s_ == pair[0]); cmax = max(abs(f) for k_, s_, f in tf if k_ == 'chord' and s_ == pair[0])
P.stateblock(fig, [f'truss at storey {pair[0]}:', f'diagonals {dmax/1e6:.2f} MN', f'chords {cmax/1e6:.2f} MN'], x=0.012, y=0.03, fs=6)
save(fig, 'fig18_d')

# ================= verification charts (greyscale, paper style)
plt.rcParams.update({'font.size': 9, 'axes.linewidth': 0.6, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8, 'font.family': 'DejaVu Sans'})
c = V['convergence']; ref = c[-1]
fig, ax = plt.subplots(figsize=(3.1, 2.9))
n = [x['ndof'] for x in c[:-1]]
ax.loglog(n, [abs(x['u0']/ref['u0']-1)*100 for x in c[:-1]], 'o-', color='k', ms=4, lw=1, label='top drift, no outrigger')
ax.loglog(n, [abs(x['J_pair']/ref['J_pair']-1)*100 for x in c[:-1]], 's--', color='0.45', ms=4, lw=1, label='drift ratio J, two outriggers')
for x in c[:-1]: ax.annotate(f"{x['nx']}x{x['nz']}", (x['ndof'], abs(x['J_pair']/ref['J_pair']-1)*100), textcoords='offset points', xytext=(3, 4), fontsize=7)
ax.set_xlabel('equations'); ax.set_ylabel('difference from finest mesh [%]'); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_xticks([3e3, 1e4, 3e4, 1e5]); ax.set_xticklabels(['3k', '10k', '30k', '100k']); ax.legend(frameon=False, loc='lower left'); ax.grid(True, which='major', lw=0.3, color='0.85')
fig.tight_layout(); save(fig, 'fig19_a')

fig, ax = plt.subplots(figsize=(3.1, 2.9))
for name, mk, col in [('stiff', 'o', '0.6'), ('standard', 's', 'k')]:
    r = R[name]; x = np.array(r['pairs_cont']); y = np.array(r['pairs_3d'])
    ax.plot(x, y, mk, ms=1.5, color=col, alpha=0.6, mew=0, label=f"{name} trusses, r = {np.corrcoef(x, y)[0, 1]:.4f}", rasterized=True)
lo, hi = ax.get_xlim(); ax.plot([lo, hi], [lo, hi], '-', color='0.3', lw=0.6)
ax.set_xlabel('drift ratio J, continuum'); ax.set_ylabel('drift ratio J, 3D OpenSees'); ax.legend(frameon=False, loc='upper left', markerscale=3)
fig.tight_layout(); save(fig, 'fig19_b')

fig, ax = plt.subplots(figsize=(3.1, 2.9))
r = R['standard']; y = np.sort(np.array(r['pairs_3d'])); best = y[0]
ax.plot(np.arange(1, len(y)+1), (y/best-1)*100, '-', color='k', lw=1)
for key, lab, mk in [('dp_pair', 'rigid dynamic program', 'o'), ('cont_pair', 'continuum optimum', 's'), ('greedy_pair_3d', 'sequential (greedy)', '^')]:
    g = r[key][2]; rank = int((np.array(r['pairs_3d']) < r[key][1]-1e-12).sum())+1
    ax.plot(rank, max(g, 0), mk, ms=6, mfc='w', mec='k', label=f'{lab}: {g:.2f} %')
ax.set_xscale('log'); ax.set_xlabel(f'rank among {len(y)} pairs, 3D model'); ax.set_ylabel('gap to 3D optimum [%]'); ax.set_ylim(-0.3, 12); ax.legend(frameon=False, loc='upper left')
fig.tight_layout(); save(fig, 'fig19_c')
