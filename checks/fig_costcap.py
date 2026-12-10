"""Figure panels for the cost-cap section: fig23_a..c (the two designs) and fig24_a..c (how the search behaves).
Needs costcap.json (check_costcap.py) and, for fig24_c, opensees/results_costcap.json."""
import sys, json, pathlib
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'continuum'))
from figstyle import *
import model as M
import matplotlib.patches as mpatches
OUT = str(HERE.parent / 'figures'); pathlib.Path(OUT).mkdir(exist_ok=True)
R = json.load(open(HERE / 'costcap.json'))
OPT = [tuple(p) for p in R['cap3.2']['opt']]; TRAP = [tuple(p) for p in R['cap3.2']['search']['design']]
ST = lambda a: 71 - a
NAMES = ['light', 'standard', 'heavy']
PROF = {}
for name, dz, col, ls in [('no outrigger', [], C['none'], ':'), ('optimum', OPT, C['ink'], '-'), ('search result', TRAP, C['ink2'], '--')]:
    PROF[name] = M.deflection_profile([a for a, _ in dz], 0.15, 'uniform', [c for _, c in dz] if dz else None, npts=721) + (col, ls)


def fig23_a():
    fig = plt.figure(figsize=(3.1, 3.0)); ax = fig.add_subplot(111); ax.grid(False); ax.set_xticks([]); ax.set_yticks([])
    for s in ['left', 'bottom']: ax.spines[s].set_visible(False)
    for xo, dz, col, lab, key in [(0, OPT, C['ink'], 'enumerated\noptimum', 'J_opt'), (3.0, TRAP, C['ink2'], 'greedy and\nlocal search', None)]:
        Jv = R['cap3.2']['J_opt'] if key else R['cap3.2']['search']['J']
        ax.add_patch(mpatches.Rectangle((xo-0.05, 0), 0.1, M.H, fc='#eeeeee', ec='none'))
        for sx in (-0.3, 0.3): ax.plot([xo+sx, xo+sx], [0, M.H], color=C['ink2'], lw=1)
        ax.add_patch(mpatches.Rectangle((xo-0.33, 43*M.HST), 0.66, 8*M.HST, fc='#e6e6e6', ec=C['ink2'], lw=0.4, hatch='///'))
        for a, c in dz:
            ax.plot([xo-0.3, xo+0.3], [M.Z_CAND[a]]*2, color=col, lw=[1.5, 3, 5][c], solid_capstyle='butt')
            ax.text(xo+0.36, M.Z_CAND[a], f'{NAMES[c]},\nstorey {ST(a)}', fontsize=7, va='center', color=col, linespacing=0.95)
        ax.plot([xo-0.36, xo+0.36], [0, 0], color=C['ink'], lw=1.2)
        cost = sum(M.CLASS_COST[c] for _, c in dz)
        ax.text(xo, -18, f'{lab}\ncost {cost:.1f} of 3.2\n$J$ = {Jv:.4f}', ha='center', va='top', fontsize=7.3, color=col)
    ax.set_xlim(-0.85, 4.6); ax.set_ylim(-140, M.H+10)
    save(fig, 'fig23_a', OUT)


def fig23_b():
    fig = plt.figure(figsize=(3.1, 3.0)); ax = fig.add_subplot(111)
    for name, (z, y, Mc, Mo, D, D0, col, ls) in PROF.items():
        ax.plot(Mc/1e6, z, color=col, ls=ls, label=f'{name}, base {Mc[0]/1e6:.0f}')
    ax.axvline(0, color='#888888', lw=0.6)
    ax.set_xlabel('core moment [MN m]'); ax.set_ylabel('height above base [m]'); ax.set_xlim(-130, 1000); ax.set_ylim(0, 330)
    ax.set_yticks([0, 50, 100, 150, 200, 250])
    ax.legend(loc='upper right', fontsize=7.3, handlelength=1.6, frameon=True, framealpha=0.92, edgecolor='none', borderaxespad=0.2)
    save(fig, 'fig23_b', OUT)


def fig23_c():
    fig = plt.figure(figsize=(3.1, 3.0)); ax = fig.add_subplot(111)
    for name, (z, y, Mc, Mo, D, D0, col, ls) in PROF.items():
        zs = np.arange(0, M.H+0.1, M.HST); idr = np.diff(np.interp(zs, z, y))/M.HST*100
        ax.plot(idr, zs[1:], color=col, ls=ls, lw=1.1, drawstyle='steps-post', label=name if name == 'no outrigger' else f'{name}, peak {idr.max():.3f} %')
    ax.set_xlabel('inter-storey drift ratio [%]'); ax.set_ylabel('height above base [m]'); ax.set_xlim(0, 0.2); ax.set_ylim(0, 330)
    ax.set_yticks([0, 50, 100, 150, 200, 250])
    ax.legend(loc='upper left', fontsize=7.3, handlelength=1.6, frameon=True, framealpha=0.92, edgecolor='none', borderaxespad=0.2)
    save(fig, 'fig23_c', OUT)


def fig24_a():
    fig = plt.figure(figsize=(3.1, 2.9)); ax = fig.add_subplot(111)
    for f, ls, mk, col in [(0.0, '-', 'o', C['ink']), (0.5, '--', 's', C['ink2']), (1.0, ':', '^', '#888888')]:
        p = [q for q in R['map'] if q['f'] == f]
        ax.plot([q['cap'] for q in p], [max(q['gap_pct'], 0) for q in p], ls=ls, marker=mk, ms=3, lw=1.1, color=col, label=f'largest gain, fixed cost {f:g}')
    p = [q for q in R['map'] if q['f'] == 0.0]
    ax.plot([q['cap'] for q in p], [max(q['gap_ratio_pct'], 0) for q in p], ls='-', marker='o', ms=3, mfc='white', lw=0.7, color='#888888', label='gain per cost, fixed cost 0', zorder=1)
    ax.set_xlabel('cost cap'); ax.set_ylabel('gap of the search to the optimum [%]'); ax.set_ylim(-0.3, 10.2); ax.set_yticks(range(0, 8, 2))
    ax.legend(loc='upper left', fontsize=7, handlelength=2.2, ncol=1, borderaxespad=0.2)
    save(fig, 'fig24_a', OUT)


def fig24_b():
    fig = plt.figure(figsize=(3.1, 2.9)); ax = fig.add_subplot(111)
    key = lambda d: tuple(tuple(p) for p in d)
    ends = [(key(R['cap3.2']['opt']), 'optimum'), (key(R['cap3.2']['search']['design']), 'one heavy')]
    sets = [('continuum', {key(e[0]): e[2] for e in R['basins_all_starts']['ends']}, R['basins_all_starts']['starts'], SEQ[2], '')]
    if 'shell3d' in R:
        ends3 = [(key(R['shell3d']['opt']), 'optimum'), (key(R['shell3d']['search']['design']), 'one heavy')]
        sets.append(('shell model', {key(e[0]): e[2] for e in R['shell3d']['basins_all_starts']}, R['shell3d']['states'], SEQ[4], '///'))
    w = 0.38
    for s, (lab, tab, n, col, hat) in enumerate(sets):
        e = ends if s == 0 else ends3
        v = [100*tab.get(e[0][0], 0)/n, 100*tab.get(e[1][0], 0)/n]; v.append(100 - sum(v))
        b = ax.bar(np.arange(3) + (s-0.5)*w*(len(sets) > 1), v, w, color=col, ec=C['ink'], lw=0.5, hatch=hat, label=lab)
        for x, y in zip(b, v): ax.text(x.get_x()+w/2, y+1.2, f'{y:.0f}' if y >= 1 else f'{y:.1f}', ha='center', fontsize=7.3)
    ax.set_xticks(range(3)); ax.set_xticklabels(['optimum', 'one heavy\noutrigger', 'three light\noutriggers']); ax.set_ylabel('share of all feasible starts [%]'); ax.set_ylim(0, 100)
    ax.legend(loc='upper left', fontsize=7.5)
    save(fig, 'fig24_b', OUT)


def fig24_c():
    p3 = HERE.parent / 'opensees' / 'results_costcap.json'
    if not p3.exists(): return
    S3 = json.load(open(p3)); sys.path.insert(0, str(HERE)); import check_costcap as CC
    _, _, _, D, Jc = CC.enumerate_all(3.2, keep=True); tab = {tuple(sorted(d)): v for d, v in zip(D, Jc)}
    x = np.array([tab[tuple(sorted(tuple(p) for p in d))] for d in S3['designs']]); y = np.array(S3['J'])
    fig = plt.figure(figsize=(3.1, 2.9)); ax = fig.add_subplot(111)
    ax.plot(x, y, '.', ms=1.2, color='#999999', rasterized=True, zorder=1)
    lo, hi = min(x.min(), y.min()) - 0.01, 0.75
    ax.plot([lo, hi], [lo, hi], color=C['ink'], lw=0.6)
    for d, mk, lab in [(R['shell3d']['opt'], 'o', 'optimum'), (R['shell3d']['search']['design'], 's', 'search result')]:
        k = tuple(sorted(tuple(p) for p in d)); i = [tuple(sorted(tuple(p) for p in q)) for q in S3['designs']].index(k)
        ax.plot(x[i], y[i], mk, ms=5.5, mfc='white', mec=C['ink'], mew=1.2, label=lab, zorder=3)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_xlabel('drift ratio, continuum model'); ax.set_ylabel('drift ratio, shell model')
    ax.legend(loc='upper left', fontsize=7.5)
    ax.text(0.97, 0.05, f'{len(x):,} designs\n$r$ = {np.corrcoef(x, y)[0, 1]:.4f}'.replace(',', ' '), transform=ax.transAxes, ha='right', fontsize=7.5)
    fig.savefig(OUT + '/fig24_c.pdf', bbox_inches='tight', pad_inches=0.02, dpi=400); fig.savefig(OUT + '/fig24_c.png', bbox_inches='tight', pad_inches=0.02); plt.close(fig); print('saved fig24_c', np.corrcoef(x, y)[0, 1])


if __name__ == '__main__':
    for f in (fig23_a, fig23_b, fig23_c, fig24_a, fig24_b, fig24_c): f()
