"""Graphical abstract (Journal of Building Engineering): at least 1328 x 531 px, readable at 13 x 5 cm.
Writes graphical_abstract.pdf and graphical_abstract.png (2656 x 1062 px).  Run with the project .venv.
Panel 3 is computed here from the B72 continuum model: the middle of the three rigid outriggers is moved with
the other two at their optimum, which gives the 1 % window of 15 storeys listed in Table 3.
Panel 4 reads the cost-capped study of Section 6 from checks/costcap.json (cap 3.2)."""
import sys, pathlib, json
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'continuum'))
import model as M

ST = lambda i: int(71 - i); IX = lambda s: int(71 - s)
J3, opt = M.dp_rigid(3)                       # rigid optimum, indices
opt_st = sorted(ST(i) for i in opt)           # storeys 16, 34, 55
lo, mid, hi = opt_st
xs = np.arange(lo + 1, hi)
J = np.array([M.J([IX(lo), IX(s), IX(hi)], omega=0.0) for s in xs])
loss = 100*(J/J3 - 1)
inside = xs[loss < 1.0]; win = (inside.min(), inside.max())
CC = json.load(open(HERE / 'checks' / 'costcap.json'))['cap3.2']
cc_opt = sorted(CC['opt_resp']['storeys']); cc_srch = sorted(CC['search_resp']['storeys']); cc_gap = CC['gap_pct']

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 6.6})
W, H = 13/2.54, 5.2/2.54
fig = plt.figure(figsize=(W, H))
ACC = '#1f5fa6'

# ---- panel 1: the question
ax = fig.add_axes([0.0, 0.0, 0.175, 1.0]); ax.set_xlim(-2.6, 10); ax.set_ylim(-1.2, 12.4); ax.axis('off')
ax.text(4.2, 12.3, 'Where do $k$\noutriggers go?', ha='center', va='top', fontsize=6.6, weight='bold', linespacing=1.1)
ax.add_patch(Rectangle((4.2, 0), 1.6, 9.4, fc='#d9d9d9', ec='k', lw=0.6))           # core
for x in (1.6, 8.4): ax.plot([x, x], [0, 9.4], color='k', lw=1.4)                     # columns
for s in range(10, 72, 3): ax.plot([1.6, 1.9], [s/72*9.4]*2, color='#999999', lw=0.4)  # candidate levels
for s in opt_st:
    y = s/72*9.4
    ax.plot([1.6, 4.2], [y, y], color=ACC, lw=1.6); ax.plot([5.8, 8.4], [y, y], color=ACC, lw=1.6)
ax.plot([0.6, 9.4], [0, 0], color='k', lw=0.8)
ax.text(4.2, -0.9, '$N$ admissible storeys', ha='center', fontsize=5.8)
for y in (2.5, 5, 7.5): ax.add_patch(FancyArrowPatch((-1.4, y), (1.2, y), arrowstyle='-|>', mutation_scale=5, lw=0.6, color='#555555'))
ax.text(-0.3, 8.3, 'wind', ha='center', fontsize=5.8, color='#555555')

# ---- panel 2: the exact method
ax = fig.add_axes([0.185, 0.0, 0.25, 1.0]); ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis('off')
ax.text(5, 9.9, 'Exact for rigid\noutriggers', ha='center', va='top', fontsize=6.6, weight='bold', linespacing=1.1)
ax.text(5, 7.55, r'$\Delta u=\sum_{p}\varphi(i_{p-1},i_p)$', ha='center', fontsize=7.6)
ax.text(5, 6.95, 'a sum over consecutive\noutriggers only', ha='center', va='top', fontsize=6.2, linespacing=1.1)
cols = [1.2, 3.6, 6.0, 8.4]; rows = [1.9, 2.8, 3.7, 4.6]
for c in cols[1:]:
    for r in rows: ax.plot(c, r, 'o', ms=2.2, color='#888888')
ax.plot(cols[0], 1.9, 'o', ms=3, color='k'); ax.text(cols[0], 1.25, 'base', ha='center', fontsize=5.8)
path = [(cols[0], 1.9), (cols[1], 2.8), (cols[2], 3.7), (cols[3], 4.6)]
for (a, b), (c, d) in zip(path[:-1], path[1:]):
    ax.add_patch(FancyArrowPatch((a, b), (c, d), arrowstyle='-|>', mutation_scale=6, lw=1.2, color=ACC))
ax.text(5, 0.15, 'dynamic programming,\n$O(N^2k)$ operations', ha='center', va='bottom', fontsize=6.2, color=ACC, linespacing=1.1)

# ---- panel 3: what it measures
ax = fig.add_axes([0.505, 0.36, 0.20, 0.40])
ax.plot(xs, loss, color='k', lw=1.0)
ax.axhspan(0, 1, color='#cfe0f3', lw=0)
ax.axvspan(win[0], win[1], ymax=1/6, color=ACC, alpha=0.35, lw=0)
ax.set_ylim(0, 6); ax.set_xlim(lo, hi)
ax.set_xlabel('storey of the middle outrigger', fontsize=6); ax.set_ylabel('drift loss [%]', fontsize=6)
ax.tick_params(labelsize=5.6, length=2)
ax.text((lo + hi)/2, 3.4, f'{win[1]-win[0]+1} storeys\nwithin 1 %', ha='center', fontsize=6, color=ACC)
fig.text(0.59, 0.975, 'Flat optimum,\npriced exactly', ha='center', va='top', fontsize=6.6, weight='bold', linespacing=1.1)
fig.text(0.59, 0.015, 'as-built towers lose 1.4 to 1.8 %;\n3D shell models agree within 0.1 %', ha='center', va='bottom', fontsize=5.8)

# ---- panel 4: the limit, sizes chosen with levels under a cost cap
ax = fig.add_axes([0.745, 0.0, 0.255, 1.0]); ax.set_xlim(-0.6, 10.6); ax.set_ylim(-1.2, 12.4); ax.axis('off')
ax.text(5, 12.3, 'Limit: sizes chosen\nunder a cost cap', ha='center', va='top', fontsize=6.6, weight='bold', linespacing=1.1)
for x0, sts, lw, top, lab in [(0.2, cc_opt, 1.6, 'two standard', 'enumerated\noptimum'), (5.8, cc_srch, 3.4, 'one heavy', 'greedy search\nstops here')]:
    ax.add_patch(Rectangle((x0 + 1.5, 1.6), 1.0, 7.0, fc='#d9d9d9', ec='k', lw=0.5))
    for x in (x0, x0 + 4.0): ax.plot([x, x], [1.6, 8.6], color='k', lw=1.0)
    for st in sts:
        y = 1.6 + st/72*7.0; ax.plot([x0, x0 + 4.0], [y, y], color=ACC, lw=lw, solid_capstyle='butt')
    ax.plot([x0 - 0.3, x0 + 4.3], [1.6, 1.6], color='k', lw=0.7)
    ax.text(x0 + 2.0, 8.9, top, ha='center', va='bottom', fontsize=5.8)
    ax.text(x0 + 2.0, 1.3, lab, ha='center', va='top', fontsize=5.8, linespacing=1.05)
ax.text(7.6, -1.05, f'+{cc_gap:.1f} % drift', ha='center', va='bottom', fontsize=6.4, color=ACC, weight='bold')
fig.lines.append(plt.Line2D([0.737, 0.737], [0.06, 0.94], transform=fig.transFigure, color='#999999', lw=0.4))

fig.savefig(HERE / 'graphical_abstract.pdf'); fig.savefig(HERE / 'graphical_abstract.png', dpi=520)
print('optimum storeys', opt_st, 'J', round(J3, 4), 'window', win, 'width', win[1]-win[0]+1)
print('cost cap 3.2: optimum', cc_opt, 'search', cc_srch, 'gap %', round(cc_gap, 2))
