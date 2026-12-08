"""Graphical abstract (Journal of Building Engineering): at least 1328 x 531 px, readable at 13 x 5 cm.
Writes graphical_abstract.pdf and graphical_abstract.png (2656 x 1062 px).  Run with the project .venv.
Panel 3 is computed here from the B72 continuum model: the middle of the three rigid outriggers is moved with
the other two at their optimum, which gives the 1 % window of 15 storeys listed in Table 3."""
import sys, pathlib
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

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 6.6})
W, H = 13/2.54, 5.2/2.54
fig = plt.figure(figsize=(W, H))
ACC = '#1f5fa6'

# ---- panel 1: the question
ax = fig.add_axes([0.0, 0.0, 0.25, 1.0]); ax.set_xlim(-1.0, 10); ax.set_ylim(-1.2, 12.4); ax.axis('off')
ax.text(5.4, 12.3, 'Where should\n$k$ outriggers go?', ha='center', va='top', fontsize=7, weight='bold', linespacing=1.1)
ax.add_patch(Rectangle((4.2, 0), 1.6, 9.4, fc='#d9d9d9', ec='k', lw=0.6))           # core
for x in (1.6, 8.4): ax.plot([x, x], [0, 9.4], color='k', lw=1.4)                     # columns
for s in range(10, 72, 3): ax.plot([1.6, 1.9], [s/72*9.4]*2, color='#999999', lw=0.4)  # candidate levels
for s in opt_st:
    y = s/72*9.4
    ax.plot([1.6, 4.2], [y, y], color=ACC, lw=1.6); ax.plot([5.8, 8.4], [y, y], color=ACC, lw=1.6)
ax.plot([0, 10], [0, 0], color='k', lw=0.8)
ax.text(5, -0.8, '$N$ admissible storeys', ha='center', fontsize=6.2)
for y in (2.5, 5, 7.5): ax.add_patch(FancyArrowPatch((0.1, y), (1.3, y), arrowstyle='-|>', mutation_scale=5, lw=0.6, color='#555555'))
ax.text(0.6, 8.3, 'wind', ha='center', fontsize=5.8, color='#555555')

# ---- panel 2: the exact method
ax = fig.add_axes([0.26, 0.0, 0.36, 1.0]); ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis('off')
ax.text(5, 9.6, 'Exact for rigid outriggers', ha='center', va='top', fontsize=7, weight='bold')
ax.text(5, 8.2, r'$\Delta u=\sum_{p}\varphi(i_{p-1},i_p)$', ha='center', fontsize=8)
ax.text(5, 7.1, 'a sum over consecutive outriggers only', ha='center', fontsize=6.2)
cols = [1.2, 3.6, 6.0, 8.4]; rows = [2.0, 3.2, 4.4, 5.6]
for c in cols[1:]:
    for r in rows: ax.plot(c, r, 'o', ms=2.2, color='#888888')
ax.plot(cols[0], 2.0, 'o', ms=3, color='k'); ax.text(cols[0], 1.3, 'base', ha='center', fontsize=5.8)
path = [(cols[0], 2.0), (cols[1], 2.0 + 1.2), (cols[2], 2.0 + 2.4), (cols[3], 2.0 + 3.6)]
for (a, b), (c, d) in zip(path[:-1], path[1:]):
    ax.add_patch(FancyArrowPatch((a, b), (c, d), arrowstyle='-|>', mutation_scale=6, lw=1.2, color=ACC))
ax.text(5, 0.5, 'dynamic programming, $O(N^2k)$', ha='center', fontsize=6.6, color=ACC)

# ---- panel 3: what it measures
ax = fig.add_axes([0.715, 0.36, 0.265, 0.46])
ax.plot(xs, loss, color='k', lw=1.0)
ax.axhspan(0, 1, color='#cfe0f3', lw=0)
ax.axvspan(win[0], win[1], ymax=1/6, color=ACC, alpha=0.35, lw=0)
ax.set_ylim(0, 6); ax.set_xlim(lo, hi)
ax.set_xlabel('storey of the middle outrigger', fontsize=6); ax.set_ylabel('drift loss [%]', fontsize=6)
ax.tick_params(labelsize=5.6, length=2)
ax.text(hi - 1, 4.6, f'{win[1]-win[0]+1} storeys\nwithin 1 %', ha='right', fontsize=6, color=ACC)
fig.text(0.845, 0.95, 'Flat optimum, priced exactly', ha='center', va='top', fontsize=6.6, weight='bold')
fig.text(0.85, 0.015, 'as-built towers lose 1.4 to 1.8 %;\n3D shell models agree within 0.1 %', ha='center', va='bottom', fontsize=5.8)

fig.savefig(HERE / 'graphical_abstract.pdf'); fig.savefig(HERE / 'graphical_abstract.png', dpi=520)
print('optimum storeys', opt_st, 'J', round(J3, 4), 'window', win, 'width', win[1]-win[0]+1)
