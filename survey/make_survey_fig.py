"""Figure for the tower survey (greyscale, paper style). Uses towers with tier == 'verified'."""
import json, pathlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).parent; OUT = HERE.parent / 'figures'; OUT.mkdir(exist_ok=True)
R = [r for r in json.load(open(HERE / 'survey_results.json')) if r['tier'] == 'verified']
plt.rcParams.update({'font.size': 9, 'axes.linewidth': 0.6, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8, 'font.family': 'DejaVu Sans'})
names = [r['name'].replace(', Hong Kong', '') for r in R]
fig, ax = plt.subplots(figsize=(3.1, 3.3))
for x, r in enumerate(R):
    ax.plot([x, x], [0, 1], color='0.8', lw=6, solid_capstyle='butt', zorder=1)
    for lo, hi, md in zip(r['opt_rel_min'], r['opt_rel_max'], r['opt_rel_median']):
        ax.add_patch(plt.Rectangle((x+0.12, lo), 0.22, max(hi-lo, 0.004), fc='0.45', ec='k', lw=0.5, zorder=2))
    ax.plot([x-0.2]*r['k'], r['asbuilt_rel'], 'k>', ms=6, zorder=3)
ax.plot([], [], 'k>', ms=6, label='as built'); ax.add_patch(plt.Rectangle((0, 0), 0, 0, fc='0.45', ec='k', lw=0.5, label='optimum, range over\n72 assumed profiles'))
ax.set_xticks(range(len(R))); ax.set_xticklabels(['Jin Mao\nTower', 'Two\nIFC', 'Lotte World\nTower']); ax.set_xlim(-0.6, len(R)-0.4); ax.set_ylim(0, 1.3)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_ylabel('relative height of outrigger, storey / storeys'); ax.legend(frameon=False, loc='upper left', ncol=1)
fig.tight_layout(); fig.savefig(OUT / 'fig20_a.pdf'); fig.savefig(OUT / 'fig20_a.png', dpi=400); plt.close(fig)
fig, ax = plt.subplots(figsize=(3.1, 3.3))
for x, r in enumerate(R):
    pen = np.array([q['penalty_pct'] for q in r['rows']])
    bp = ax.boxplot(pen, positions=[x], widths=0.5, whis=(0, 100), patch_artist=True, medianprops=dict(color='k', lw=1.2), boxprops=dict(fc='0.8', ec='k', lw=0.6), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
ax.set_xticks(range(len(R))); ax.set_xticklabels(['Jin Mao\nTower', 'Two\nIFC', 'Lotte World\nTower']); ax.set_ylabel('drift penalty of as-built levels [%]'); ax.set_ylim(0, None)
fig.tight_layout(); fig.savefig(OUT / 'fig20_b.pdf'); fig.savefig(OUT / 'fig20_b.png', dpi=400); plt.close(fig)
for r in R:
    pen = np.array([q['penalty_pct'] for q in r['rows']]); b0 = np.array([q['penalty_pct'] for q in r['rows'] if q['beta'] == 0]); b3 = np.array([q['penalty_pct'] for q in r['rows'] if q['beta'] > 0])
    print(r['name'], 'k', r['k'], 'as-built', np.round(r['asbuilt_rel'], 2), 'opt med', np.round(r['opt_rel_median'], 2), 'min', np.round(r['opt_rel_min'], 2), 'max', np.round(r['opt_rel_max'], 2),
          'pen med %.1f IQR %.1f-%.1f range %.1f-%.1f' % (np.median(pen), *np.percentile(pen, [25, 75]), pen.min(), pen.max()), 'rigid med %.1f flex med %.1f' % (np.median(b0), np.median(b3)),
          'share of possible reduction %.3f' % r['share_of_possible_reduction_median'], 'greedy med %.2f max %.2f' % (r['greedy_median'], r['greedy_max']))
