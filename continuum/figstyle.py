import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

C = {'QUBO-SA': '#000000', 'GA': '#555555', 'greedy+LS': '#888888', 'random': '#bbbbbb', 'QUBO-SQA': '#000000',
     'greedy': '#888888', 'DP': '#000000', 'F1a': '#999999', 'F1c': '#000000', 'NLP': '#666666',
     'opt': '#000000', 'trap': '#777777', 'none': '#bbbbbb', 'blue': '#1a1a1a', 'orange': '#4d4d4d', 'aqua': '#7a7a7a',
     'yellow': '#a6a6a6', 'magenta': '#333333', 'violet': '#606060', 'red': '#0d0d0d', 'green': '#909090',
     'grid': '#e6e5e1', 'ink': '#000000', 'ink2': '#444444'}
SEQ = ['#e6e6e6', '#cccccc', '#b3b3b3', '#999999', '#737373', '#4d4d4d', '#000000']

# line styles and markers for identifying method series without relying on colour
LS = {'QUBO-SA': '-', 'GA': '--', 'greedy+LS': '-.', 'random': ':', 'QUBO-SQA': (0, (1, 1))}
MK = {'QUBO-SA': 'o', 'GA': 's', 'greedy+LS': '^', 'random': 'v', 'QUBO-SQA': 'D'}
HATCH = ['', '///', '...', 'xxx', '\\\\\\', '+++']

plt.rcParams.update({
    'font.size': 9, 'axes.titlesize': 9.5, 'axes.labelsize': 9, 'legend.fontsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#444444', 'axes.linewidth': 0.6,
    'xtick.color': '#444444', 'ytick.color': '#444444', 'axes.labelcolor': '#000000', 'text.color': '#000000',
    'grid.color': '#e6e5e1', 'grid.linewidth': 0.5, 'axes.grid': True, 'axes.axisbelow': True,
    'lines.linewidth': 1.6, 'legend.frameon': False, 'figure.dpi': 200, 'savefig.dpi': 300, 'pdf.fonttype': 42,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
})


def panel_label(ax, s, x=-0.12, y=1.06):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=11, fontweight='bold', va='bottom', ha='left')


def save(fig, name, outdir=None):
    import os
    if outdir is None:
        outdir = str(ROOT / 'figures')
    os.makedirs(outdir, exist_ok=True)
    # matplotlib's automatic tight-bbox computation can under-measure long axis labels
    # and text/annotation artists placed near or beyond the data limits (e.g. captions
    # below a schematic panel), silently clipping them in the saved file. Explicitly
    # listing every Text/Legend artist as an extra artist fixes that clipping.
    import matplotlib.text
    extra = fig.findobj(matplotlib.text.Text)
    for ax in fig.axes:
        leg = ax.get_legend()
        if leg is not None:
            extra.append(leg)
    fig.savefig(f'{outdir}/{name}.pdf', bbox_inches='tight', pad_inches=0.02, bbox_extra_artists=extra)
    fig.savefig(f'{outdir}/{name}.png', bbox_inches='tight', pad_inches=0.02, bbox_extra_artists=extra)
    plt.close(fig)
    print('saved', name)

# Page geometry: the manuscript text block is 6.4 in wide. Every figure is saved at FIGW wide and
# included at \textwidth, so fonts appear on the page at exactly the point sizes set above.
FIGW = 6.4
