"""As-built outrigger levels of real towers against the dynamic-programming optimum.

Stiffness profiles are not published for most towers, so each tower is analysed over a band of
assumed profiles (taper, core-to-column stiffness ratio, wind profile, truss flexibility) and the
result is reported as a range.  Input: towers.json.  Output: survey_results.json."""
import sys, json, pathlib, itertools
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'continuum'))
from tapered import TaperedTower
HERE = pathlib.Path(__file__).parent
TAPER = [1.0, 0.5, 0.2]            # top-to-base stiffness ratio of core and columns (linear taper)
ALPHA = [0.25, 0.5, 1.0, 2.0]      # 2 EI0 / (d^2 EAc0)
WIND = {'uniform': lambda s: np.ones_like(s), 'power': lambda s: np.maximum(s, 0.02)**0.44, 'triangular': lambda s: s}
BETA = [0.0, 0.03]


def swap(T, sites, sel, S, sep):
    sel = sorted(sel); k = len(sel); cur = T.J(sel, [S]*k); imp = True
    while imp:
        imp = False
        for q in range(k):
            for s in sites:
                c = sorted(sel[:q] + [s] + sel[q+1:])
                if s in sel or any(c[i+1]-c[i] < sep-1e-9 for i in range(k-1)): continue
                v = T.J(c, [S]*k)
                if v < cur - 1e-12: sel, cur, imp = c, v, True
    return sel, cur


def analyse(tw):
    H, n = tw['height_m'], tw['storeys']; h = H/n
    asb = sorted(tw['outrigger_storeys']); k = len(asb); sep = max(2, tw.get('depth_storeys', 2))*h
    sites = [j*h for j in range(5, n+1)] + [j*h + h/2 for j in range(5, n)] if any(s % 1 for s in asb) else [j*h for j in range(5, n+1)]
    rows = []
    for tau, al, (wn, wf), beta in itertools.product(TAPER, ALPHA, WIND.items(), BETA):
        prof = lambda z: 1 - (1-tau)*z/H
        T = TaperedTower(H, prof, lambda z: 2.0/al*prof(z), 1.0, lambda z: wf(z/H), nz=2001)
        S = beta*T.G[-1]
        sel, Jr = T.dp_rigid(sites, k, sep)
        if beta > 0: sel, Jo = swap(T, sites, list(sel), S, sep)
        else: Jo = Jr
        Ja = T.J([s*h for s in asb], [S]*k)
        g = []
        for _ in range(k):
            cand = [s for s in sites if all(abs(s-x) >= sep-1e-9 for x in g)]
            g.append(min(cand, key=lambda s: T.J(sorted(g+[s]), [S]*(len(g)+1))))
        Jg = T.J(sorted(g), [S]*k)
        # best design when the top as-built level is kept (architectural constraint), k >= 2
        rows.append({'taper': tau, 'alpha': al, 'wind': wn, 'beta': beta, 'opt_storeys': [round(x/h) for x in sel], 'J_opt': Jo,
                     'J_asbuilt': Ja, 'penalty_pct': 100*(Ja/Jo-1), 'greedy_pct': 100*(Jg/Jo-1), 'J_none_reduction_asbuilt': 1-Ja, 'J_none_reduction_opt': 1-Jo})
    pen = np.array([r['penalty_pct'] for r in rows]); gr = np.array([r['greedy_pct'] for r in rows])
    opt = np.array([r['opt_storeys'] for r in rows])/n
    return {'name': tw['name'], 'tier': tw.get('tier'), 'k': k, 'storeys': n, 'asbuilt_rel': [s/n for s in asb],
            'penalty_median': float(np.median(pen)), 'penalty_min': float(pen.min()), 'penalty_max': float(pen.max()),
            'greedy_median': float(np.median(gr)), 'greedy_max': float(gr.max()),
            'opt_rel_median': np.median(opt, 0).tolist(), 'opt_rel_min': opt.min(0).tolist(), 'opt_rel_max': opt.max(0).tolist(),
            'share_of_possible_reduction_median': float(np.median([r['J_none_reduction_asbuilt']/r['J_none_reduction_opt'] for r in rows])), 'rows': rows}


if __name__ == '__main__':
    towers = json.load(open(HERE / 'towers.json'))
    out = []
    for tw in towers:
        r = analyse(tw); out.append(r)
        print(f"{r['name']:<34} k={r['k']}  penalty median {r['penalty_median']:.1f} % (range {r['penalty_min']:.1f}-{r['penalty_max']:.1f})  greedy {r['greedy_median']:.2f} %  as-built z/H {np.round(r['asbuilt_rel'], 2)}  opt {np.round(r['opt_rel_median'], 2)}", flush=True)
    json.dump(out, open(HERE / 'survey_results.json', 'w'))
