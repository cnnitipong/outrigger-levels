"""How flat the drift optimum is on B72, and what restricting outriggers to given floors costs."""
import sys, pathlib, itertools, json
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'continuum'))
import model as M
out = {}
for om in (0.0, 0.15):
    for k in (2, 3, 4):
        combs = np.array(list(itertools.combinations(range(M.N), k))); J = M.J_batch(combs, om); b = int(np.argmin(J)); opt = combs[b]; gap = 100*(J/J[b]-1)
        # tolerance window of each outrigger with the others at their optimal level
        win = []
        for q in range(k):
            ok = [s for s in range(M.N) if s == opt[q] or (s not in opt and 100*(M.J(sorted(list(opt[:q])+[s]+list(opt[q+1:])), om)/J[b]-1) <= 1.0)]
            win.append(max(ok)-min(ok)+1)
        # all outriggers displaced together by up to +-d storeys: worst gap
        worst = {}
        for d_ in (2, 4, 6):
            w = 0
            for sh in itertools.product(range(-d_, d_+1), repeat=k):
                c = opt + np.array(sh)
                if c.min() < 0 or c.max() >= M.N or len(set(c)) < k or any(np.diff(c) <= 0): continue
                w = max(w, 100*(M.J(list(c), om)/J[b]-1))
            worst[d_] = w
        r = {'opt': opt.tolist(), 'J': float(J[b]), 'share_within_1pct': float((gap <= 1).mean()), 'share_within_2pct': float((gap <= 2).mean()), 'share_within_5pct': float((gap <= 5).mean()),
             'n': len(J), 'window_storeys_1pct': win, 'worst_gap_all_within_storeys': worst, 'median_gap_random': float(np.median(gap)), 'equispaced_gap': None}
        eq = [int(round(M.N - 1 - ((i+1)*72/(k+1) - 10))) for i in range(k)]   # storeys i*72/(k+1) -> index = 71 - storey
        eq = sorted(71 - int(round((i+1)*72/(k+1))) for i in range(k)); r['equispaced_idx'] = eq; r['equispaced_gap'] = float(100*(M.J(eq, om)/J[b]-1))
        out[f'beta{om}_k{k}'] = r
        print(om, k, 'opt', opt, 'within 1/2/5 %%: %.3f %.3f %.3f' % (r['share_within_1pct'], r['share_within_2pct'], r['share_within_5pct']), 'window', win, 'worst', {a: round(v, 2) for a, v in worst.items()}, 'median random %.1f' % r['median_gap_random'], 'equispaced %.2f' % r['equispaced_gap'], flush=True)
# cost of restricting outriggers to every m-th storey (mechanical floors), rigid, exact by DP; all phases of the grid
print('restriction to every m-th storey (rigid, DP exact): gap %, min-max over grid phase')
for k in (2, 3, 4):
    J0, _ = M.dp_rigid(k)
    for m in (6, 10, 12, 15):
        g = []
        for ph in range(m):
            allowed = [i for i in range(M.N) if (71 - i) % m == ph]
            if len(allowed) < k: continue
            Jm, _ = M.dp_rigid(k, allowed=allowed); g.append(100*(Jm/J0-1))
        out[f'restrict_k{k}_m{m}'] = [min(g), float(np.median(g)), max(g)]
        print(k, m, 'sites', len(allowed), 'gap min %.2f median %.2f max %.2f' % (min(g), np.median(g), max(g)), flush=True)
json.dump(out, open(pathlib.Path(__file__).with_name('flatness.json'), 'w'), indent=1)
