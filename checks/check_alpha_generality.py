"""Generality of the B72 tolerance results: dependence on alpha = 2EI/(d^2 EA_c), plus checks raised in review.
For a uniform core with equal S_i and a fixed load shape, 1 - J = F(x; beta)/(1 + alpha), so the optimal levels depend only on
beta, the load shape and the grid, and every relative loss scales with alpha.  This script verifies that law and recomputes the
tolerance measures of Table 3, the mechanical-floor cost and the sequential gap for alpha in {0.25, 0.5, 2/3, 1, 2}.
It also checks: the factor (u-1)^2 in the single-outrigger condition; the effect of the forbidden band 44-51;
submodularity of the drift reduction on B72 over random nested sets.  Output: alpha_generality.json."""
import sys, pathlib, itertools, json
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'continuum'))
import model as M
EI, d = M.EI, M.d
rng = np.random.default_rng(0)


def set_alpha(al):
    M.EAc = 2*EI/(d**2*al); M.S = 1.0/EI + 2.0/(d**2*M.EAc)


def storeys(idx):
    return sorted(int(71 - i) for i in idx)


def greedy(k, om):
    sel = []
    for _ in range(k):
        cand = [s for s in range(M.N) if s not in sel]
        sel.append(min(cand, key=lambda s: M.J(sel + [s], om)))
    return sorted(sel)


out = {}
# --- 1. single-outrigger condition at beta = 0: [3u^2(1-u^2)+2u(1-u^3)](1-u) - (1-u^3)(1-u^2) = (u-1)^2 (4u^3+3u^2-1)
u = np.linspace(0.01, 0.99, 99)
lhs = (3*u**2*(1-u**2) + 2*u*(1-u**3))*(1-u) - (1-u**3)*(1-u**2)
out['factor_check_max_abs'] = float(np.abs(lhs - (u-1)**2*(4*u**3+3*u**2-1)).max())
out['taranath_root'] = float(np.roots([4, 3, 0, -1])[np.isreal(np.roots([4, 3, 0, -1]))].real.max())
print('factor (u-1)^2 check, max residual', out['factor_check_max_abs'], 'root', out['taranath_root'])

# --- 2. alpha sweep
SETS = [sorted(rng.choice(62, size=int(rng.integers(1, 5)), replace=False).tolist()) for _ in range(200)]
res = {}
for al in (0.25, 0.5, 2/3, 1.0, 2.0):
    set_alpha(al); key = f'{al:.3g}'; r = {}
    for om in (0.0, 0.15):
        for k in (2, 3, 4):
            combs = np.array(list(itertools.combinations(range(M.N), k))); J = M.J_batch(combs, om)
            b = int(np.argmin(J)); opt = combs[b]; Jo = float(J[b]); gap = 100*(J/Jo-1)
            win = []
            for q in range(k):
                ok = [s for s in range(M.N) if s == opt[q] or (s not in opt and 100*(M.J(sorted(list(opt[:q])+[s]+list(opt[q+1:])), om)/Jo-1) <= 1.0)]
                win.append(max(ok)-min(ok)+1)
            w4 = 0.0
            for sh in itertools.product(range(-4, 5), repeat=k):
                c = opt + np.array(sh)
                if c.min() < 0 or c.max() >= M.N or len(set(c)) < k or any(np.diff(c) <= 0): continue
                w4 = max(w4, 100*(M.J(list(c), om)/Jo-1))
            eq = sorted(71 - int(round((i+1)*72/(k+1))) for i in range(k))
            r[f'b{om:g}_k{k}'] = {'opt_storeys': storeys(opt), 'J': Jo, 'window': win, 'worst4': w4,
                                'within1': float((gap <= 1).mean()), 'median_random': float(np.median(gap)),
                                'equal_spacing': float(100*(M.J(eq, om)/Jo-1))}
            if om == 0.0:
                g = greedy(k, 0.0); r[f'b0_k{k}']['greedy_gap'] = float(100*(M.J(g, 0.0)/Jo-1))
                mech = {}
                for m in (6, 10, 12, 15):
                    gg = []
                    for ph in range(m):
                        allowed = [i for i in range(M.N) if (71 - i) % m == ph]
                        if len(allowed) >= k: gg.append(100*(M.dp_rigid(k, allowed=allowed)[0]/Jo-1))
                    mech[m] = max(gg)
                r['b0_k%d' % k]['mech_max'] = mech
            else:
                rig = combs[int(np.argmin(M.J_batch(combs, 0.0)))]
                r[f'b{om:g}_k{k}']['rigid_dp_gap'] = float(100*(M.J(list(rig), om)/Jo-1))
    # scaling law check: (1-J)(1+alpha) independent of alpha for fixed sets
    r['F'] = [float((1-M.J(s, om_))*(1+al)) for s in SETS for om_ in (0.0, 0.15)]
    res[key] = r
    print('alpha', key, {kk: (v['opt_storeys'], v['window'], round(v['worst4'], 2), round(v['within1']*100, 1), round(v['median_random'], 2),
                              round(v['equal_spacing'], 2), round(v.get('greedy_gap', v.get('rigid_dp_gap', 0)), 2), {m: round(x, 2) for m, x in v.get('mech_max', {}).items()})
                          for kk, v in r.items() if kk != 'F'}, flush=True)
out['alpha'] = res
F = np.array([res[k]['F'] for k in res]); out['scaling_law_max_rel_spread'] = float((F.max(0)/F.min(0)-1).max())
print('scaling law: max relative spread of (1-J)(1+alpha) over alpha', out['scaling_law_max_rel_spread'])

# --- 3. forbidden band 44-51 (B72 alpha), rigid
set_alpha(2/3)
allowed = [i for i in range(M.N) if not (44 <= 71 - i <= 51)]
for k in (2, 3, 4):
    J0, s0 = M.dp_rigid(k); J1, s1 = M.dp_rigid(k, allowed=allowed)
    out[f'band_k{k}'] = {'free': storeys(s0), 'band': storeys(s1), 'cost_pct': 100*(J1/J0-1)}
    print('band k', k, storeys(s0), storeys(s1), round(100*(J1/J0-1), 3))

# --- 4. submodularity on B72 over random nested sets A subset B, element e not in B
for om in (0.0, 0.15):
    viol = 0; worst = -np.inf
    for _ in range(20000):
        B = list(rng.choice(M.N, size=int(rng.integers(2, 6)), replace=False)); A = B[:int(rng.integers(0, len(B)))]
        e = int(rng.choice([s for s in range(M.N) if s not in B]))
        D = lambda X: 1 - M.J(sorted(X), om) if X else 0.0
        gA = D(A+[e]) - D(A); gB = D(B+[e]) - D(B); worst = max(worst, gB - gA); viol += gB > gA + 1e-12
    out[f'submod_beta{om}'] = {'violations': int(viol), 'max_gB_minus_gA': float(worst)}
    print('submodularity beta', om, 'violations', viol, 'max gB-gA', worst)
json.dump(out, open(pathlib.Path(__file__).with_name('alpha_generality.json'), 'w'), indent=1, default=float)
