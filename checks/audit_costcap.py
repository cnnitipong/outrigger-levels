"""Audit of every number in Section 6 of the paper (sizes and levels under a cost cap) against costcap.json
and opensees/results_costcap.json.  Each line prints the value stated in the paper and the computed one."""
import json, pathlib, numpy as np
H = pathlib.Path(__file__).resolve().parent
o = json.load(open(H / 'costcap.json')); R = json.load(open(H.parent / 'opensees' / 'results_costcap.json'))
ok = True
def chk(label, stated, value, tol):
    global ok
    good = abs(stated - value) <= tol; ok &= good
    print(('ok  ' if good else 'FAIL'), label, stated, round(float(value), 5))
st = lambda d: sorted(71 - a for a, _ in d)
a, b = o['cap3.2'], o['cap4.8']; s = a['search']; ro, rs = a['opt_resp'], a['search_resp']
chk('states 3.2', 22850, a['states'], 0); chk('states 4.8', 975475, b['states'], 0)
chk('J opt', 0.5062, a['J_opt'], 5e-5); chk('J search', 0.5398, s['J'], 5e-5); chk('evals', 163, s['evals'], 0)
assert st(a['opt']) == [31, 53] and [c for _, c in a['opt']] == [1, 1] and s['design'] == [[28, 2]]
chk('gap', 6.63, a['gap_pct'], 5e-3); chk('base moment penalty', 5.93, a['base_moment_penalty_pct'], 5e-3)
chk('M base search', 690.9, rs['base_moment_MNm'], 0.05); chk('M base opt', 652.3, ro['base_moment_MNm'], 0.05); chk('M bare', 952.6, o['base_moment_bare_MNm'], 0.05)
chk('M1 search', 261.6, rs['M_MNm'][0], 0.05); chk('M opt a', 126.7, ro['M_MNm'][0], 0.05); chk('M opt b', 173.6, ro['M_MNm'][1], 0.05)
chk('idr search', 0.113, rs['peak_idr_pct'], 5e-4); chk('idr opt', 0.105, ro['peak_idr_pct'], 5e-4)
assert st(b['opt']) == [28, 52] and b['search']['design'] == b['opt']; chk('evals 4.8', 461, b['search']['evals'], 0); chk('gap 4.8', 0, b['gap_pct'], 1e-9)
m0 = [q for q in o['map'] if q['f'] == 0.0]; p32 = next(q for q in m0 if q['cap'] == 3.2)
assert st(p32['ratio']) == [28, 42, 58] and all(c == 0 for _, c in p32['ratio'])
chk('J ratio', 0.5206, p32['J_ratio'], 5e-5); chk('gap ratio', 2.84, p32['gap_ratio_pct'], 5e-3)
e = o['basins_all_starts']; chk('n ends', 3, e['n_ends'], 0)
for lab, val, row in [('three light', 82.5, 0), ('optimum', 17.3, 1), ('heavy', 0.2, 2)]: chk('basin ' + lab, val, 100*e['ends'][row][2]/e['starts'], 0.05)
sm = {tuple(map(tuple, d)): n for d, n in o['basins_sampler_1000']}
chk('sampler opt', 68.9, sm[((18, 1), (40, 1))]/10, 1e-9); chk('sampler heavy', 24.2, sm[((28, 2),)]/10, 1e-9); chk('sampler light', 6.9, sm[((13, 0), (29, 0), (43, 0))]/10, 1e-9)
chk('caps', 28, len(m0), 0); multi = [q for q in m0 if q['cap'] >= 2.0]; chk('caps above 1.8', 23, len(multi), 0)
assert all(q['gap_pct'] < 1e-6 and q['gap_ratio_pct'] < 1e-6 and len(q['opt']) == 1 for q in m0 if q['cap'] < 2.0)
g = [q['gap_pct'] for q in multi]; r = [q['gap_ratio_pct'] for q in multi]; bb = [min(x, y) for x, y in zip(g, r)]
chk('gain misses', 19, sum(x > 1e-6 for x in g), 0); chk('gain >1', 10, sum(x > 1 for x in g), 0)
chk('ratio misses', 16, sum(x > 1e-6 for x in r), 0); chk('ratio >1', 11, sum(x > 1 for x in r), 0)
chk('better misses', 12, sum(x > 1e-6 for x in bb), 0); chk('better >1', 2, sum(x > 1 for x in bb), 0)
for f, ncap, nbad, capmax in [(0.5, 25, 4, 4.2), (1.0, 23, 4, 5.2)]:
    p = [q for q in o['map'] if q['f'] == f]; gg = [q['gap_pct'] for q in p]
    chk(f'f={f} caps', ncap, len(p), 0); chk(f'f={f} >1', nbad, sum(x > 1 for x in gg), 0); chk(f'f={f} max', 6.63, max(gg), 5e-3)
    assert p[int(np.argmax(gg))]['cap'] == capmax
q = next(q for q in o['map'] if q['f'] == 0.5 and q['cap'] == 3.2); assert q['opt'] == [[28, 2]]
c = o['campaign']; T = {'3.2|600': [(27, 0.00, 2.84), (12, 0.00, 0.04), (4, 0.05, 0.56)], '3.2|2000': [(30, 0, 0), (30, 0, 0), (7, 0.01, 0.12)],
                        '4.8|600': [(30, 0, 0), (3, 0.03, 0.37), (3, 0.22, 1.21)], '4.8|2000': [(30, 0, 0), (25, 0.00, 0.11), (7, 0.04, 0.32)]}
for k, rows in T.items():
    for mth, (h, md, w) in zip(('greedy+LS', 'GA', 'random'), rows):
        v = c[f'{k}|{mth}']; chk(f'{k} {mth} hits', h, v['hits'], 0); chk('   median', md, v['median'], 5e-3); chk('   worst', w, v['worst'], 5e-3)
chk('random within', 0.33, max(c['3.2|2000|random']['worst'], c['4.8|2000|random']['worst']), 6e-3)
h = o['shell3d']; J3 = np.array(R['J']); chk('3D designs', 22850, len(J3), 0)
assert st(h['opt']) == [30, 53] and h['search']['design'] == [[28, 2]] and st(h['search_ratio']['design']) == [27, 41, 58]
chk('3D J opt', 0.5101, h['J_opt'], 5e-5); chk('3D continuum opt gap', 0.02, h['continuum_opt_gap_pct'], 5e-3); chk('3D J search', 0.5497, h['search']['J'], 5e-5)
chk('3D gap', 7.75, h['gap_pct'], 5e-3); chk('3D ratio gap', 1.20, h['gap_ratio_pct'], 5e-3)
for val, row in [(82.5, 0), (17.3, 1), (0.2, 2)]: chk('3D basin', val, 100*h['basins_all_starts'][row][2]/h['states'], 0.05)
import sys; sys.path.insert(0, str(H)); import check_costcap as CC
_, _, _, D, Jc = CC.enumerate_all(3.2, keep=True); tab = {tuple(sorted(d)): v for d, v in zip(D, Jc)}
x = np.array([tab[tuple(sorted(tuple(p) for p in d))] for d in R['designs']]); chk('r', 0.994, np.corrcoef(x, J3)[0, 1], 5e-4)
print('ALL OK' if ok else 'FAILURES')
