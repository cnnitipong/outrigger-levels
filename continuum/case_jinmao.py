"""Case study: an 88-storey Jin Mao-type tower reconstructed from published geometry."""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'continuum'))
import numpy as np
from tapered import TaperedTower

Hj = 370.0; nst = 88; hst = Hj/nst; Ec = 34e9
b_core = 27.0          # the octagonal core is idealised as a square box of this width
def t_wall(z): return 0.85 + (0.45-0.85)*z/Hj
def core_I(z): return (b_core**4 - (b_core-2*t_wall(z))**4)/12
def col_A(z):
    bw = 1.5 + (1.0-1.5)*z/Hj; dw = 5.0 + (3.5-5.0)*z/Hj
    return bw*dw*4          # 8 mega columns -> 4 per column line
d_ref = 48.0
wind_power = lambda z: np.maximum(z/Hj, 0.02)**0.44      # (z/H)^{2*alpha}, alpha = 0.22 (urban exposure)
wind_uniform = lambda z: np.ones_like(z)
sites = np.array([j*hst for j in range(5, 88)])
asbuilt_st = np.array([25, 52, 86]); asbuilt = asbuilt_st*hst
sep = 2*hst
out = {'H': Hj, 'nst': nst, 'hst': hst, 'Ec': Ec, 'b_core': b_core, 'd_ref': d_ref, 'asbuilt_storeys': asbuilt_st.tolist(),
       'profile_z': np.linspace(0, Hj, 89).tolist()}
out['profile_EI'] = (Ec*core_I(np.linspace(0, Hj, 89))).tolist(); out['profile_EAc'] = (Ec*col_A(np.linspace(0, Hj, 89))).tolist()
T = TaperedTower(Hj, lambda z: Ec*core_I(z), lambda z: Ec*col_A(z), d_ref, wind_power)
res = {}
for k in (1, 2, 3, 4):
    o, Jk = T.dp_rigid(sites, k, sep)
    res[k] = {'dp_storeys': [round(x/hst) for x in o], 'J': Jk}
res[3]['enum_check'] = [round(x/hst) for x in T.enumerate(sites, 3, sep)[1]]
J_as = T.J(asbuilt)
res[3]['asbuilt_J'] = J_as; res[3]['asbuilt_gap_pct'] = (J_as/res[3]['J']-1)*100
# greedy sequential on this tower
g = []
for _ in range(3):
    cand = [s for s in sites if all(abs(s-x) >= sep for x in g)]
    g.append(min(cand, key=lambda s: T.J(g+[s])))
res[3]['greedy_storeys'] = [round(x/hst) for x in sorted(g)]; res[3]['greedy_J'] = T.J(g); res[3]['greedy_gap_pct'] = (T.J(g)/res[3]['J']-1)*100
# best third truss given the two lower as-built trusses
cands = [(T.J([asbuilt[0], asbuilt[1], s]), round(s/hst)) for s in sites if abs(s-asbuilt[0]) >= sep and abs(s-asbuilt[1]) >= sep]
res[3]['best_third_given_lower_two'] = min(cands)
# sweep of J vs third-truss position with lower two fixed
res[3]['third_sweep'] = [(st, Jv) for Jv, st in sorted(cands, key=lambda t: t[1])]
# sensitivity
sens = {}
for dd in (40, 48, 56):
    for name, wf in (('power', wind_power), ('uniform', wind_uniform)):
        Tx = TaperedTower(Hj, lambda z: Ec*core_I(z), lambda z: Ec*col_A(z), dd, wf)
        o, Jk = Tx.dp_rigid(sites, 3, sep)
        sens[f'd{dd}_{name}'] = {'dp_storeys': [round(x/hst) for x in o], 'J': Jk, 'asbuilt_J': Tx.J(asbuilt), 'asbuilt_gap_pct': (Tx.J(asbuilt)/Jk-1)*100}
# single-outrigger sweep and the two-outrigger landscape (for the figure)
res['single_sweep'] = [(round(s/hst), T.J([s])) for s in sites]
# beta of a two-storey steel truss: estimate S1 from a chord-diagonal truss with member area A on arm (d-b)/2
out['results'] = {str(k): v for k, v in res.items()}; out['sensitivity'] = sens
# flexible-outrigger check: how the optimum moves if the trusses are not rigid (beta = 0.03, 0.1)
flex = {}
GH = T.G[-1]
for beta in (0.03, 0.1):
    S1 = beta*GH
    best = T.enumerate(sites, 3, sep, S=S1)     # full storey grid
    flex[str(beta)] = {'storeys': [round(x/hst) for x in best[1]], 'J': best[0], 'asbuilt_J': T.J(asbuilt, [S1]*3)}
out['flexible'] = flex
json.dump(out, open(ROOT / 'data' / 'jinmao.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ('profile_z', 'profile_EI', 'profile_EAc')}, indent=1, default=str)[:4000])
