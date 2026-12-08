"""Verification of the 3D OpenSees model of B72. Writes verify_3d.json. Run: python verify.py"""
import json, pathlib, sys, time
import numpy as np
import b72_3d as B
import openseespy.opensees as ops
out = {}
ueb = B.W*B.H**4/(8*B.EI_T)
GA = B.EC/2/(1+B.NU)*2*B.BC*B.TW
ut = ueb + B.W*B.H**2/(2*GA)
out['closed_form'] = {'euler_bernoulli': ueb, 'timoshenko': ut}
A_std = json.load(open(pathlib.Path(__file__).with_name('results_3d.json')))['A_std'] if pathlib.Path(__file__).with_name('results_3d.json').exists() else 0.0686
PAIR = [24, 49]

# V1/V3: mesh convergence, equilibrium on every mesh
conv = []
for nx, nz in [(2, 1), (4, 1), (4, 2), (8, 2), (8, 4), (12, 4), (16, 4)]:
    t = time.time(); m = B.Model(nx=nx, nz=nz); u0 = m.solve(); n = m.ndof()
    Rx, Mc, Mcol = m.base_reactions(); Fx = m.F.sum(); Mo = (m.F*np.arange(B.NST+1)*B.HST).sum()
    m2 = B.Model(PAIR, A_out=A_std, nx=nx, nz=nz); u = m2.solve(); Rx2, Mc2, Mcol2 = m2.base_reactions()
    conv.append({'nx': nx, 'nz': nz, 'ndof': n, 'u0': u0, 'J_pair': u/u0, 'shear_resid': abs(Rx+Fx)/Fx, 'moment_resid': abs(Mc+Mcol+Mo)/Mo,
                 'shear_resid_pair': abs(Rx2+Fx)/Fx, 'moment_resid_pair': abs(Mc2+Mcol2+Mo)/Mo, 'core_M_pair': -Mc2, 'col_M_pair': -Mcol2, 'wall': time.time()-t})
    print(conv[-1], flush=True)
out['convergence'] = conv

# V2: bare core against beam theory, with and without the Poisson restraint of the rigid floors
nu0 = B.NU
B.NU = 0.0; m = B.Model(nx=8, nz=4); u_nu0 = m.solve()
GA0 = B.EC/2*2*B.BC*B.TW
B.NU = nu0
out['bare_core'] = {'u0_nu0.2': conv[4]['u0'], 'ratio_to_timoshenko_nu0.2': conv[4]['u0']/ut, 'u0_nu0': u_nu0, 'ratio_to_timoshenko_nu0': u_nu0/(ueb + B.W*B.H**2/(2*GA0))}
print(out['bare_core'], flush=True)

# V4: internal force consistency for the pair on the reference mesh
m = B.Model(PAIR, A_out=A_std, nx=4, nz=2); u = m.solve(); N = m.col_axial()
jumps = {}
for s in PAIR:
    below = N[s-2]; above = N[s+1]                  # column element below floor s-1 and above floor s+1
    dN = below - above
    Mi = float(sum(-dN[c]*m.colxy[c][0] for c in range(4)))       # couple delivered by this outrigger
    jumps[s] = {'dN_MN': (dN/1e6).tolist(), 'couple_MNm': Mi/1e6}
tf = m.truss_forces()
out['forces'] = {'pair': PAIR, 'column_jumps': jumps, 'col_base_axial_MN': (N[0]/1e6).tolist(),
                 'max_chord_MN': max(abs(f) for k, s, f in tf if k == 'chord')/1e6, 'max_diag_MN': max(abs(f) for k, s, f in tf if k == 'diag')/1e6,
                 'col_base_couple_MNm': float(sum(-N[0][c]*m.colxy[c][0] for c in range(4)))/1e6}
# symmetry
out['forces']['symmetry_err'] = float(abs(N[0][0]+N[0][1])/abs(N[0][0]) + abs(N[0][0]-N[0][3])/abs(N[0][0]))
print(out['forces'], flush=True)

# V5: shell stress at the base of the bare core against M c / I
m = B.Model(nx=8, nz=4); m.solve()
smax = 0
for et, l, p in m.shell:
    if l == 0:
        st = np.array(ops.eleResponse(et, 'stresses')).reshape(4, 8); smax = max(smax, abs(st[:, 1]).max()/B.TW)
Mo = (m.F*np.arange(B.NST+1)*B.HST).sum()
out['base_stress'] = {'fe_max_MPa': smax/1e6, 'beam_MPa': Mo*(B.BC/2)/(B.EI_T/B.EC)/1e6}
print(out['base_stress'])
json.dump(out, open(pathlib.Path(__file__).with_name('verify_3d.json'), 'w'), indent=1)
