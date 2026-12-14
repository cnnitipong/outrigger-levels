import sys, json
import pathlib; ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'continuum'))
import model as M, numpy as np
T=json.load(open(ROOT / 'data' / 'theory_paper1.json'))
print('shipped dpgap keys', list(T['dpgap'].keys()))
print({b:{k:round(v['gap_pct'],3) for k,v in T['dpgap'][b].items()} for b in T['dpgap']})
def swap_polish(sel, om, load):
    sel=list(sel); cur=M.J(sel,om,load); imp=True; ne=0
    while imp:
        imp=False
        for q in range(len(sel)):
            for s in range(M.N):
                if s in sel: continue
                t=sel[:q]+[s]+sel[q+1:]; v=M.J(t,om,load); ne+=1
                if v<cur-1e-13: sel,cur,imp=t,v,True
    return cur, sorted(sel), ne
for load in ('uniform','triangular'):
    for om in (0.01,0.03,0.05,0.15,0.40,1.0):
        row=[]
        for k in (2,3,4):
            Jopt,_=M.enumerate_best(k,om,load); Jr,sr=M.dp_rigid(k,load)
            g0=100*(M.J(sr,om,load)/Jopt-1); Jp,_,ne=swap_polish(sr,om,load)
            row.append(f'k{k} {g0:.2f}->{100*(Jp/Jopt-1):.4f} ({ne} ev)')
        print(load[:3],om,' | '.join(row))
# base moment facts, rigid, uniform, B72
z,_=M.Mext_profile('uniform'); Mb=M.w_uni*M.H**2/2
for idx in ([M.dp_rigid(2)[1]], ):
    pass
J2,s2=M.dp_rigid(2); D,Mv,D0=M.solve(M.X_CAND[s2],0.0); print('rigid opt pair',s2,M.X_CAND[s2]/M.H,'sumM/Mbase',Mv.sum()/Mb, 'Mbase MNm', Mb/1e6)
# base-moment reduction as function of lowest outrigger height (rigid): r(a)/(S a)/Mb
for i in (10,30,45,61):
    b,m,_=M.load_terms(M.X_CAND[[i]]); print('lowest at z/H',round(M.Z_CAND[i]/M.H,3),'base-moment reduction',round(b[0]/(M.S*M.Z_CAND[i])/Mb,4))
print('limit 1/(1+alpha)', 1/(1+2*M.EI/(M.d**2*M.EAc)))
