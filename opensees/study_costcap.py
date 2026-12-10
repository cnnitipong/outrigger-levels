"""Placement and sizing under a cost cap on the 3D OpenSees model of B72: every feasible design at cap 3.2
(22,850 designs: levels outside the refuge band, four-level separation, three sizing classes as member-area
multipliers 0.5 / 1.0 / 1.8 of the calibrated standard area) is analysed.  Writes results_costcap.json.
Run: python study_costcap.py  (about 75 min on 8 cores; an interrupted run resumes from results_costcap_partial.json)."""
import sys, json, time, pathlib, itertools
import numpy as np
from multiprocessing import Pool
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'continuum'))
import model as M
NX, NZ = 4, 2
CAP = 3.2
HERE = pathlib.Path(__file__).parent
A_STD = json.load(open(HERE / 'results_3d.json'))['A_std']


def designs(cap):
    allowed = [i for i in range(M.N) if i not in M.FORBID_IDX]
    out = []
    for k in range(1, 5):
        combs = [c for c in itertools.combinations(allowed, k) if all(c[t+1]-c[t] >= M.MSEP for t in range(k-1))]
        for cl in itertools.product(range(3), repeat=k):
            if M.CLASS_COST[list(cl)].sum() <= cap + 1e-9:
                out += [tuple(zip(c, cl)) for c in combs]
    return out


def run(job):
    import b72_3d as B
    n, dz = job
    return n, B.Model([71 - a for a, _ in dz], A_out=[A_STD*M.CLASS_MULT[c] for _, c in dz], nx=NX, nz=NZ).solve()


if __name__ == '__main__':
    t0 = time.time(); D = designs(CAP); print(len(D), 'designs', flush=True)
    part = HERE / 'results_costcap_partial.json'        # checkpoint, so that an interrupted run resumes
    u = {int(k): v for k, v in json.load(open(part)).items()} if part.exists() else {}
    todo = [(n, d) for n, d in enumerate(D) if n not in u]; print(len(todo), 'to run', flush=True)
    u0 = run((0, ()))[1]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else None) as pool:
        for m, (n, v) in enumerate(pool.imap_unordered(run, todo, chunksize=8)):
            u[n] = v
            if m % 1000 == 999:
                json.dump(u, open(part, 'w')); print(len(u), round(time.time()-t0), 's', flush=True)
    J = (np.array([u[n] for n in range(len(D))])/u0).tolist()
    json.dump({'cap': CAP, 'mesh': [NX, NZ], 'A_std': A_STD, 'u0': u0, 'designs': [[list(map(int, p)) for p in d] for d in D], 'J': J},
              open(HERE / 'results_costcap.json', 'w'))
    i = int(np.argmin(J)); print('best', D[i], J[i], 'wall', round(time.time()-t0), 's')
