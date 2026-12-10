"""Searches for the joint choice of outrigger levels and sizes under a cost cap on B72 (Section 6 of the paper):
greedy addition followed by single-move local search with random restarts, a genetic algorithm with repair, and
random feasible sampling, all limited to a budget of drift evaluations counted by Oracle."""
import numpy as np
from model import *


class Oracle:
    """True-model evaluator with a single cache = the budget ledger."""
    def __init__(self, omega=0.15, load='uniform', budget=600):
        self.omega, self.load, self.budget = omega, load, budget
        self.cache = {}
        self.traj = []      # (evals, best J)
        self.best = (2.0, None)

    def key(self, design):
        return tuple(sorted(design))

    def n(self):
        return len(self.cache)

    def exhausted(self):
        return self.n() >= self.budget

    def __call__(self, design):
        """design: tuple of (level, class) pairs (joint) or ints (placement)."""
        k = self.key(design)
        if k in self.cache:
            return self.cache[k]
        if self.exhausted():
            return None
        if len(k) and isinstance(k[0], tuple):
            lv = [a for a, _ in k]; cl = [c for _, c in k]
            v = J(lv, self.omega, self.load, cl) if lv else 1.0
        else:
            v = J(list(k), self.omega, self.load) if len(k) else 1.0
        self.cache[k] = v
        if v < self.best[0]:
            self.best = (v, k)
        self.traj.append((self.n(), self.best[0]))
        return v


# ---------------- joint problem helpers ----------------
def feasible_joint(design, cap, msep=MSEP, forbid=True):
    lv = sorted(a for a, _ in design)
    if forbid and any(a in FORBID_IDX for a in lv):
        return False
    if any(lv[t+1]-lv[t] < msep for t in range(len(lv)-1)):
        return False
    if len(set(lv)) != len(lv):
        return False
    return CLASS_COST[[c for _, c in design]].sum() <= cap + 1e-9


def random_feasible_joint(rng, cap, msep=MSEP, forbid=True, kmax=4):
    while True:
        k = rng.integers(1, kmax+1)
        lv = rng.choice(N, k, replace=False)
        cl = rng.integers(0, 3, k)
        dz = tuple(zip(lv.tolist(), cl.tolist()))
        if feasible_joint(dz, cap, msep, forbid):
            return dz


# ---------------- greedy + local search (4-move neighbourhood) ----------------
def greedy_ls_joint(oracle, cap, rng, msep=MSEP, forbid=True):
    def moves(design):
        lv = [a for a, _ in design]
        out = []
        for t, (a, c) in enumerate(design):
            for c2 in range(3):
                if c2 != c:
                    out.append(design[:t] + ((a, c2),) + design[t+1:])
            for a2 in range(N):
                if a2 != a:
                    out.append(design[:t] + ((a2, c),) + design[t+1:])
            out.append(design[:t] + design[t+1:])
        for a2 in range(N):
            if a2 not in lv:
                for c2 in range(3):
                    out.append(design + ((a2, c2),))
        return [m for m in out if feasible_joint(m, cap, msep, forbid)]

    stuck_events = 0
    design = ()
    # cost-aware greedy forward
    cur = 1.0
    while not oracle.exhausted():
        cands = [m for m in moves(design) if len(m) == len(design)+1]
        vals = [(oracle(m), m) for m in cands]
        vals = [(v, m) for v, m in vals if v is not None]
        if not vals:
            break
        v, m = min(vals)
        if v < cur - 1e-12:
            design, cur = m, v
        else:
            break
    terminated_stuck = False
    while not oracle.exhausted():
        improved = False
        for m in moves(design):
            v = oracle(m)
            if v is None:
                break
            if v < cur - 1e-12:
                design, cur, improved = m, v, True
        if not improved:
            stuck_events += 1
            if stuck_events == 1:
                terminated_stuck = True
                stuck_at = (oracle.n(), cur, design)
            # restart from random feasible
            design = random_feasible_joint(rng, cap, msep, forbid)
            cur = oracle(design)
            if cur is None:
                break
    return {'stuck_events': stuck_events, 'first_stuck': stuck_at if terminated_stuck else None}


# ---------------- genetic algorithm with repair ----------------
def repair_joint(bits, cap, rng, msep=MSEP, forbid=True):
    """bits: (N,3) one-hot-ish array -> feasible design."""
    design = []
    for a in range(N):
        cs = np.where(bits[a])[0]
        if len(cs):
            design.append((a, int(rng.choice(cs))))
    if forbid:
        design = [(a, c) for a, c in design if a not in FORBID_IDX]
    # separation: drop random offenders
    design.sort()
    ok = False
    while not ok:
        ok = True
        for t in range(len(design)-1):
            if design[t+1][0]-design[t][0] < msep:
                design.pop(rng.integers(t, t+2)); ok = False; break
    while CLASS_COST[[c for _, c in design]].sum() > cap + 1e-9:
        design.pop(rng.integers(len(design)))
    return tuple(design)


def to_bits(design):
    b = np.zeros((N, 3), bool)
    for a, c in design:
        b[a, c] = True
    return b


def ga_joint(oracle, cap, rng, pop=24, tour=3, pc=0.9, pm=0.03, msep=MSEP, forbid=True):
    P = [random_feasible_joint(rng, cap, msep, forbid) for _ in range(pop)]
    F = [oracle(d) for d in P]
    while not oracle.exhausted():
        def sel():
            idx = rng.choice(pop, tour, replace=False)
            return P[min(idx, key=lambda i: F[i])]
        Q = []
        while len(Q) < pop:
            a, b = to_bits(sel()), to_bits(sel())
            if rng.random() < pc:
                mask = rng.random((N, 3)) < 0.5
                child = np.where(mask, a, b)
            else:
                child = a.copy()
            child ^= rng.random((N, 3)) < pm
            Q.append(repair_joint(child, cap, rng, msep, forbid))
        FQ = []
        for q in Q:
            v = oracle(q)
            if v is None:
                return
            FQ.append(v)
        # elitist replacement
        allP = P + Q; allF = F + FQ
        order = np.argsort(allF)[:pop]
        P = [allP[i] for i in order]; F = [allF[i] for i in order]


def random_joint(oracle, cap, rng, msep=MSEP, forbid=True):
    while not oracle.exhausted():
        if oracle(random_feasible_joint(rng, cap, msep, forbid)) is None:
            return



def run_joint(method, cap, budget, seed, load='uniform'):
    rng = np.random.default_rng(seed)
    o = Oracle(0.15, load, budget)
    info = None
    if method == 'greedy+LS':
        info = greedy_ls_joint(o, cap, rng)
    elif method == 'GA':
        ga_joint(o, cap, rng)
    elif method == 'random':
        random_joint(o, cap, rng)
    return o, info
