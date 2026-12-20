"""Simulated annealing of the local least-squares interpolation error e(C) (grassmann.tex, test 16).
Move: C point c <-> F point f at graph distance 1 or 2; Metropolis with geometric cooling; random start."""
import json, sys
import numpy as np
sys.argv, _a = sys.argv[:1], sys.argv
exec(open("chart_criteria.py").read().split("out = {}")[0])
sys.argv = _a


def local_err(V, isC, rows):
    e = 0.0
    for i in rows:
        if isC[i]: continue
        nb = np.flatnonzero(D2[i] & isC)
        if len(nb) == 0: e += V[i] @ V[i]; continue
        x, *_ = np.linalg.lstsq(V[nb].T, V[i], rcond=None)
        e += np.sum((V[i] - x @ V[nb]) ** 2)
    return e


def anneal(V, nc, moves, t0, t1, seed):
    rng = np.random.default_rng(seed)
    isC = np.zeros(n, bool); isC[rng.permutation(n)[:nc]] = True
    scale = np.sum(V ** 2); acc = 0
    for m in range(moves):
        t = t0 * (t1 / t0) ** (m / moves)
        c = rng.choice(np.flatnonzero(isC))
        fs = np.flatnonzero(D2[c] & ~isC)
        if len(fs) == 0: continue
        f = rng.choice(fs)
        rows = np.flatnonzero(D4[[c, f]].any(0))
        e0 = local_err(V, isC, rows)
        isC[c], isC[f] = False, True
        d = (local_err(V, isC, rows) - e0) / scale
        if d > 0 and rng.random() >= np.exp(-d / t):
            isC[c], isC[f] = True, False                       # reject
        else:
            acc += 1
    return np.flatnonzero(isC), acc


out = {}
cases = [("rbgs", "full coarsening", std, 0.25), ("jacobi", "full coarsening", std, 0.25),
         ("rbgs", "checkerboard", red, 0.5)]
for sm, target, ref, frac in cases:
    V, r = slow_vectors(Ms[sm], int(frac * len(ref)))
    for seed in (0, 1):
        C, acc = anneal(V, len(ref), 40000, 1e-3, 1e-7, seed)
        rec = {"r": r, "overlap": int(len(np.intersect1d(C, ref))), "nc": len(ref), "accepted": acc,
               "ls_err": float(ls_error(V, C)), "ls_err_ref": float(ls_error(V, ref)), "C": C.tolist()}
        out[f"{sm}, {target}, seed {seed}"] = rec
        print(sm, target, seed, {k: v for k, v in rec.items() if k != "C"}, flush=True)
        json.dump(out, open("results/anneal_chart.json", "w"), indent=1)
