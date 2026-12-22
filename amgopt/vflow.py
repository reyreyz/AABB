"""Joint V-cycle flow: minimise F({P_l}) = log sum_k |A_0^{1/2} E_V z_k|^2 over all interpolation weights at once.
E_V : V-cycle error propagator (b = 0): pre multicolour GS (colours in order), coarse correction, post (reversed);
      A_{l+1} = P_l^T A_l P_l recomputed from the P's (sparse, fixed patterns), coarsest level solved exactly.
z_k : fresh probes each step, cov z = A_0^{-1};  Adam on the F-rows of every P_l (C rows fixed = 1);
      the iterate with the smallest F on 32 held-out probes is kept.
Charts and patterns: from ml_full.py (full coarsening on every level).  Start: per-level two-grid flow P, or bilinear.
Usage: PROB=poisson python vflow.py N [steps]"""
import os, sys, json, time
import numpy as np, scipy.sparse as sp, scipy.linalg as sla
POW = int(os.environ.get("POW", "1"))                                 # F_m = (1/m) log sum |A^{1/2} E_V^m z|^2  (m -> inf: 2 log rho)
NARG = sys.argv[1]; STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 600
src = open("ml_full.py").read().split("for name, lv in (")[0]
sys.argv = ["ml_full.py", NARG]; exec(src)                        # -> ours, geo (levels), measure, A0, PROB
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax.ops import segment_sum


def galerkin_triples(Apat, Ppat, nc):
    """A_c[I,J] = sum P[k,I] A[k,m] P[m,J]: index triples (a, p, q) -> output slot, fixed patterns."""
    Ar, Ac_ = Apat; Pr, Pc = Ppat; n = Pr.max() + 1
    byrow = [[] for _ in range(n)]
    for t, r in enumerate(Pr): byrow[r].append(t)
    ta, tp, tq, key = [], [], [], []
    for a, (k, m) in enumerate(zip(Ar, Ac_)):
        for p in byrow[k]:
            for q in byrow[m]: ta.append(a); tp.append(p); tq.append(q); key.append(Pc[p] * nc + Pc[q])
    key = np.array(key); uk, slot = np.unique(key, return_inverse=True)
    return (np.array(ta), np.array(tp), np.array(tq), slot), (uk // nc, uk % nc)


# ---- fixed structure
L = len(ours) - 1                                                  # number of coarse corrections
Apat = []; Ppat = []; Pinit = []; Ginit = []; trip = []; cols = []; sizes = [A0.shape[0]]
A0c = A0.tocoo(); Apat.append((A0c.row, A0c.col)); A0data = A0c.data
for l in range(L):
    Pl = ours[l]["P"].tocoo(); Ppat.append((Pl.row, Pl.col)); Pinit.append(Pl.data)
    Pg = geo[l]["P"].tocsr(); Ginit.append(np.asarray(Pg[Pl.row, Pl.col]).ravel())       # bilinear weights on the same pattern
    nc = ours[l]["P"].shape[1]; sizes.append(nc); cols.append(ours[l]["cols"])
    tr, pat = galerkin_triples(Apat[l], Ppat[l], nc); trip.append(tr); Apat.append(pat)
fixed = [np.isin(Ppat[l][0], np.flatnonzero(np.bincount(Ppat[l][0], minlength=sizes[l]) == 1)) &
         (np.asarray(Pinit[l]) == 1.0) for l in range(L)]           # C rows (single unit entry)
diag_idx = [np.flatnonzero(Apat[l][0] == Apat[l][1]) for l in range(L + 1)]
print("levels", sizes, "P nnz", [len(p) for p in Pinit], "triples", [len(t[0]) for t in trip], flush=True)


def coarse_ops(pds):
    Ad = [jnp.asarray(A0data)]
    for l in range(L):
        ta, tp, tq, slot = trip[l]
        Ad.append(segment_sum(pds[l][tp] * Ad[l][ta] * pds[l][tq], slot, num_segments=len(Apat[l + 1][0])))
    return Ad


def mv(l, Ad, X):
    r, c = Apat[l]; return segment_sum(Ad[l][:, None] * X[c], r, num_segments=sizes[l])


def jsmooth(l, Ad, B, X, order):
    D = jnp.zeros(sizes[l]).at[Apat[l][0][diag_idx[l]]].set(Ad[l][diag_idx[l]])
    for c in order:
        X = X.at[c].add((B[c] - mv(l, Ad, X)[c]) / D[c][:, None])
    return X


def jvcycle(l, Ad, pds, B, X):
    if l == L:
        Ac = jnp.zeros((sizes[L], sizes[L])).at[Apat[L][0], Apat[L][1]].add(Ad[L]); return jnp.linalg.solve(Ac, B)
    X = jsmooth(l, Ad, B, X, cols[l]); Rr = B - mv(l, Ad, X)
    r, c = Ppat[l]
    Rc = segment_sum(pds[l][:, None] * Rr[r], c, num_segments=sizes[l + 1])           # P^T r
    Xc = jvcycle(l + 1, Ad, pds, Rc, jnp.zeros_like(Rc))
    X = X + segment_sum(pds[l][:, None] * Xc[c], r, num_segments=sizes[l])           # x + P x_c
    return jsmooth(l, Ad, B, X, cols[l][::-1])


@jax.jit
def loss(pds, Z):
    Ad = coarse_ops(pds); Y = Z
    for _ in range(POW): Y = jvcycle(0, Ad, pds, jnp.zeros_like(Z), Y)
    return jnp.log(jnp.sum(Y * mv(0, Ad, Y))) / POW


grad = jax.jit(jax.grad(loss))
Lch = np.linalg.cholesky(A0.toarray())
probes = lambda k, rng: sla.solve_triangular(Lch.T, rng.standard_normal((sizes[0], k)), lower=False)   # cov A^{-1}

# gradient check (one F entry, central difference)
pds0 = [jnp.asarray(p) for p in Pinit]; Zc = jnp.asarray(probes(8, np.random.default_rng(1)))
g = grad(pds0, Zc); l_, j_ = 1, int(np.flatnonzero(~fixed[1])[3]); h = 1e-6
pp = [p.copy() for p in Pinit]; pp[l_][j_] += h; lp = float(loss([jnp.asarray(p) for p in pp], Zc))
pp[l_][j_] -= 2 * h; lm = float(loss([jnp.asarray(p) for p in pp], Zc))
print("grad check", float(g[l_][j_]), (lp - lm) / (2 * h), flush=True)


def run(init, tag, steps=STEPS, lr0=3e-3, k=16):
    t0 = time.time(); rng = np.random.default_rng(0); Zv = jnp.asarray(probes(32, np.random.default_rng(7)))
    pds = [jnp.asarray(p) for p in init]; m = [jnp.zeros_like(p) for p in pds]; v = [jnp.zeros_like(p) for p in pds]
    best = (float(loss(pds, Zv)), pds); hist = [(0, best[0])]
    for t in range(steps):
        g = grad(pds, jnp.asarray(probes(k, rng))); lr = lr0 * 0.1 ** (t / steps)
        for l in range(L):
            gl = jnp.where(fixed[l], 0.0, g[l]); m[l] = 0.9 * m[l] + 0.1 * gl; v[l] = 0.999 * v[l] + 0.001 * gl ** 2
            pds[l] = pds[l] - lr * (m[l] / (1 - 0.9 ** (t + 1))) / (jnp.sqrt(v[l] / (1 - 0.999 ** (t + 1))) + 1e-12)
        if t % 25 == 24:
            f = float(loss(pds, Zv)); hist.append((t + 1, f))
            if f < best[0]: best = (f, [p for p in pds])
    print(tag, "held-out F", hist[0][1], "->", best[0], f"{time.time() - t0:.0f}s", flush=True)
    return [np.asarray(p) for p in best[1]], hist


def to_levels(pds):
    lv = []; A = A0.tocsr()
    for l in range(L):
        P = sp.csr_matrix((pds[l], Ppat[l]), shape=(sizes[l], sizes[l + 1]))
        lv.append(dict(A=A, P=P, R=P.T.tocsr(), cols=cols[l], ncol=len(cols[l]))); A = clean(P.T @ A @ P)
    lv.append(dict(A=A)); return lv


res = {"prob": PROB, "N": N0, "sizes": sizes}
for name, init in (("per-level flow", Pinit), ("bilinear", Ginit)):
    res[name] = {"start": measure(to_levels(init))["rho"]}
    pf, hist = run(init, name); res[name]["joint V-flow"] = measure(to_levels(pf))["rho"]; res[name]["hist"] = hist
    print(PROB, name, "V-cycle rho:", res[name]["start"], "->", res[name]["joint V-flow"], flush=True)
json.dump(res, open(f"results/vflow_{PROB}_N{N0}_m{POW}.json", "w"), indent=1)
