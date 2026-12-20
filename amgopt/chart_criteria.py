"""Which chart criterion recovers full coarsening / checkerboard for Poisson?  (grassmann.tex, test 16)

V_r : r slowest vectors of T T* (cut at a spectral gap).
(1) rectangular max-volume: C maximising log det(V_C^T V_C), |C| = nc > r (greedy leverage + exchange refinement).
(2) local least-squares interpolation error  e(C) = sum_{i in F} min_x |V_i - x V_{N_i(C)}|^2 / |V|^2,
    N_i(C) = C points within graph distance 2 of i; greedy local exchanges from random C.
Both compared with the classical charts (standard full coarsening, red points).
"""
import json, sys
import numpy as np
import scipy.linalg as sla
from core import Hierarchy, to_dense
import jax.numpy as jnp

N = 31; n = N * N; I = np.eye(n)
H = Hierarchy(N, 2, eps=1.0)
A = np.asarray(to_dense(H.Ap0, jnp.asarray(H.Av0)))
ij = np.stack(np.unravel_index(np.arange(n), (N, N)), 1)
red = np.flatnonzero(ij.sum(1) % 2 == 0)
std = np.flatnonzero((ij[:, 0] % 2 == 1) & (ij[:, 1] % 2 == 1))
Ab = np.abs(A) > 0
D2 = np.linalg.matrix_power(Ab.astype(int), 2) > 0
Ms = {"rbgs": np.asarray(to_dense(H.Ap0, H.theta0["Mpre"][0])), "jacobi": 0.8 * np.diag(1 / np.diag(A))}
rng = np.random.default_rng(0)


def slow_vectors(M, r_target):
    Mbar = M + M.T - M @ A @ M.T
    mu, V = sla.eigh(A, np.linalg.inv(Mbar))
    gaps = np.flatnonzero(np.diff(mu) > 1e-8) + 1                 # admissible cuts
    r = int(gaps[np.argmin(np.abs(gaps - r_target))])
    return np.linalg.qr(V[:, :r])[0], r


def rect_maxvol(V, nc):
    """Greedy D-optimal rows: start pivoted QR (r rows), add rows of largest leverage, then exchange refinement."""
    n, r = V.shape
    C = list(sla.qr(V.T, pivoting=True, mode="r")[1][:r])
    while len(C) < nc:
        G = np.linalg.inv(V[C].T @ V[C])
        lev = np.einsum("ij,jk,ik->i", V, G, V); lev[C] = -1
        C.append(int(np.argmax(lev)))                             # det gain factor 1 + lev
    C = np.array(C)
    for sweep in range(20):                                       # exchanges: maximise log det(V_C^T V_C)
        improved = False
        base = np.linalg.slogdet(V[C].T @ V[C])[1]
        G = np.linalg.inv(V[C].T @ V[C])
        lev = np.einsum("ij,jk,ik->i", V, G, V)
        F = np.setdiff1d(np.arange(n), C)
        for j in np.argsort(lev[C])[:20]:                         # weakest C points
            i = F[np.argmax(lev[F])]
            C2 = C.copy(); C2[j] = i
            if np.linalg.slogdet(V[C2].T @ V[C2])[1] > base + 1e-10:
                C = C2; improved = True; break
        if not improved:
            break
    return C


def ls_error(V, C):
    isC = np.zeros(n, bool); isC[C] = True
    e = 0.0
    for i in np.flatnonzero(~isC):
        nb = np.flatnonzero(D2[i] & isC)
        if len(nb) == 0:
            e += V[i] @ V[i]; continue
        x, *_ = np.linalg.lstsq(V[nb].T, V[i], rcond=None)
        e += np.sum((V[i] - x @ V[nb]) ** 2)
    return e / np.sum(V ** 2)


def ls_greedy(V, C0, sweeps=6):
    """Local exchanges c <-> neighbour f (distance 1) accepted if e(C) decreases (evaluated on the affected rows)."""
    C = np.array(C0); isC = np.zeros(n, bool); isC[C] = True
    def local_err(isC, rows):
        e = 0.0
        for i in rows:
            if isC[i]: continue
            nb = np.flatnonzero(D2[i] & isC)
            if len(nb) == 0: e += V[i] @ V[i]; continue
            x, *_ = np.linalg.lstsq(V[nb].T, V[i], rcond=None)
            e += np.sum((V[i] - x @ V[nb]) ** 2)
        return e
    nacc = 0
    for s in range(sweeps):
        acc = 0
        for c in rng.permutation(np.flatnonzero(isC)):
            if not isC[c]: continue
            best = (0.0, None)
            for f in np.flatnonzero(Ab[c] & ~isC):
                rows = np.flatnonzero(D4[[c, f]].any(0))             # rows whose fit can change
                e0 = local_err(isC, rows)
                isC2 = isC.copy(); isC2[c] = False; isC2[f] = True
                d = local_err(isC2, rows) - e0
                if d < best[0]: best = (d, f)
            if best[1] is not None:
                isC[c] = False; isC[best[1]] = True; acc += 1
        nacc += acc
        if acc == 0: break
    return np.flatnonzero(isC), nacc


D4 = np.linalg.matrix_power(Ab.astype(int), 4) > 0
out = {}
for sm, M in Ms.items():
    for target, nc, ref in (("full coarsening", len(std), std), ("checkerboard", len(red), red)):
        res = {}
        for frac in (0.25, 0.5):
            V, r = slow_vectors(M, int(frac * nc))
            Crm = rect_maxvol(V, nc)
            lv = lambda C: float(np.linalg.slogdet(V[C].T @ V[C])[1])
            Cls, nacc = ls_greedy(V, rng.permutation(n)[:nc])
            rec = {"r": r,
                   "rectmaxvol_overlap": int(len(np.intersect1d(Crm, ref))), "logdet_found": lv(Crm), "logdet_ref": lv(ref),
                   "ls_err_ref": ls_error(V, ref), "ls_err_rectmaxvol": ls_error(V, Crm),
                   "ls_greedy_overlap": int(len(np.intersect1d(Cls, ref))), "ls_err_greedy": ls_error(V, Cls),
                   "ls_greedy_exchanges": nacc, "C_rect": Crm.tolist(), "C_ls": Cls.tolist()}
            res[f"r={r}"] = rec
            print(sm, target, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items() if not k.startswith("C_")}, flush=True)
        out[f"{sm}, {target}"] = res
json.dump(out, open("results/chart_criteria.json", "w"), indent=1)
