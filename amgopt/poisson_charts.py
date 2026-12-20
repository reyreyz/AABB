"""Does the chart-finding flow recover full coarsening / checkerboard for Poisson? (grassmann.tex, test 16)

Riccati phase only: P <- G P, G = T T*, exchanges to |X| <= 1 after each step (section 12), from several starts.
Smoothers: red-black Gauss-Seidel (as in the note) and omega-Jacobi (omega = 4/5).
"""
import json, sys
import numpy as np
import scipy.linalg as sla
sys.argv, _a = sys.argv[:1], sys.argv
import joint_cf_flow as J
from core import Hierarchy, to_dense
import jax.numpy as jnp
sys.argv = _a

N = 31; n = N * N
I = np.eye(n)
H = Hierarchy(N, 2, eps=1.0)
A = np.asarray(to_dense(H.Ap0, jnp.asarray(H.Av0)))
ij = np.stack(np.unravel_index(np.arange(n), (N, N)), 1)
red = np.flatnonzero(ij.sum(1) % 2 == 0)                         # 481 points, relaxed first by RB-GS
black = np.flatnonzero(ij.sum(1) % 2 == 1)
std = np.flatnonzero((ij[:, 0] % 2 == 1) & (ij[:, 1] % 2 == 1))  # full coarsening, 225 points
Ms = {"rbgs": np.asarray(to_dense(H.Ap0, H.theta0["Mpre"][0])), "jacobi": 0.8 * np.diag(1 / np.diag(A))}


def riccati(G, C0, X0, steps, rng):
    nc = len(C0); C = np.array(C0)
    P = np.zeros((n, nc)); P[C, np.arange(nc)] = 1
    F = np.setdiff1d(np.arange(n), C); P[F] = X0[F] if X0 is not None else 0.0
    changes = []
    for t in range(steps):
        V = np.linalg.qr(G @ P)[0]                               # range move (12.4)
        if np.linalg.svd(V[C], compute_uv=False).min() < 1e-8:   # chart lost: pivoted QR
            C = sla.qr(V.T, pivoting=True, mode="r")[1][:nc]
        C_old = C.copy()
        C, P = J.maxvol(V, C)                                    # chart move: exchanges to |X| <= 1
        changes.append(int(nc - len(np.intersect1d(C, C_old))))
    return C, P, V, changes


def logvol(V, C):
    return float(np.linalg.slogdet(V[C])[1])


out = {}
rng = np.random.default_rng(0)
for sm, M in Ms.items():
    T, Ts = I - M @ A, I - M.T @ A
    G = T @ Ts
    Mbar = M + M.T - M @ A @ M.T
    mu, Vall = sla.eigh(A, np.linalg.inv(Mbar))
    for target, nc in (("full coarsening", len(std)), ("checkerboard", len(red))):
        Vs = np.linalg.qr(Vall[:, :nc])[0]                       # U_star (reference only)
        ref = std if nc == len(std) else red
        refs = {"standard": std} if nc == len(std) else {"red": red, "black": black[:nc] if len(black) >= nc else None}
        starts = {"random 1": rng.permutation(n)[:nc], "random 2": rng.permutation(n)[:nc],
                  "pivoted QR of a random block": sla.qr(rng.standard_normal((nc, n)), pivoting=True, mode="r")[1][:nc]}
        if nc == len(std):
            starts["standard, bilinear"] = None
        res = {"mu_gap": float(mu[nc] - mu[nc - 1]), "1-mu_nc1": float(1 - mu[nc]),
               "cos_ref_chart_Ustar": float(np.linalg.svd(Vs[ref], compute_uv=False).min())}
        if np.linalg.svd(Vs[ref], compute_uv=False).min() > 1e-8:
            Pref = Vs @ np.linalg.inv(Vs[ref])
            res["ref_chart_maxX"] = float(np.abs(np.delete(Pref, ref, 0)).max())
            res["ref_logvol"] = logvol(Vs, ref)
        for name, C0 in starts.items():
            if C0 is None:
                Pb = np.asarray(to_dense(H.Ppat[0], H.theta0["P"][0]))
                C0 = np.array([np.flatnonzero(Pb[:, j] == 1.0)[0] for j in range(Pb.shape[1])])
                C, P, V, ch = riccati(G, C0, Pb, 300, rng)
            else:
                C, P, V, ch = riccati(G, C0, None, 300, rng)
            cosU = np.linalg.svd(Vs.T @ V, compute_uv=False).min()
            r = {"overlap_ref": int(len(np.intersect1d(C, ref))), "nc": nc,
                 "changes_per_50": [int(sum(ch[i:i + 50])) for i in range(0, 300, 50)],
                 "sin_to_Ustar": float(np.sqrt(max(0, 1 - cosU ** 2))),
                 "logvol_found": logvol(V, C), "maxX": float(np.abs(np.delete(P, C, 0)).max()),
                 "normEA": J.dense_measures(A, P, M)["normEA"], "C": C.tolist()}
            if "ref_logvol" in res:
                r["logvol_ref_same_point"] = logvol(V, ref)
            res[name] = r
            print(sm, target, name, {k: v for k, v in r.items() if k != "C"}, flush=True)
        print(sm, target, {k: v for k, v in res.items() if not isinstance(v, dict)}, flush=True)
        out[f"{sm}, {target}"] = res
json.dump(out, open("results/poisson_charts.json", "w"), indent=1)
