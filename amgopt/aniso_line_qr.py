"""QR CF splitting with line smoothers for  -eps u_xx - u_yy  (x = first index weak, y = second index strong).

Smoothers (T = 1 - M A, M = (1 - T) A^{-1} formed densely):
  yline-jacobi : damped (omega = 0.8) block Jacobi, blocks = y-lines (fixed x), i.e. along the strong coupling
  yline-zebra  : zebra line Gauss-Seidel on y-lines, even x-lines first, then odd
  xline-zebra  : zebra line Gauss-Seidel on x-lines (along the weak coupling), even y-lines first
C = first n_c pivots of column-pivoted QR of G = T T*.  Judge: ||E||_A with P = [-A_FF^{-1} A_FC; 1].
Usage: python aniso_line_qr.py eps
"""
import json, sys
import numpy as np
import scipy.linalg as sla
from core import Hierarchy, to_dense
import jax.numpy as jnp

eps = float(sys.argv[1]) if len(sys.argv) > 1 else 0.01
N = 31; n = N * N; I = np.eye(n)
A = np.asarray(to_dense(*(lambda H: (H.Ap0, jnp.asarray(H.Av0)))(Hierarchy(N, 2, eps=eps))))
Ainv = np.linalg.inv(A)
w_, Q_ = np.linalg.eigh(A); Ah, Aih = (Q_ * np.sqrt(w_)) @ Q_.T, (Q_ / np.sqrt(w_)) @ Q_.T
ij = np.stack(np.unravel_index(np.arange(n), (N, N)), 1)
ylines = [np.flatnonzero(ij[:, 0] == i) for i in range(N)]       # fixed x, varying y (strong direction)
xlines = [np.flatnonzero(ij[:, 1] == j) for j in range(N)]       # fixed y, varying x (weak direction)


def block_inv(lines):
    B = np.zeros((n, n))
    for L in lines:
        B[np.ix_(L, L)] = np.linalg.inv(A[np.ix_(L, L)])
    return B


def zebra(lines):
    T = I.copy()
    for colour in (0, 1):                                           # even lines first, then odd
        B = block_inv(lines[colour::2]); T = (I - B @ A) @ T
    return T


Ts = {"yline-jacobi": I - 0.8 * block_inv(ylines) @ A, "yline-zebra": zebra(ylines), "xline-zebra": zebra(xlines)}
refs = {"semi x (x odd)": np.flatnonzero(ij[:, 0] % 2 == 1), "semi y (y odd)": np.flatnonzero(ij[:, 1] % 2 == 1),
        "full": np.flatnonzero((ij[:, 0] % 2 == 1) & (ij[:, 1] % 2 == 1)), "checkerboard": np.flatnonzero(ij.sum(1) % 2 == 0),
        "x even lines": np.flatnonzero(ij[:, 0] % 2 == 0), "y even lines": np.flatnonzero(ij[:, 1] % 2 == 0)}


def normEA(C, T):
    F = np.setdiff1d(np.arange(n), C)
    P = np.zeros((n, len(C))); P[C, np.arange(len(C))] = 1
    P[F] = -np.linalg.solve(A[np.ix_(F, F)], A[np.ix_(F, C)])
    E = (I - P @ np.linalg.solve(P.T @ A @ P, P.T @ A)) @ T
    return float(np.linalg.norm(Ah @ E @ Aih, 2))


def structure(C):
    """Number of x-indices (y-lines) and y-indices (x-lines) occupied by C, and fraction of C with a C neighbour in x / y."""
    isC = np.zeros((N, N), bool); isC[ij[C, 0], ij[C, 1]] = True
    nx = np.zeros_like(isC); nx[1:] |= isC[:-1]; nx[:-1] |= isC[1:]
    ny = np.zeros_like(isC); ny[:, 1:] |= isC[:, :-1]; ny[:, :-1] |= isC[:, 1:]
    return {"y-lines used": int(isC.any(1).sum()), "x-lines used": int(isC.any(0).sum()),
            "C-nbr in x": round(float(nx[isC].mean()), 3), "C-nbr in y": round(float(ny[isC].mean()), 3)}


out = {"eps": eps}
rng = np.random.default_rng(0)
for sm, T in Ts.items():
    M = (I - T) @ Ainv
    G = T @ (I - M.T @ A)                                           # T T*,  T* = 1 - M^T A
    R, piv = sla.qr(G, pivoting=True, mode="r")
    res = {"Rkk": np.abs(np.diag(R))[:600].tolist(),
           "refs": {k: normEA(Rf, T) for k, Rf in refs.items()},
           "random": {nc: [normEA(np.sort(rng.permutation(n)[:nc]), T) for _ in range(2)] for nc in (465, 225)}}
    print(f"eps={eps} {sm} refs", {k: round(v, 3) for k, v in res["refs"].items()},
          "random", {k: [round(x, 3) for x in v] for k, v in res["random"].items()}, flush=True)
    for nc in (465, 496, 225):
        C = np.sort(piv[:nc])
        ov = {k: int(len(np.intersect1d(C, Rf))) for k, Rf in refs.items() if len(Rf) == nc}
        res[f"nc={nc}"] = {"overlap": ov, "normEA": normEA(C, T), "structure": structure(C), "C": C.tolist()}
        print(f"eps={eps} {sm} nc={nc}: QR overlap {ov} normEA {res[f'nc={nc}']['normEA']:.3f} {structure(C)}", flush=True)
    out[sm] = res
    json.dump(out, open(f"results/aniso_line_qr_{eps:g}.json", "w"), indent=1)
