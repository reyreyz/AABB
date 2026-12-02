"""Geometric diagnostics for tex/geometry.tex.

(1) projector geometry of the dense k=12 optimum vs the k=1 optimum (Dirichlet eps=0.01):
    ||Q||_2 = 1/sin theta_min(im Q, ker Q), principal angles, Galerkin defect
(2) gauge: gradient is horizontal (P^T grad_P = 0, grad_W W^T = 0); dQ is tangent (QX+XQ=X);
    vertical directions (P h, -h W) give dQ = 0; finite-difference check of dQ
(3) fibre decomposition under coarse translations Gamma_c (periodic): T = (+)_q T_q (4x4, rank 2),
    fibre dimensions of im Q for bilinear / k=1 optimum / dense k=12 optimum,
    stencil bound  ||E||_2 >= max_q sigma_2(T_q)  for one coarse direction per fibre.
"""
import json, sys
import numpy as np
import scipy.linalg as sla
sys.argv, _a = sys.argv[:1], sys.argv
exec(open("aniso_twogrid.py").read().split("results = {}")[0])
sys.argv = _a
import jax.numpy as jnp
from core import Hierarchy, to_dense

out = {}
rng = np.random.default_rng(0)
deg = np.degrees


def theta_min(Q):
    """smallest principal angle between im Q and ker Q (degrees)."""
    return float(deg(sla.subspace_angles(sla.orth(Q), sla.null_space(Q)).min()))


# ---------------------------------------------------------------- (1) Dirichlet eps = 0.01
H = Hierarchy(31, 2, eps=0.01)
A, T = dense_parts(H); n, nc = H.n, H.Ppat[0].shape[1]
z = np.load("results/dense_dirichlet_eps0.01_k12_opt.npz"); P, W = z["P"], z["W"]
G = np.linalg.inv(W @ P); Q = P @ G @ W; Pi = np.eye(n) - Q
U = np.linalg.svd(T)[0][:, :nc]; Q1 = U @ U.T
sT = np.linalg.svd(T, compute_uv=False)
a_im = deg(sla.subspace_angles(sla.orth(P), U))
a_ker = deg(sla.subspace_angles(sla.null_space(W), sla.null_space(U.T)))
d = {"n": n, "nc": nc, "dim_P_manifold": 2 * nc * (n - nc),
     "normQ": float(np.linalg.norm(Q, 2)), "normPi": float(np.linalg.norm(Pi, 2)),
     "theta_min_deg": theta_min(Q), "inv_sin_theta": float(1 / np.sin(np.radians(theta_min(Q)))),
     "theta_min_Q1_deg": theta_min(Q1),
     "angles_im_max": float(a_im.max()), "angles_im_median": float(np.median(a_im)),
     "angles_ker_max": float(a_ker.max()), "angles_ker_median": float(np.median(a_ker)),
     "galerkin_defect": float(np.linalg.norm(A @ Q - (A @ Q).T) / np.linalg.norm(A @ Q)),
     "euclid_orth_defect": float(np.linalg.norm(Q - Q.T) / np.linalg.norm(Q)),
     "rank_T": int((sT > 1e-12 * sT[0]).sum()), "normT": float(sT[0]),
     "sparse_dim_bound": 9 * nc + 9 * nc - nc}
# (2) gauge / tangent checks at (P, W)
k, r = 12, 4
E = Pi @ T
V0, Om = rng.standard_normal((n, r)), rng.standard_normal((n, r))
gP, gW = np.zeros_like(P), np.zeros_like(W)
for t in range(k):
    x = np.linalg.matrix_power(E, t) @ V0
    y = np.linalg.matrix_power(E.T, k - 1 - t) @ Om
    a_ = T @ x; e_ = G @ W @ a_; b_ = Pi @ a_                 # a_t, e_t, b_t
    yh = Pi.T @ y; zc = G.T @ P.T @ y                         # yhat_t, z_t
    gP -= yh @ e_.T; gW -= zc @ b_.T                         # grad_P, grad_W
psi = lambda P_, W_: np.sum(Om * (np.linalg.matrix_power(
    (np.eye(n) - P_ @ np.linalg.solve(W_ @ P_, W_)) @ T, k) @ V0))   # tr(Om^T E^k V0)
dP, dW = rng.standard_normal(P.shape), rng.standard_normal(W.shape)
h = 1e-6
fd = (psi(P + h * dP, W + h * dW) - psi(P - h * dP, W - h * dW)) / (2 * h)
an = np.sum(gP * dP) + np.sum(gW * dW)
dQ = Pi @ dP @ G @ W + P @ G @ dW @ Pi                       # dQ = Pi dP G W + P G dW Pi
Qp = (P + h * dP) @ np.linalg.solve((W + h * dW) @ (P + h * dP), W + h * dW)
Qm = (P - h * dP) @ np.linalg.solve((W - h * dW) @ (P - h * dP), W - h * dW)
Hh = rng.standard_normal((nc, nc))
dQv = Pi @ (P @ Hh) @ G @ W + P @ G @ (-Hh @ W) @ Pi         # vertical direction
d.update({"horiz_P": float(np.linalg.norm(P.T @ gP) / (np.linalg.norm(P) * np.linalg.norm(gP))),
          "horiz_W": float(np.linalg.norm(gW @ W.T) / (np.linalg.norm(W) * np.linalg.norm(gW))),
          "grad_fd_rel": float(abs(fd - an) / abs(an)),
          "tangent_defect": float(np.linalg.norm(Q @ dQ + dQ @ Q - dQ) / np.linalg.norm(dQ)),
          "dQ_fd_rel": float(np.linalg.norm((Qp - Qm) / (2 * h) - dQ) / np.linalg.norm(dQ)),
          "vertical_dQ_rel": float(np.linalg.norm(dQv) / np.linalg.norm(dQ))})
out["dirichlet_eps0.01"] = d
print(json.dumps(d, indent=1))


# ---------------------------------------------------------------- (3) fibres, periodic
def dft2(N):
    F1 = np.fft.fft(np.eye(N), norm="ortho")
    return np.kron(F1, F1)                                    # unitary, index k1*N + k2


def fibres(N):
    """index sets of the n_c fibres: fine frequencies aliasing to one coarse frequency."""
    Nc = N // 2
    return [[(q1 + Nc * s1) * N + (q2 + Nc * s2) for s1 in (0, 1) for s2 in (0, 1)]
            for q1 in range(Nc) for q2 in range(Nc)]


def fibre_weights(B, F, fib):
    """w_q = || Pr_q (orth basis of span B) ||_F^2 ; integer = fibre dimension if Gamma_c-invariant."""
    Bh = F @ sla.orth(B)
    return np.array([np.sum(np.abs(Bh[f]) ** 2) for f in fib])


for eps in [1.0, 0.1, 0.01, 0.001]:
    N = 32
    H = Hierarchy(N, 2, eps=eps, bc="periodic", shift=1e-6)
    A, T = dense_parts(H); n, nc = H.n, H.Ppat[0].shape[1]
    F = dft2(N); fib = fibres(N)
    Th = F @ T @ F.conj().T
    off = np.linalg.norm(Th - sla.block_diag(*[Th[np.ix_(f, f)] for f in fib])[np.ix_(
        np.argsort(np.concatenate(fib)), np.argsort(np.concatenate(fib)))]) / np.linalg.norm(Th)
    sq = np.array([np.linalg.svd(Th[np.ix_(f, f)], compute_uv=False) for f in fib])   # (nc, 4)
    P0 = np.asarray(to_dense(H.Ppat[0], H.theta0["P"][0]))
    U = np.linalg.svd(T)[0][:, :nc]
    hist = lambda w: {str(v): int(c) for v, c in zip(*np.unique(np.round(w, 2), return_counts=True))}
    rec = {"block_offdiag_rel": float(off),
           "fibre_rank_T_counts": hist((sq > 1e-10 * sq.max()).sum(1)),
           "stencil_bound_max_sigma2": float(sq[:, 1].max()),
           "fibre_w_bilinear": hist(fibre_weights(P0, F, fib)),
           "fibre_w_opt_k1": hist(fibre_weights(U, F, fib)),
           "sigma_nc_plus_1_T": float(np.linalg.svd(T, compute_uv=False)[nc])}
    S = json.load(open("results/aniso_twogrid_n1000.json"))[f"periodic_eps{eps:g}"]
    rec["c1_bilinear"] = S["bilinear"][0][0]; rec["c1_opt"] = S["opt-2"][0][0]
    try:
        zz = np.load(f"results/dense_periodic_eps{eps:g}_k12_opt.npz")
        w = fibre_weights(zz["P"], F, fib)
        rec["fibre_w_dense_k12_quantiles"] = [float(v) for v in np.quantile(w, [0, 0.1, 0.5, 0.9, 1])]
        rec["fibre_w_dense_k12_hist"] = {f"[{lo:.1f},{lo+0.5:.1f})": int(((w >= lo) & (w < lo + 0.5)).sum())
                                         for lo in np.arange(0, 3, 0.5)}
        # how far im P_dense is from Gamma_c-invariant: shift by 2 in x
        Sx = np.roll(np.eye(n).reshape(n, N, N), 2, axis=1).reshape(n, n)
        Qo = sla.orth(zz["P"]); Por = Qo @ Qo.T
        rec["invariance_defect"] = float(np.linalg.norm((np.eye(n) - Por) @ Sx @ Qo) / np.sqrt(nc))
    except FileNotFoundError:
        pass
    out[f"periodic_eps{eps:g}"] = rec
    print(f"periodic eps={eps:g}:", json.dumps(rec))

json.dump(out, open("results/geometry_checks.json", "w"), indent=1)
