"""Two-grid study: anisotropic diffusion  -eps u_xx - u_yy, Dirichlet and periodic BCs.

E = Pi T,  Pi = I - P (RAP)^{-1} R A,  T = I - M A  (one pre-smoothing sweep, paper eq. 2.5),
M = red-black Gauss-Seidel.  Average convergence rate  c_j = ||E^j||_2^{1/j}.

methods
  bilinear    P bilinear, R = P^T
  ideal       P = [-A_ff^{-1} A_fc; I],  R = P^T = [-A_cf A_ff^{-1}, I]
  opt-2       P = U_nc,  R = U_nc^T A^{-1},  T = U S V^T            (k=1 optimum, ||.||_2,  paper 5.1)
  opt-A       P = A^{-1/2} U_nc,  R = P^T,  A^{1/2} T A^{-1/2} = U S V^T   (k=1 optimum, ||.||_A, 5.2)
  opt-rho     P = right invariant subspace of T (top nc |lambda|), R = (left)^T A^{-1}
              -> rho(E) = |lambda_{nc+1}(T)|                                  (asymptotic optimum, 5.3)
  ours P,R      sparse P (bilinear pattern), R (P^T pattern), M fixed; optimised for k (method.tex)
  ours P,R,M    + M on the pattern of A
  ours R=P^T,M  Galerkin (R tied to P) + M
Periodic: A + shift*I (shift 1e-6) and constant-preserving P (P <- P/rowsum).
"""
import argparse, json, time
import numpy as np
import scipy.linalg as sla
import jax
import jax.numpy as jnp
from core import Hierarchy, make_E, to_dense
from objective import optimise

ap = argparse.ArgumentParser()
ap.add_argument("--N", type=int, nargs=2, default=[31, 32], help="Dirichlet N, periodic N")
ap.add_argument("--eps", type=float, nargs="+", default=[1.0, 0.1, 0.01, 0.001])
ap.add_argument("--k", type=int, default=12); ap.add_argument("--J", type=int, default=24)
ap.add_argument("--iters", type=int, default=1500); ap.add_argument("--lr", type=float, default=3e-3)
ap.add_argument("--seeds", type=int, default=2); ap.add_argument("--shift", type=float, default=1e-6)
ap.add_argument("--norm", default="fro"); ap.add_argument("--out", default="aniso_results.json")
a = ap.parse_args()
NU = (1, 0)
VARIANTS = [("ours P,R", False, ("Mpre", "Mpost")),        # smoother fixed (= the one in T)
            ("ours P,R,M", False, ("Mpost",)),             # + smoother
            ("ours R=P^T,M", True, ("Mpost",))]            # Galerkin + smoother


def dense_parts(H):
    A = np.asarray(to_dense(H.Ap0, jnp.asarray(H.Av0)))
    M = np.asarray(to_dense(H.Ap0, H.theta0["Mpre"][0]))
    T = np.eye(H.n) - M @ A                                  # T = I - M A
    return A, T


def E_of(A, T, P, R):
    E = (np.eye(len(A)) - P @ np.linalg.solve(R @ A @ P, R @ A)) @ T      # E = Pi T
    if np.iscomplexobj(E):
        assert np.abs(E.imag).max() < 1e-8 * max(1.0, np.abs(E.real).max()), "complex E"
        E = E.real
    return E


def ideal_P(H, A):
    N = H.N
    o = 0 if H.bc == "periodic" else 1
    I, J = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    isC = (((I - o) % 2) == 0) & (((J - o) % 2) == 0)
    if H.bc != "periodic":
        isC &= (I >= 1) & (J >= 1)
    C = np.flatnonzero(isC.ravel()); F = np.flatnonzero(~isC.ravel())   # C ordered like coarse grid
    P = np.zeros((H.n, len(C)))
    P[C, np.arange(len(C))] = 1.0
    P[F] = -np.linalg.solve(A[np.ix_(F, F)], A[np.ix_(F, C)])   # P_F = -A_ff^{-1} A_fc
    return P


def optimal(A, T, nc):
    out = {}
    U, s, _ = np.linalg.svd(T)                                # 5.1: G = I
    out["opt-2"] = (U[:, :nc], U[:, :nc].T @ np.linalg.inv(A))
    lam, Q = np.linalg.eigh(A)                                # 5.2: G = A
    Ah, Aih = (Q * np.sqrt(lam)) @ Q.T, (Q / np.sqrt(lam)) @ Q.T
    Ua, _, _ = np.linalg.svd(Ah @ T @ Aih)
    PA = Aih @ Ua[:, :nc]
    out["opt-A"] = (PA, PA.T)
    Vr, lamT = real_eigbasis(T)                               # 5.3: T V = V Lambda (real blocks)
    Vi = np.linalg.inv(Vr)                                    # rows = left invariant subspaces
    P, RA = Vr[:, :nc], Vi[:nc]                               # nc largest |lambda| (ties: any)
    out["opt-rho"] = (P, RA @ np.linalg.inv(A))               # P = V_1, R = (V^{-1})_1 A^{-1}
    inv_res = np.linalg.norm(T @ P - P @ (RA @ T @ P)) / np.linalg.norm(T)   # invariance check
    ev = np.abs(lamT)
    info = {"gap": float((ev[nc - 1] - ev[nc]) / ev[nc - 1]), "condV": float(np.linalg.cond(Vr)),
            "lam_nc1": float(ev[nc]), "inv_res": float(inv_res)}
    return out, info


def real_eigbasis(T, tol=1e-7):
    """Real basis V of eigen-/invariant subspaces of T, ordered by |lambda| descending; each
    cluster of equal eigenvalues gets a real orthonormal basis, so any leading block is invariant
    (complex pairs are kept together)."""
    lam, V = np.linalg.eig(T)
    o = np.lexsort((np.abs(lam.imag) > tol, -np.round(np.abs(lam), 10)))
    lam, V = lam[o], V[:, o]
    blocks, used, i, n = [], np.zeros(len(lam), bool), 0, len(lam)
    for i in range(n):
        if used[i]:
            continue
        grp = np.flatnonzero(~used & (np.abs(lam - lam[i]) < tol * (1 + abs(lam[i]))))
        if abs(lam[i].imag) > tol:                            # add the conjugate cluster
            grp = np.union1d(grp, np.flatnonzero(~used & (np.abs(lam - lam[i].conj()) < tol * (1 + abs(lam[i])))))
        used[grp] = True
        B = np.hstack([V[:, grp].real, V[:, grp].imag])
        U, sv, _ = np.linalg.svd(B, full_matrices=False)
        blocks.append((U[:, :len(grp)], lam[grp]))
    Vr = np.hstack([b[0] for b in blocks]); lamr = np.concatenate([b[1] for b in blocks])
    return Vr, lamr


def rates(E, J):
    c, Ej = [], np.eye(len(E))
    for j in range(1, J + 1):
        Ej = Ej @ E
        c.append(np.linalg.norm(Ej, 2) ** (1.0 / j))          # ||E^j||_2^{1/j}
    rho = np.abs(np.linalg.eigvals(E)).max()
    return np.array(c), float(rho)


results = {}
for bc, N in [("dirichlet", a.N[0]), ("periodic", a.N[1])]:
    for eps in a.eps:
        tag = f"{bc}_eps{eps:g}"
        H = Hierarchy(N, 2, eps=eps, bc=bc, shift=a.shift if bc == "periodic" else 0.0,
                      normalize_P=(bc == "periodic"))
        A, T = dense_parts(H)
        nc = H.Ppat[0].shape[1]
        X1 = jax.jit(make_E(H, "V", NU, k=1, remat=False)[0])
        Ed = lambda th: np.asarray(X1(th, jnp.eye(H.n)))
        res = {}
        Eb = Ed(H.theta0)
        P0 = np.asarray(to_dense(H.Ppat[0], H.theta0["P"][0]))
        assert np.abs(Eb - E_of(A, T, P0, P0.T)).max() < 1e-10           # code == formula
        res["bilinear"] = rates(Eb, a.J)
        Pi = ideal_P(H, A)
        res["ideal"] = rates(E_of(A, T, Pi, Pi.T), a.J)
        opt, info = optimal(A, T, nc)
        for name, (P, R) in opt.items():
            res[name] = rates(E_of(A, T, P, R), a.J)
        p, probes = (32.0, 0) if a.norm == "2" else (2.0, 8)
        for name, tie, frz in VARIANTS:
            Ht = Hierarchy(N, 2, eps=eps, bc=bc, shift=a.shift if bc == "periodic" else 0.0,
                           normalize_P=(bc == "periodic"), tie_R=tie)
            Xk, XTk = make_E(Ht, "V", NU, k=a.k)
            X1t = jax.jit(make_E(Ht, "V", NU, k=1, remat=False)[0])
            runs = []
            for sd in range(a.seeds):
                t0 = time.time()
                th, _, _ = optimise(Xk, XTk, Ht.theta0, Ht.n, r=16, p=p, n_probe=probes, iters=a.iters,
                                    lr=a.lr, seed=sd, freeze=frz)
                runs.append((rates(np.asarray(X1t(th, jnp.eye(Ht.n))), a.J), time.time() - t0))
            ck = [r_[0][0][a.k - 1] for r_ in runs]
            best = int(np.argsort(ck)[len(ck) // 2])                         # median run
            res[name] = runs[best][0]
            res[name + " spread"] = (float(min(ck)), float(max(ck)))
            res[name + " time"] = float(np.mean([r_[1] for r_ in runs]))
        results[tag] = {key: ([v[0].tolist(), v[1]] if isinstance(v, tuple) and len(v) == 2
                              and isinstance(v[0], np.ndarray) else v) for key, v in res.items()}
        results[tag].update(nc=nc, n=H.n, **info)
        line = "  ".join(f"{m}={res[m][0][a.k-1]:.3f}" for m in
                         ["bilinear", "ideal", "opt-2", "opt-A", "opt-rho"] + [v[0] for v in VARIANTS])
        print(f"{tag:22s} c_{a.k}: {line}", flush=True)
        json.dump(results, open(a.out, "w"), indent=1)
