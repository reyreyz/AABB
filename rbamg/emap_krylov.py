"""E vs E' as preconditioners in right-preconditioned GMRES(restart) with strict work counting
(cycle work + matvec nnz(A) + Gram-Schmidt 2(j+1)n + update), in units of nnz(A_0).  tol: relative residual."""
import numpy as np, emap as E


def gmres_wu(A, b, prec, solver, tol=1e-8, maxit=300, restart=30):
    n = len(b); nnz = A.nnz; x = np.zeros(n); nb = np.linalg.norm(b); res, wus = [1.0], [0.0]; it = 0
    while it < maxit:
        r = b - A @ x; solver.work += nnz + n; beta = np.linalg.norm(r)
        if beta / nb < tol: break
        V = [r / beta]; Z = []; H = np.zeros((restart + 1, restart)); g = np.zeros(restart + 1); g[0] = beta
        for j in range(restart):
            z = prec(V[j]); Z.append(z); w = A @ z; solver.work += nnz
            for i in range(j + 1): H[i, j] = w @ V[i]; w = w - H[i, j] * V[i]
            solver.work += 4 * (j + 1) * n
            H[j + 1, j] = np.linalg.norm(w); V.append(w / H[j + 1, j] if H[j + 1, j] > 0 else w)
            y, *_ = np.linalg.lstsq(H[:j + 2, :j + 1], g[:j + 2], rcond=None)
            rel = np.linalg.norm(g[:j + 2] - H[:j + 2, :j + 1] @ y) / nb; it += 1
            res.append(rel); wus.append(solver.work / solver.nnz0)
            if rel < tol or it >= maxit: break
        x = x + np.array(Z).T @ y; solver.work += (j + 1) * n
        if res[-1] < tol: break
    rt = np.linalg.norm(b - A @ x) / nb
    return x, rt, it, solver.work / solver.nnz0, res, wus


def run_k(A, method, rung, tol=1e-8, maxit=300, seed=0):
    b = A @ np.random.default_rng(seed).standard_normal(A.shape[0])
    try:
        levs, lu, Ac = E.build(A, method, rung); S = E.Solver(levs, lu, Ac)
        prec = lambda v: S.cyc(0, v, np.zeros_like(v))
        x, rt, it, wu, res, wus = gmres_wu(A, b, prec, S, tol, maxit)
        return dict(ok=bool(rt < 10 * tol), it=it, wu=wu, rt=rt, oc=E.opcx(levs, Ac))
    except Exception as ex: return dict(ok=False, err=repr(ex)[:100])
