# J-fold closure: J=0 drops the CR term, J->inf is the closure of (3.1). Scheme from iterates vs operator formula.
import numpy as np
rng = np.random.default_rng(1); mp = np.linalg.matrix_power
n, nc, k = 14, 5, 3
A = np.diag(4 + rng.random(n)) - 0.6 * rng.random((n, n)); A += np.diag(np.abs(A).sum(1) - np.diag(A) + 0.5)
Mi = np.linalg.inv(np.tril(A)); Ah = Mi @ A; T = np.eye(n) - Ah; I = np.eye(n)
G = rng.standard_normal((n, n)); P, Q = G[:, :nc], G[:, nc:]; Gi = np.linalg.inv(G); Pb, Qb = Gi[:nc], Gi[nc:]
R = rng.standard_normal((nc, n)); K = Qb @ T @ Q; Tk = mp(T, k); S = Q @ mp(K, k) @ Qb
Pl = [P] + [Q @ mp(K, l - 1) @ Qb @ T @ P for l in range(1, k + 1)]
rho = lambda X: max(abs(np.linalg.eigvals(X)))
def ops(LI, LC):
    PI = sum(Pl[l] for l in LI); PC = sum(Pl[l] for l in LC)
    Pi = PI @ np.linalg.solve(R @ Ah @ PC, R @ Ah)
    DI = Tk - sum(Pl[l] @ Pb @ mp(T, k - l) for l in LI) - S
    DC = Tk - sum(Pl[l] @ Pb @ mp(T, k - l) for l in LC) - S
    B = DI - Pi @ DC; Mn = (I - Pi) @ S
    return B, Mn
def E_J(LI, LC, J):                      # E_J = sum_{j<=J} M^j B + M^{J+1}
    B, Mn = ops(LI, LC); return sum(mp(Mn, j) @ B for j in range(J + 1)) + mp(Mn, J + 1)
def E_inf(LI, LC):
    B, Mn = ops(LI, LC); return np.linalg.solve(I - Mn, B)
def scheme(LI, LC, J, e0):
    xs = rng.standard_normal(n); b = A @ xs; x = [xs - e0]
    for _ in range(k): x.append(x[-1] + Mi @ (b - A @ x[-1]))
    rh = Mi @ (b - A @ x[k]); d = [Pb @ (x[k] - x[k - l]) for l in range(k + 1)]; g = Qb @ (x[k] - x[0])
    PC = sum(Pl[l] for l in LC); PI = sum(Pl[l] for l in LI); Kk = mp(K, k)
    eps = None
    for j in range(J + 1):                # j=0: CR term dropped; j>=1: closure fed by previous correction
        f0 = np.zeros(n - nc) if eps is None else Qb @ eps + g
        es = np.linalg.solve(R @ Ah @ PC, R @ rh - R @ Ah @ (sum(Pl[l] @ d[l] for l in LC) + Q @ Kk @ f0))
        eps = PI @ es + sum(Pl[l] @ d[l] for l in LI) + Q @ Kk @ f0
    return xs - (x[k] + eps)
E0 = rng.standard_normal((n, 3))
for LI, LC, nm in [((0, 1, 2, 3), (0, 1, 2, 3), "complete memory"), ((0, 1), (0, 2), "partial memory"), ((0,), (0,), "Markovian memory")]:
    B, Mn = ops(LI, LC); Ei = E_inf(LI, LC)
    print(f"{nm}: rho(M) = {rho(Mn):.3f}")
    for J in (0, 1, 2, 3, 5, 10, 40):
        EJ = E_J(LI, LC, J); err = max(np.abs(scheme(LI, LC, J, e) - EJ @ e).max() for e in E0.T)
        alt = np.abs(EJ - (Ei + mp(Mn, J + 1) @ (I - Ei))).max()
        print(f"  J={J:2d}  rho(E_J)={rho(EJ):.3e}  |E_J-E_inf|={np.abs(EJ-Ei).max():.1e}  |scheme-formula|={err:.1e}  |identity|={alt:.1e}")
# continuous weight theta on the closure term in both places: E = (I - theta M)^{-1} (B + (1-theta) M)
def scheme_theta(LI, LC, th, e0):
    xs = rng.standard_normal(n); b = A @ xs; x = [xs - e0]
    for _ in range(k): x.append(x[-1] + Mi @ (b - A @ x[-1]))
    rh = Mi @ (b - A @ x[k]); d = [Pb @ (x[k] - x[k - l]) for l in range(k + 1)]; g = Qb @ (x[k] - x[0])
    PC = sum(Pl[l] for l in LC); PI = sum(Pl[l] for l in LI); Z = th * Q @ mp(K, k)
    # unknowns eps_sig (nc) and eps_phi^(k) (n-nc); eps = PI es + cI + Z(eps_phi + g), eps_phi = Qb eps
    cI = sum(Pl[l] @ d[l] for l in LI); cC = sum(Pl[l] @ d[l] for l in LC)
    Mx = np.block([[R @ Ah @ PC, R @ Ah @ Z], [-Qb @ PI, np.eye(n - nc) - Qb @ Z]])
    rhs = np.concatenate([R @ rh - R @ Ah @ (cC + Z @ g), Qb @ (cI + Z @ g)])
    sol = np.linalg.solve(Mx, rhs); es, ef = sol[:nc], sol[nc:]
    return xs - (x[k] + PI @ es + cI + Z @ (ef + g))
print("theta family")
for LI, LC in [((0, 1, 2, 3), (0, 1, 2, 3)), ((0, 1), (0, 2)), ((0,), (0,))]:
    B, Mn = ops(LI, LC)
    for th in (0, 0.3, 0.7, 1):
        Et = np.linalg.solve(I - th * Mn, B + (1 - th) * Mn)
        err = max(np.abs(scheme_theta(LI, LC, th, e) - Et @ e).max() for e in E0.T)
        print(f"  {LI}/{LC} theta={th}: rho={rho(Et):.3e} |scheme-formula|={err:.1e}")
