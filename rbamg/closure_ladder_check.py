# Closure ladder: retain powers m<N of Qbar T Q (memory) and closure terms jk<N; check E_N = (I - P_N(R Ah P_N)^-1 R Ah) Q K^N Qbar T^(k-r).
"""Propagator for an arbitrary subset of the terms of the full (complete-scheme) expansion.

Exact:  e_phi^(k) = sum_{m>=0} K^m W (e_sig^(k) + d^(k-1-(m mod k))) + sum_{j>=1} K^(jk) g,
        K = Qbar T Q, W = Qbar T P, d^(i) = Pbar(x^(k)-x^(i)), g = Qbar(x^(k)-x^(0)).
Scheme: keep memory powers m in S_X and closure terms j in J_X (X = I interpolation, C coarse equation R Ah (P e_sig + Q e_phi) = R rhat).
Formula: E = Q Th_I - P_I (R Ah P_C)^{-1} R Ah Q Th_C,  Th_X = sum_{m not in S_X} Theta_m + sum_{j not in J_X} Gamma_j,
         Theta_m = K^m W Pbar T^(k-1-(m mod k)),  Gamma_j = K^(jk) Qbar (I - T^k),  P_X = P + Q (sum_{m in S_X} K^m) W.
"""
import numpy as np
rng = np.random.default_rng(1)
n, nc, k = 14, 5, 3
A = np.diag(4 + rng.random(n)) - 0.6 * rng.random((n, n)); A += np.diag(np.abs(A).sum(1) - np.diag(A) + 0.5)
M = np.linalg.inv(np.tril(A)); Ah = M @ A; T = np.eye(n) - Ah; I = np.eye(n)
G = rng.standard_normal((n, n)); P, Q = G[:, :nc], G[:, nc:]; Gi = np.linalg.inv(G); Pb, Qb = Gi[:nc], Gi[nc:]
R = rng.standard_normal((nc, n)); mp = np.linalg.matrix_power
K = Qb @ T @ Q; W = Qb @ T @ P; Tk = mp(T, k)
print(f"rho(K) = {max(abs(np.linalg.eigvals(K))):.3f}")
MMAX = 400                                   # the full series is truncated here (rho(K)^400 is negligible)
Kp = [np.eye(n - nc)]
for _ in range(MMAX): Kp.append(Kp[-1] @ K)
Th = [Kp[m] @ W @ Pb @ mp(T, k - 1 - m % k) for m in range(MMAX)]
JMAX = MMAX // k; Ga = {j: Kp[j * k] @ Qb @ (I - Tk) for j in range(1, JMAX)}
ALL = set(range(MMAX)); ALLJ = set(range(1, JMAX))

def E_formula(SI, SC, JI=(), JC=()):
    PI = P + Q @ sum((Kp[m] for m in SI), np.zeros_like(K)) @ W
    PC = P + Q @ sum((Kp[m] for m in SC), np.zeros_like(K)) @ W
    ThI = sum((Th[m] for m in ALL - set(SI)), np.zeros((n - nc, n))) + sum((Ga[j] for j in ALLJ - set(JI)), np.zeros((n - nc, n)))
    ThC = sum((Th[m] for m in ALL - set(SC)), np.zeros((n - nc, n))) + sum((Ga[j] for j in ALLJ - set(JC)), np.zeros((n - nc, n)))
    return Q @ ThI - PI @ np.linalg.solve(R @ Ah @ PC, R @ Ah @ Q @ ThC), PI, PC, ThI, ThC

def scheme(SI, SC, e0, JI=(), JC=()):
    xs = rng.standard_normal(n); b = A @ xs; x = [xs - e0]
    for _ in range(k + 1): x.append(x[-1] + M @ (b - A @ x[-1]))
    d = [Pb @ (x[k] - x[i]) for i in range(k + 1)]; g = Qb @ (x[k] - x[0]); rh = x[k + 1] - x[k]
    def phi(S, J):                            # e_phi = L eps_sig + c  (linear in eps_sig)
        L = np.zeros((n - nc, nc)); c = np.zeros(n - nc)
        for m in S: L += Kp[m] @ W; c += Kp[m] @ W @ d[k - 1 - m % k]
        for j in J: c += Kp[j * k] @ g
        return L, c
    LC, cC = phi(SC, JC); es = np.linalg.solve(R @ Ah @ (P + Q @ LC), R @ rh - R @ Ah @ Q @ cC)
    LI, cI = phi(SI, JI); eps = P @ es + Q @ (LI @ es + cI)
    return xs - (x[k] + eps)

Pi = lambda Pw: Pw @ np.linalg.solve(R @ Ah @ Pw, R @ Ah)
rho = lambda X: max(abs(np.linalg.eigvals(X)))
def closed(N):
    PN = P + Q @ sum((Kp[m] for m in range(N)), np.zeros_like(K)) @ W
    s = k if N == 0 else (-N) % k
    return (I - Pi(PN)) @ Q @ Kp[N] @ Qb @ mp(T, s), PN
E0 = rng.standard_normal((n, 3))
print(" N  m=N-k  closure j   |formula-closed|  |scheme-closed|  rho(E_N)   rho(K)^N")
for N in list(range(0, 13)) + [20, 30, 60]:
    Sm = set(range(N)); J = {j for j in range(1, JMAX) if j * k < N}
    Ef = E_formula(Sm, Sm, J, J)[0]; Ec, PN = closed(N)
    sc = max(np.abs(scheme(Sm, Sm, e, J, J) - Ec @ e).max() for e in E0.T)
    # nonzero spectrum via small matrix
    s = k if N == 0 else (-N) % k
    small = Kp[N] @ Qb @ mp(T, s) @ (I - Pi(PN)) @ Q
    print(f"{N:2d} {N-k:5d}  {str(sorted(J)):10s} {np.abs(Ef-Ec).max():12.1e} {sc:14.1e}   {rho(Ec):.3e}  {rho(Kp[N]):.3e}  small-vs-full rho diff {abs(rho(small)-rho(Ec)):.0e}")
