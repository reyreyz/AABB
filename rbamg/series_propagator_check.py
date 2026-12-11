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
mem = set(range(k)); Pp = P + Q @ sum(Kp[m] for m in mem) @ W; S_ = Q @ Kp[k] @ Qb
cases = {
 'Markovian (none)':         (set(), set(), (I - Pi(P)) @ Tk),
 'non-Markovian (m<k)':      (mem, mem, (I - Pi(Pp)) @ S_),
 'semi-Markovian':           (mem, set(), S_ - Pp @ np.linalg.solve(R @ Ah @ P, R @ Ah @ Q @ Qb @ Tk)),
 'complete (all m, all j)':  (ALL, ALL, np.zeros((n, n))),
}
J_of = {'complete (all m, all j)': ALLJ}
E0 = rng.standard_normal((n, 3))
for nm, (SI, SC, Ecl) in cases.items():
    J = J_of.get(nm, set()); Ef = E_formula(SI, SC, J, J)[0]
    sc = max(np.abs(scheme(SI, SC, e, J, J) - Ef @ e).max() for e in E0.T)
    print(f"{nm:26s} |scheme-formula| = {sc:.1e}  |formula-closed form| = {np.abs(Ef - Ecl).max():.1e}  rho = {max(abs(np.linalg.eigvals(Ef))):.3f}")
for t in range(3):
    SI = set(rng.choice(40, 12, replace=False).tolist()); SC = set(rng.choice(40, 12, replace=False).tolist())
    JI = set(rng.choice(range(1, 13), 4, replace=False).tolist()); JC = set(rng.choice(range(1, 13), 4, replace=False).tolist())
    Ef = E_formula(SI, SC, JI, JC)[0]; sc = max(np.abs(scheme(SI, SC, e, JI, JC) - Ef @ e).max() for e in E0.T)
    print(f"random subsets #{t}         |scheme-formula| = {sc:.1e}  rho = {max(abs(np.linalg.eigvals(Ef))):.3f}")
print("first N powers in both (N = 0..8):", " ".join(f"{max(abs(np.linalg.eigvals(E_formula(set(range(N)), set(range(N)))[0]))):.1e}" for N in range(9)))
# Markovian form, same subset: E = (I - Pi(P_eff)) G_eff,  G_eff = P_eff Pbar T^k + Q Th
for N in (0, 2, 5):
    S = set(range(N)); Ef, PI, PC, ThI, ThC = E_formula(S, S); Geff = PI @ Pb @ Tk + Q @ ThI
    Zt = np.linalg.inv(Qb @ Ah @ Q)
    print(f"N={N}: |(I-Pi)G_eff - E| = {np.abs((I - Pi(PI)) @ Geff - Ef).max():.1e};"
          f"  |P_eff - (I - Q Z Qbar Ah) P| = {np.abs(PI - (I - Q @ sum((Kp[m] for m in S), np.zeros_like(K)) @ Qb @ Ah) @ P).max():.1e}")
# coarse operator with effective restriction: R Ah P_C = R_C Ah P, R_C = R (I - Ah Q Z_C Qbar)
S = set(range(4)); _, _, PC, _, _ = E_formula(S, S); ZC = sum(Kp[m] for m in S)
print(f"|R Ah P_C - R_C Ah P| = {np.abs(R @ Ah @ PC - R @ (I - Ah @ Q @ ZC @ Qb) @ Ah @ P).max():.1e}")
# earlier closure family (memory set + closure in both) = periodic subset {j k + (l-1) : l in memory set, j >= 0}
def E_closed(a):
    Pl = [P] + [Q @ Kp[l - 1] @ W for l in range(1, k + 1)]; S_ = Q @ Kp[k] @ Qb
    Pa = sum(a[l] * Pl[l] for l in range(k + 1)); X = Pa @ np.linalg.solve(R @ Ah @ Pa, R @ Ah)
    op = sum(a[l] * Pl[l] @ Pb @ mp(T, k - l) for l in range(k + 1))
    return np.linalg.solve(I - S_ + X @ S_, Tk - op - S_ - X @ (Tk - op - S_))
for a in ([1, 1, 0, 0], [1, 0, 1, 1], [1, 1, 0, 1]):
    Sp = {j * k + l - 1 for l in range(1, k + 1) if a[l] for j in range(MMAX // k) if j * k + l - 1 < MMAX}
    print(f"closure family a={a}: |E_series(periodic memory, all closure) - E_closed| = {np.abs(E_formula(Sp, Sp, ALLJ, ALLJ)[0] - E_closed(a)).max():.1e}")
