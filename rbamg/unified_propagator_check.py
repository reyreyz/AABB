"""Check E_unified against a data-driven implementation of the generalized two-level scheme.

Scheme (weights a_l, b_l for l=1..k, a_0=b_0=1; closures cI, cC):
  coarse:  sum_l b_l R Ah P^(l) (eps_s + d^(k-l)) + cC R Ah Q K^k zhat = R rhat
  interp:  eps = sum_l a_l P^(l) (eps_s + d^(k-l)) + cI Q K^k zhat,   zhat = Qbar eps + g
  d^(j) = Pbar (x^(k) - x^(j)),  g = Qbar (x^(k) - x^(0)),  rhat = x^(k+1) - x^(k)
Formula:
  E = [I - cI S + cC Pi S]^{-1} [ T^k - Pa_op - cI S - Pi (T^k - Pb_op - cC S) ],
  S = Q K^k Qbar,  Pa_op = sum_l a_l P^(l) Pbar T^(k-l),  Pi = P_a (R Ah P_b)^{-1} R Ah.
"""
import numpy as np
rng = np.random.default_rng(0)
n, nc, k = 14, 5, 3
A = np.diag(4 + rng.random(n)) - 0.6 * rng.random((n, n)); A += np.diag(np.abs(A).sum(1) - np.diag(A) + 0.5)  # nonsymmetric, diag dominant
M = np.linalg.inv(np.tril(A)); Ah = M @ A; T = np.eye(n) - Ah
G = rng.standard_normal((n, n)); P, Q = G[:, :nc], G[:, nc:]; Gi = np.linalg.inv(G); Pb, Qb = Gi[:nc], Gi[nc:]
R = rng.standard_normal((nc, n))
K = Qb @ T @ Q; mp = np.linalg.matrix_power
Pl = [P] + [Q @ mp(K, l - 1) @ Qb @ T @ P for l in range(1, k + 1)]       # P^(l)
S = Q @ mp(K, k) @ Qb

def E_formula(a, b, cI, cC):
    Pa = sum(a[l] * Pl[l] for l in range(k + 1)); Pbw = sum(b[l] * Pl[l] for l in range(k + 1))
    Pi = Pa @ np.linalg.solve(R @ Ah @ Pbw, R @ Ah)
    opa = sum(a[l] * Pl[l] @ Pb @ mp(T, k - l) for l in range(k + 1))
    opb = sum(b[l] * Pl[l] @ Pb @ mp(T, k - l) for l in range(k + 1))
    Tk = mp(T, k); I = np.eye(n)
    return np.linalg.solve(I - cI * S + cC * Pi @ S, Tk - opa - cI * S - Pi @ (Tk - opb - cC * S))

def scheme(a, b, cI, cC, e0):
    xs = rng.standard_normal(n); bvec = A @ xs; x = [xs - e0]
    for _ in range(k + 1): x.append(x[-1] + M @ (bvec - A @ x[-1]))
    d = [Pb @ (x[k] - x[j]) for j in range(k + 1)]; g = Qb @ (x[k] - x[0]); rh = x[k + 1] - x[k]
    nf = n - nc   # unknowns u = [eps_s (nc), w = Qbar eps (nf)];  zhat = w + g
    # w = Qbar eps = sum_l a_l Qbar P^(l)(eps_s + d) + cI K^k (w + g)
    QPl = [Qb @ Pl[l] for l in range(k + 1)]
    A11 = sum(b[l] * R @ Ah @ Pl[l] for l in range(k + 1)); A12 = cC * R @ Ah @ Q @ mp(K, k)
    r1 = R @ rh - sum(b[l] * R @ Ah @ Pl[l] @ d[k - l] for l in range(k + 1)) - A12 @ g
    A21 = -sum(a[l] * QPl[l] for l in range(k + 1)); A22 = np.eye(nf) - cI * mp(K, k)
    r2 = sum(a[l] * QPl[l] @ d[k - l] for l in range(k + 1)) + cI * mp(K, k) @ g
    u = np.linalg.solve(np.block([[A11, A12], [A21, A22]]), np.r_[r1, r2]); es, w = u[:nc], u[nc:]
    eps = sum(a[l] * Pl[l] @ (es + d[k - l]) for l in range(k + 1)) + cI * Q @ mp(K, k) @ (w + g)
    return xs - (x[k] + eps)

Pi0 = lambda Pw: Pw @ np.linalg.solve(R @ Ah @ Pw, R @ Ah)
Pp = sum(Pl); Tk = mp(T, k); I = np.eye(n)
named = {  # name: (a, b, cI, cC, closed form)
 'Markovian':      ([1, 0, 0, 0], [1, 0, 0, 0], 0, 0, (I - Pi0(P)) @ Tk),
 'semi-Markovian': ([1, 1, 1, 1], [1, 0, 0, 0], 0, 0, S - Pp @ np.linalg.solve(R @ Ah @ P, R @ Ah @ Q @ Qb @ Tk)),
 'non-Markovian':  ([1, 1, 1, 1], [1, 1, 1, 1], 0, 0, (I - Pi0(Pp)) @ S),
 'complete':       ([1, 1, 1, 1], [1, 1, 1, 1], 1, 1, np.zeros((n, n))),
 'coarse memory only': ([1, 0, 0, 0], [1, 1, 1, 1], 0, 0, Q @ Qb @ Tk - P @ np.linalg.solve(R @ Ah @ Pp, R @ Ah @ S)),
}
E0 = rng.standard_normal((n, 3))
for nm, (a, b, cI, cC, Ecl) in named.items():
    Ef = E_formula(a, b, cI, cC)
    ds = max(np.abs(scheme(a, b, cI, cC, e) - Ef @ e).max() for e in E0.T)
    print(f"{nm:20s} |scheme - formula| = {ds:.1e}   |formula - closed form| = {np.abs(Ef - Ecl).max():.1e}   rho = {max(abs(np.linalg.eigvals(Ef))):.3f}")
for t in range(3):   # random real weights and closures
    a = np.r_[1, rng.random(k)]; b = np.r_[1, rng.random(k)]; cI, cC = rng.random(2)
    Ef = E_formula(a, b, cI, cC); ds = max(np.abs(scheme(a, b, cI, cC, e) - Ef @ e).max() for e in E0.T)
    print(f"random weights #{t}    |scheme - formula| = {ds:.1e}   rho = {max(abs(np.linalg.eigvals(Ef))):.3f}")
# memory depth m: a_l = b_l = 1 for l <= m
print("memory depth m:", ", ".join(f"m={m}: rho={max(abs(np.linalg.eigvals(E_formula([1]+[int(l<=m) for l in range(1,k+1)], [1]+[int(l<=m) for l in range(1,k+1)], 0, 0)))):.3f}" for m in range(k + 1)))

# ---------------- Markovian form: effective smoothers G_I, G_C, effective prolongations P_I, P_C
def markov_form(a, b, cI, cC):
    PI = sum(a[l] * Pl[l] for l in range(k + 1)); PC = sum(b[l] * Pl[l] for l in range(k + 1))
    GI = Tk - sum(a[l] * Pl[l] @ Pb @ (mp(T, k - l) - Tk) for l in range(k + 1)) - cI * S   # k sweeps + history correction (+ closure)
    GC = Tk - sum(b[l] * Pl[l] @ Pb @ (mp(T, k - l) - Tk) for l in range(k + 1)) - cC * S
    X = PI @ np.linalg.solve(R @ Ah @ PC, R @ Ah)                                           # P_I (R Ah P_C)^-1 R Ah
    return np.linalg.solve(I - cI * S + cC * X @ S, GI - X @ GC), GI, PI, X
print("Markovian form (two smoothers):")
for nm, (a, b, cI, cC, _) in named.items():
    print(f"  {nm:20s} |E_markovform - E_formula| = {np.abs(markov_form(a, b, cI, cC)[0] - E_formula(a, b, cI, cC)).max():.1e}")
for m in range(k + 1):     # same terms in both places: E = (I - Pi) G_eff, G_eff = [I - c S (I - Pi)]^-1 G
    a = [1] + [int(l <= m) for l in range(1, k + 1)]
    for c in (0, 1):
        E, G, PI, Pi = markov_form(a, a, c, c)
        Geff = np.linalg.solve(I - c * S @ (I - Pi), G)
        print(f"  depth m={m} closure={c}: |(I-Pi) G_eff - E| = {np.abs((I - Pi) @ Geff - E).max():.1e}   |Pi P_eff - P_eff| = {np.abs(Pi @ PI - PI).max():.1e}")
# twin: for full memory, G may be replaced by k projected sweeps (I - QQbar Ah)^k
E, G, PI, Pi = markov_form([1] * (k + 1), [1] * (k + 1), 0, 0)
Tq = mp(I - Q @ Qb @ Ah, k)
print(f"  full memory: |(I-Pi)(I-QQbar Ah)^k - E| = {np.abs((I - Pi) @ Tq - E).max():.1e}")
