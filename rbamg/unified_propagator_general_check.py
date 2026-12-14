"""Unified two-level propagator: every term of every sum has its own role.
Per equation X in {I (interpolation), C (coarse equation)}:
  depth N_X >= 1, N_X = J_X k + r_X with 1 <= r_X <= k;
  memory terms m = 0..N_X-1: Q K^m W e_sig^(k-1-(m mod k)), role in {impl, lag, drop};
  closure terms j >= 1 with j k < N_X: Q K^(jk) Qbar (x^(k) - x^(0)), included or dropped;
  CR remainder Q K^(N_X) Qbar e^(k - r_X), role in {impl, lag, drop}.
Claim: F e_j = (L_I - Pi L_C) e_{j-1} + (D_I - Pi D_C), F = I - c_I S_I + c_C Pi S_C, Pi = P_I (R Ah P_C)^{-1} R Ah,
       E_J = N^J E_0 + sum_{i<J} N^i B, N = F^{-1}(L_I - Pi L_C), B = F^{-1}(D_I - Pi D_C), E_0 = B + F^{-1}(L0_I - Pi L0_C).
"""
import numpy as np
mp = np.linalg.matrix_power; rho = lambda X: max(abs(np.linalg.eigvals(X)))
rng = np.random.default_rng(11)
def setup(seed, n=14, nc=5, k=3, mode=0):
    g = np.random.default_rng(seed)
    A = np.diag(4 + g.random(n)) - 0.6 * g.random((n, n)); A += np.diag(np.abs(A).sum(1) - np.diag(A) + 0.5)
    Mi = np.linalg.inv(np.tril(A)); Ah = Mi @ A; T = np.eye(n) - Ah
    G = g.standard_normal((n, n)) if mode == 0 else np.eye(n) + 0.3 * g.standard_normal((n, n))
    P, Q = G[:, :nc], G[:, nc:]; Gi = np.linalg.inv(G)
    R = g.standard_normal((nc, n)) if mode == 0 else P.T
    return dict(n=n, nc=nc, k=k, A=A, Mi=Mi, Ah=Ah, T=T, P=P, Q=Q, Pb=Gi[:nc], Qb=Gi[nc:], R=R)
def rN(N, k): return 0 if N == 0 else N - k * ((N - 1) // k)
def eq_ops(d, cfg):
    n, k, T, P, Q, Pb, Qb = (d[x] for x in "n k T P Q Pb Qb".split()); K = Qb @ T @ Q; W = Qb @ T @ P; Z = np.zeros((n, n))
    N = cfg['N']; r = rN(N, k)
    Pimp = P + sum((Q @ mp(K, m) @ W for m, ro in enumerate(cfg['mem']) if ro == 'impl'), np.zeros_like(P))
    L = sum((Q @ mp(K, m) @ W @ Pb for m, ro in enumerate(cfg['mem']) if ro == 'lag'), Z.copy())
    L0 = sum((Q @ mp(K, m) @ W @ Pb @ mp(T, k - 1 - m % k) for m, ro in enumerate(cfg['mem']) if ro == 'lag'), Z.copy())
    D = sum((Q @ mp(K, m) @ W @ Pb @ mp(T, k - 1 - m % k) for m, ro in enumerate(cfg['mem']) if ro == 'drop'), Z.copy())
    D += sum((Q @ mp(K, j * k) @ Qb @ (np.eye(n) - mp(T, k)) for j in range(1, (N - 1) // k + 1) if not cfg['clos'][j - 1]), Z.copy())
    S = Q @ mp(K, N) @ Qb
    if cfg['cr'] == 'lag': L += S; L0 += S @ mp(T, k - r)
    if cfg['cr'] == 'drop': D += S @ mp(T, k - r)
    return Pimp, L, L0, D, S, (1.0 if cfg['cr'] == 'impl' else 0.0)
def formula(d, cI, cC, J):
    n, R, Ah = d['n'], d['R'], d['Ah']; I = np.eye(n)
    PI, LI, L0I, DI, SI, aI = eq_ops(d, cI); PC, LC, L0C, DC, SC, aC = eq_ops(d, cC)
    Pi = PI @ np.linalg.solve(R @ Ah @ PC, R @ Ah); F = I - aI * SI + aC * Pi @ SC
    Nm = np.linalg.solve(F, LI - Pi @ LC); B = np.linalg.solve(F, DI - Pi @ DC); E0 = B + np.linalg.solve(F, L0I - Pi @ L0C)
    return mp(Nm, J) @ E0 + sum((mp(Nm, i) @ B for i in range(J)), np.zeros((n, n))), Nm, B, E0
def scheme(d, cI, cC, J, e0):
    n, nc, k, A, Mi, Ah, T, P, Q, Pb, Qb, R = (d[x] for x in "n nc k A Mi Ah T P Q Pb Qb R".split())
    K = Qb @ T @ Q; W = Qb @ T @ P
    xs = rng.standard_normal(n); b = A @ xs; x = [xs - e0]
    for _ in range(k): x.append(x[-1] + Mi @ (b - A @ x[-1]))
    rh = Mi @ (b - A @ x[k]); dd = lambda i: Pb @ (x[k] - x[k - i]); g = Qb @ (x[k] - x[0])
    def parts(cfg, eps_prev):
        """eps_X = Pimp es + c + a*Q K^N (f + h), f = Qbar eps (implicit unknown)."""
        N = cfg['N']; r = rN(N, k)
        Pimp = P + sum((Q @ mp(K, m) @ W for m, ro in enumerate(cfg['mem']) if ro == 'impl'), np.zeros_like(P))
        c = np.zeros(n)
        for m, ro in enumerate(cfg['mem']):
            i = 1 + m % k
            if ro == 'impl': c += Q @ mp(K, m) @ W @ dd(i)
            elif ro == 'lag' and eps_prev is not None: c += Q @ mp(K, m) @ W @ (Pb @ eps_prev + dd(i))
        for j in range(1, (N - 1) // k + 1):
            if cfg['clos'][j - 1]: c += Q @ mp(K, j * k) @ g
        h = Qb @ (x[k] - x[k - r]); QKN = Q @ mp(K, N)
        if cfg['cr'] == 'lag' and eps_prev is not None: c += QKN @ (Qb @ eps_prev + h)
        a = 1.0 if cfg['cr'] == 'impl' else 0.0
        return Pimp, c + a * QKN @ h, a * QKN
    eps = None
    for j in range(J + 1):
        PI, cI_, MI = parts(cI, eps); PC, cC_, MC = parts(cC, eps)
        # unknowns es (nc), f = Qbar eps (n-nc):  R Ah (PC es + cC + MC f) = R rh ;  f = Qbar (PI es + cI + MI f)
        Mx = np.block([[R @ Ah @ PC, R @ Ah @ MC], [-Qb @ PI, np.eye(n - nc) - Qb @ MI]])
        sol = np.linalg.solve(Mx, np.concatenate([R @ rh - R @ Ah @ cC_, Qb @ cI_]))
        es, f = sol[:nc], sol[nc:]; eps = PI @ es + cI_ + MI @ f
    return xs - (x[k] + eps)
def rand_cfg(k, Nmax=8):
    N = int(rng.integers(1, Nmax + 1))
    return dict(N=N, mem=[str(rng.choice(['impl', 'lag', 'drop'])) for _ in range(N)],
                clos=[bool(rng.random() < .7) for _ in range((N - 1) // k)], cr=str(rng.choice(['impl', 'lag', 'drop'])))

if __name__ == '__main__':
    for seed, mode in [(1, 0), (7, 1)]:
        d = setup(seed, mode=mode); worst = 0
        for t in range(60):
            cI, cC = rand_cfg(d['k']), rand_cfg(d['k']); J = int(rng.integers(0, 4))
            EJ = formula(d, cI, cC, J)[0]
            err = max(np.abs(scheme(d, cI, cC, J, e) - EJ @ e).max() for e in rng.standard_normal((d['n'], 2)).T)
            worst = max(worst, err / max(1, np.abs(EJ).max()))
        print(f"seed {seed} mode {mode}: 60 random configurations (sets, depths, CR roles, closure terms, J), max rel |scheme - formula| = {worst:.1e}")
    # reductions to (5.10) and (6.11)
    d = setup(1); n, k, T, P, Q, Pb, Qb, R, Ah = (d[x] for x in "n k T P Q Pb Qb R Ah".split()); I = np.eye(n)
    K = Qb @ T @ Q; S = Q @ mp(K, k) @ Qb; Tk = mp(T, k)
    Pl = [P] + [Q @ mp(K, l - 1) @ Qb @ T @ P for l in range(1, k + 1)]
    def E31(LI, LC, cI, cC):   # (5.10)
        PI = sum(Pl[l] for l in LI); PC = sum(Pl[l] for l in LC); Pi = PI @ np.linalg.solve(R @ Ah @ PC, R @ Ah)
        DI = Tk - sum(Pl[l] @ Pb @ mp(T, k - l) for l in LI) - cI * S; DC = Tk - sum(Pl[l] @ Pb @ mp(T, k - l) for l in LC) - cC * S
        return np.linalg.solve(I - cI * S + cC * Pi @ S, DI - Pi @ DC)
    mem = lambda L: ['impl' if (m + 1) in L else 'drop' for m in range(k)]
    out = []
    for LI, LC, crI, crC in [({1, 2, 3}, {1, 2, 3}, 'impl', 'impl'), ({1}, {2}, 'impl', 'drop'), ({2, 3}, set(), 'drop', 'impl'), (set(), set(), 'drop', 'drop')]:
        cI = dict(N=k, mem=mem(LI), clos=[], cr=crI); cC = dict(N=k, mem=mem(LC), clos=[], cr=crC)
        out.append(np.abs(formula(d, cI, cC, 0)[0] - E31({0} | LI, {0} | LC, crI == 'impl', crC == 'impl')).max())
    print("vs (5.10):", " ".join(f"{v:.0e}" for v in out))
    out = []
    for N in (1, 2, 3, 5, 8):
        PN = P + Q @ sum((mp(K, m) for m in range(N)), np.zeros_like(K)) @ Qb @ T @ P; r = rN(N, k)
        E611 = (I - PN @ np.linalg.solve(R @ Ah @ PN, R @ Ah)) @ Q @ mp(K, N) @ Qb @ mp(T, k - r)
        c = dict(N=N, mem=['impl'] * N, clos=[True] * ((N - 1) // k), cr='drop')
        out.append(np.abs(formula(d, c, c, 0)[0] - E611).max())
    print("vs (6.11):", " ".join(f"{v:.0e}" for v in out))
