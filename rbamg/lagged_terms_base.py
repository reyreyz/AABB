# Lagged-term ladder: retained memory terms solved implicitly; discarded memory terms and the CR term evaluated
# from the previous correction (step 0: dropped). Claim: E_J = N^J E_0, E_0 = D_I - Pi D_C (truncated, c=0),
# N = L_I - Pi L_C, L_X = sum_{l not in X} P^(l) Pbar + S, Pi = P_I (R Ah P_C)^{-1} R Ah.
import numpy as np, sys
mp = np.linalg.matrix_power; rho = lambda X: max(abs(np.linalg.eigvals(X)))
def setup(seed, n=14, nc=5, k=3, mode=0):
    rng = np.random.default_rng(seed)
    A = np.diag(4 + rng.random(n)) - 0.6 * rng.random((n, n)); A += np.diag(np.abs(A).sum(1) - np.diag(A) + 0.5)
    Mi = np.linalg.inv(np.tril(A)); Ah = Mi @ A; T = np.eye(n) - Ah
    if mode == 0:
        G = rng.standard_normal((n, n))
    else:  # near-identity basis: C/F split with a random perturbation
        G = np.eye(n) + 0.3 * rng.standard_normal((n, n))
    P, Q = G[:, :nc], G[:, nc:]; Gi = np.linalg.inv(G); Pb, Qb = Gi[:nc], Gi[nc:]
    R = P.T if mode else rng.standard_normal((nc, n))
    return dict(rng=rng, n=n, nc=nc, k=k, A=A, Mi=Mi, Ah=Ah, T=T, P=P, Q=Q, Pb=Pb, Qb=Qb, R=R)
def ops(d, LI, LC):
    n, k, T, P, Q, Pb, Qb, R, Ah = (d[x] for x in "n k T P Q Pb Qb R Ah".split()); I = np.eye(n)
    K = Qb @ T @ Q; S = Q @ mp(K, k) @ Qb; Tk = mp(T, k)
    Pl = [P] + [Q @ mp(K, l - 1) @ Qb @ T @ P for l in range(1, k + 1)]
    PI = sum(Pl[l] for l in LI); PC = sum(Pl[l] for l in LC); Pi = PI @ np.linalg.solve(R @ Ah @ PC, R @ Ah)
    DI = Tk - sum(Pl[l] @ Pb @ mp(T, k - l) for l in LI); DC = Tk - sum(Pl[l] @ Pb @ mp(T, k - l) for l in LC)
    LIo = sum((Pl[l] @ Pb for l in range(k + 1) if l not in LI), np.zeros((n, n))) + S
    LCo = sum((Pl[l] @ Pb for l in range(k + 1) if l not in LC), np.zeros((n, n))) + S
    return DI - Pi @ DC, LIo - Pi @ LCo, Pl, K
def scheme(d, LI, LC, J, e0):
    rng, n, nc, k, A, Mi, Ah, P, Q, Pb, Qb, R = (d[x] for x in "rng n nc k A Mi Ah P Q Pb Qb R".split())
    _, _, Pl, K = ops(d, LI, LC); Kk = mp(K, k)
    xs = rng.standard_normal(n); b = A @ xs; x = [xs - e0]
    for _ in range(k): x.append(x[-1] + Mi @ (b - A @ x[-1]))
    rh = Mi @ (b - A @ x[k]); dd = [Pb @ (x[k] - x[k - l]) for l in range(k + 1)]; g = Qb @ (x[k] - x[0])
    PI = sum(Pl[l] for l in LI); PC = sum(Pl[l] for l in LC)
    eps = None
    for j in range(J + 1):
        if eps is None:   # step 0: lagged terms dropped
            lagI = lagC = np.zeros(n)
        else:             # lagged terms from previous correction: e_sig^(k-l) ~ Pbar eps + d_l, e_phi^(0) ~ Qbar eps + g
            es_prev = Pb @ eps; f0 = Qb @ eps + g
            lagI = sum((Pl[l] @ (es_prev + dd[l]) for l in range(k + 1) if l not in LI), np.zeros(n)) + Q @ Kk @ f0
            lagC = sum((Pl[l] @ (es_prev + dd[l]) for l in range(k + 1) if l not in LC), np.zeros(n)) + Q @ Kk @ f0
        es = np.linalg.solve(R @ Ah @ PC, R @ rh - R @ Ah @ (sum(Pl[l] @ dd[l] for l in LC) + lagC))
        eps = PI @ es + sum(Pl[l] @ dd[l] for l in LI) + lagI
    return xs - (x[k] + eps)
for seed, mode in [(1, 0), (int(sys.argv[1]) if len(sys.argv) > 1 else 7, 1)]:
    d = setup(seed, mode=mode); k = d['k']; K = d['Qb'] @ d['T'] @ d['Q']
    print(f"== seed {seed} mode {mode}: rho(Qbar T Q)^k = {rho(mp(K, k)):.2f}")
    for LI, LC in [((0, 1, 2, 3), (0, 1, 2, 3)), ((0, 1), (0, 2)), ((0,), (0,)), ((0, 1, 2), (0, 1, 2))]:
        E0, N, _, _ = ops(d, LI, LC)
        errs = []
        for J in (0, 1, 2, 5):
            EJ = mp(N, J) @ E0; sc = max(np.abs(scheme(d, LI, LC, J, e) - EJ @ e).max() for e in d['rng'].standard_normal((d['n'], 3)).T)
            errs.append(sc / max(1, np.abs(EJ).max()))
        r = [rho(mp(N, J) @ E0) for J in (0, 1, 2, 5, 10, 20)]
        print(f"  keep {LI}/{LC}: rho(N)={rho(N):.3f}  rho(E_J) J=0,1,2,5,10,20: " + " ".join(f"{v:.1e}" for v in r) + f"  max rel |scheme-formula| {max(errs):.0e}")
