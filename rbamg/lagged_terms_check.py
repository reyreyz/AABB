# Three-way split: each term t in {0..k memory, 'S' CR} is implicit (I-set), lagged (L-set) or dropped, separately in
# interpolation (I) and coarse equation (C). Claim: e_j = N e_{j-1} + B, E_J = N^J E_0 + sum_{i<J} N^i B,
# N = Lag_I - Pi Lag_C, B = Drop_I - Pi Drop_C, E_0 = (Lag+Drop)_I(T) - Pi (Lag+Drop)_C(T).
import numpy as np
exec(open(__file__.replace('lagged_terms_check.py', 'lagged_terms_base.py')).read().split('for seed, mode in')[0])
def build(d, impl, lag):
    n, k, T, P, Q, Pb, Qb, R, Ah = (d[x] for x in "n k T P Q Pb Qb R Ah".split()); I = np.eye(n)
    K = Qb @ T @ Q; Pl = [P] + [Q @ mp(K, l - 1) @ Qb @ T @ P for l in range(1, k + 1)]
    op = lambda t: Pl[t] @ Pb if t != 'S' else Q @ mp(K, k) @ Qb          # acts on the error e^(k) (lagged form)
    tm = lambda t: Pl[t] @ Pb @ mp(T, k - t) if t != 'S' else Q @ mp(K, k) @ Qb  # exact term acting on e^(0)
    allt = list(range(k + 1)) + ['S']; Z = np.zeros((n, n))
    out = {}
    for X in 'IC':
        out['P' + X] = sum(Pl[l] for l in impl[X])
        out['Lag' + X] = sum((op(t) for t in lag[X]), Z.copy())
        out['Drop' + X] = sum((tm(t) for t in allt if t not in impl[X] and t not in lag[X]), Z.copy())
        out['E0' + X] = sum((tm(t) for t in allt if t not in impl[X]), Z.copy())
    Pi = out['PI'] @ np.linalg.solve(R @ Ah @ out['PC'], R @ Ah)
    return out['E0I'] - Pi @ out['E0C'], out['LagI'] - Pi @ out['LagC'], out['DropI'] - Pi @ out['DropC'], Pl, K
def scheme3(d, impl, lag, J, e0):
    rng, n, k, A, Mi, Ah, P, Q, Pb, Qb, R = (d[x] for x in "rng n k A Mi Ah P Q Pb Qb R".split())
    _, _, _, Pl, K = build(d, impl, lag); Kk = mp(K, k)
    xs = rng.standard_normal(n); b = A @ xs; x = [xs - e0]
    for _ in range(k): x.append(x[-1] + Mi @ (b - A @ x[-1]))
    rh = Mi @ (b - A @ x[k]); dd = [Pb @ (x[k] - x[k - l]) for l in range(k + 1)]; g = Qb @ (x[k] - x[0])
    PI = sum(Pl[l] for l in impl['I']); PC = sum(Pl[l] for l in impl['C']); eps = None
    def lagged(X):
        if eps is None: return np.zeros(n)
        es_prev = Pb @ eps; f0 = Qb @ eps + g
        return sum((Pl[t] @ (es_prev + dd[t]) if t != 'S' else Q @ Kk @ f0 for t in lag[X]), np.zeros(n))
    for j in range(J + 1):
        lC, lI = lagged('C'), lagged('I')
        es = np.linalg.solve(R @ Ah @ PC, R @ rh - R @ Ah @ (sum(Pl[l] @ dd[l] for l in impl['C']) + lC))
        eps = PI @ es + sum(Pl[l] @ dd[l] for l in impl['I']) + lI
    return xs - (x[k] + eps)
for seed, mode in [(1, 0), (7, 1)]:
    d = setup(seed, mode=mode); print(f"== seed {seed} mode {mode}")
    cases = {
      'paper non-Markovian + CR lagged (=5.13)': ({'I': {0, 1, 2, 3}, 'C': {0, 1, 2, 3}}, {'I': {'S'}, 'C': {'S'}}),
      'implicit {0}, all else lagged':          ({'I': {0}, 'C': {0}}, {'I': {1, 2, 3, 'S'}, 'C': {1, 2, 3, 'S'}}),
      'impl I{0,1} C{0}, lag rest, drop l=3 in C': ({'I': {0, 1}, 'C': {0}}, {'I': {2, 3, 'S'}, 'C': {1, 2, 'S'}}),
      'impl {0,1,2}, lag S only, drop l=3':     ({'I': {0, 1, 2}, 'C': {0, 1, 2}}, {'I': {'S'}, 'C': {'S'}}),
    }
    for nm, (impl, lag) in cases.items():
        E0, N, B, _, _ = build(d, impl, lag); Einf = np.linalg.solve(np.eye(d['n']) - N, B)
        worst = 0; rs = []
        for J in (0, 1, 3, 6):
            EJ = mp(N, J) @ E0 + sum((mp(N, i) @ B for i in range(J)), np.zeros_like(N))
            worst = max(worst, max(np.abs(scheme3(d, impl, lag, J, e) - EJ @ e).max() for e in d['rng'].standard_normal((d['n'], 2)).T) / max(1, np.abs(EJ).max()))
        for J in (0, 5, 20, 60):
            EJ = mp(N, J) @ E0 + sum((mp(N, i) @ B for i in range(J)), np.zeros_like(N)); rs.append(rho(EJ))
        print(f"  {nm:44s} rho(N)={rho(N):7.3f} |B|={np.abs(B).max():.1e} rho(E_inf)={rho(Einf):.1e}  rho(E_J) J=0,5,20,60: " + " ".join(f"{v:.1e}" for v in rs) + f"  rel err {worst:.0e}")
