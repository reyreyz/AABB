"""Check: keeping memory powers m < a k and closure terms j < a (k sweeps) gives exactly the non-Markovian propagator with
a k sweeps,  E = (I - Pi(P'_{ak})) Q K^{ak} Qbar,  K = Qbar T Q,  P'_{ak} = P + sum_{m<ak} Q K^m Qbar T P."""
import numpy as np, importlib.util, sys
spec = importlib.util.spec_from_file_location("spc", "series_propagator_check.py")
src = open("series_propagator_check.py").read().split("Pi = lambda Pw")[0]      # reuse setup + E_formula only
g = {}; exec(src, g)
E_formula, Kp, Q, Qb, P, W, R, Ah, k, I = (g[x] for x in ("E_formula", "Kp", "Q", "Qb", "P", "W", "R", "Ah", "k", "I"))
for a in (1, 2, 3, 4):
    S = set(range(a * k)); J = set(range(1, a))
    E_trunc = E_formula(S, S, J, J)[0]
    Pa = P + Q @ sum(Kp[m] for m in range(a * k)) @ W
    E_N = (I - Pa @ np.linalg.solve(R @ Ah @ Pa, R @ Ah)) @ Q @ Kp[a * k] @ Qb
    print(f"a={a}: |E(m<{a*k}, j<{a}; k={k} sweeps) - E_N({a*k} sweeps)| = {np.abs(E_trunc - E_N).max():.1e}   rho = {max(abs(np.linalg.eigvals(E_N))):.3e}")
