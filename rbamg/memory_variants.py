"""Which partial-memory variants of N have a cheap Markovian twin?  Dense two-grid.
Variant knobs: interpolation memory S~ in {full S_k, one-point truncation, none}, history y on/off, shift A_c d0 on/off.
Cycle: x^(0..k) Jacobi; d_l = P#(x^k - x^l); y = sum K^.. H d_l; h = Q0 y; P~ = P0 + Q0 S~; R = P~^T;
rhs = R r(x^k + h) [+ A_c d0];  x = x^k + h + P~ A_c^{-1} rhs [- P~ d0].
Twin: k F-sweeps (T_Q = I - Q0 Q0^T M A) then the same correction with P~.  Equivalent smoother T^ = map x0 -> x^."""
import sys, numpy as np, scipy.sparse as sp, warnings
warnings.filterwarnings('ignore')
import sparse_problems as spp
from flows import cd as cdflow
from robust_n import recirc, greedy_f_points
mp = np.linalg.matrix_power
rho = lambda E: np.abs(np.linalg.eigvals(E)).max()

def setup(A, k, omega=1.0):
    A = sp.csr_matrix(A); isF = greedy_f_points(A, 0.3); C = np.flatnonzero(~isF); F = np.flatnonzero(isF)
    perm = np.concatenate([C, F]); A = A.toarray()[np.ix_(perm, perm)]; nc, n = len(C), A.shape[0]; nf = n - nc
    M = omega * np.diag(1 / np.diag(A)); T = np.eye(n) - M @ A
    Q0 = np.vstack([np.zeros((nc, nf)), np.eye(nf)]); P0 = np.vstack([np.eye(nc), np.zeros((nf, nc))]); Psh = P0.T
    K = Q0.T @ T @ Q0; H = Q0.T @ T @ P0; S = sum(mp(K, l) for l in range(k)) @ H
    St = np.zeros_like(S); j = np.argmax(np.abs(S), axis=1); St[np.arange(nf), j] = S.sum(1)       # one-point, row sum kept
    return dict(A=A, M=M, T=T, Q0=Q0, P0=P0, Psh=Psh, K=K, H=H, S=S, St=St, n=n, k=k)

def E_variant(s, Smode, use_y, use_shift):
    A, T, Q0, P0, Psh, K, H, n, k = (s[t] for t in ('A', 'T', 'Q0', 'P0', 'Psh', 'K', 'H', 'n', 'k'))
    Sx = {'full': s['S'], 'onepoint': s['St'], 'none': 0 * s['S']}[Smode]
    Pt = P0 + Q0 @ Sx; R = Pt.T; Ac = R @ A @ Pt; Pi = Pt @ np.linalg.solve(Ac, R @ A)
    # error propagation (b = 0): errors e^(l) = T^l e0; history uses d_l = P#(x^k - x^l) = -P#(e^k - e^l) in error terms
    Ts = [mp(T, l) for l in range(k + 1)]
    Y = np.zeros((Q0.shape[1], n))
    if use_y:
        for l in range(k):
            Y = K @ Y + H @ (-(Psh @ (Ts[k] - Ts[l])))
    Hh = Q0 @ (-Y)                                     # x^k + h  -> error e^k - Q0 y  (x = -e convention: h adds -Q0 y to the error)
    That = Ts[k] + Q0 @ Y * 0 - Q0 @ (-Y) * 0          # placeholder (replaced below)
    D0 = -(Psh @ (Ts[k] - Ts[0]))                       # d0 in error form (sign as x): x^k - x^0 = -(e^k - e^0)
    # x^ = x^k + h - P~ d0   ->  error e^ = e^k - h_err + P~ d0_err  with x = -e: h_err = -Q0 Y(e), d0_err = -D0
    That = Ts[k] - Q0 @ Y + (Pt @ D0 if use_shift else 0)
    return (np.eye(n) - Pi) @ That, That, Pi

def E_twin(s, Smode):
    A, M, Q0, P0, n, k = (s[t] for t in ('A', 'M', 'Q0', 'P0', 'n', 'k'))
    Sx = {'full': s['S'], 'onepoint': s['St'], 'none': 0 * s['S']}[Smode]
    Pt = P0 + Q0 @ Sx; R = Pt.T; Pi = Pt @ np.linalg.solve(R @ A @ Pt, R @ A)
    TQ = np.eye(n) - Q0 @ Q0.T @ M @ A
    return (np.eye(n) - Pi) @ mp(TQ, k)

probs = [('recirculating Pe 20, k=4', recirc(31), 4, 1.0), ('constant Pe 6, k=2', cdflow(31, 'const', 6.0)[0], 2, 1.0)]
print('| problem | interpolation memory S~ | history y | shift | rho(variant) | rho(twin, same P~) | ||E_var - E_twin|| | rho(T) |')
print('|---|---|---|---|---|---|---|---|')
for pname, A, k, w in probs:
    s = setup(A, k, w)
    for Smode in ('full', 'onepoint', 'none'):
        Et = E_twin(s, Smode)
        for use_y, use_shift in ((True, True), (False, True), (True, False), (False, False)):
            E, That, Pi = E_variant(s, Smode, use_y, use_shift)
            print('| %s | %s | %s | %s | %.3g | %.3g | %.1e | %.2f |' % (pname, Smode, 'yes' if use_y else 'no', 'yes' if use_shift else 'no',
                  rho(E), rho(Et), np.linalg.norm(E - Et, 2), rho(s['T'])), flush=True)
