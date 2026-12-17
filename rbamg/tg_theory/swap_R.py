"""Swap experiment: R_eta (Neumann series of Rtilde in Ahat, eq:num:Reta) vs R' (A-form, eta iterations on Z A_ff = R A Q).
Dense, no dropping, no filtering.
 A) Fig. 1 setting: E = T^(k)_rho - P_eta (R_x Ahat P_eta)^{-1} R_x Ahat T^(k)_rho, T = T_f, k = 4, rho in {0, 4}.
    R_x = R_eta (used with Ahat) or R' (used with A, i.e. R' M^{-1} with Ahat).
 B) Fig. 2 setting: E = T_f C T_F^2, C = I - P_eta (R_x A P_eta)^{-1} R_x A, P_eta from eta symmetric line-GS iterations
    on A_ff, eta = 2 RS / 1 AIR / 4 aggregation.  R_x = R' (series), P_eta^T (as used for symmetric A), R_eta M (A-form of R_eta).
usage: python swap_R.py m"""
import sys, os, json, numpy as np, scipy.sparse as sp
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import ml_twin as MT, ml_twin_run as R
from flow_fig2 import CASES, elements
CASES = CASES + [('saaniso', 'F1 aniso', 'eps1e-02 th0.39', 'SA')]
ETA = dict(RS=2, RSd=2, AIR=1, SA=4, UA=4, PW=4)


def rho(E): return float(np.max(np.abs(np.linalg.eigvals(E))))


def dense_op(apply, n, d):
    I = np.eye(n); return np.column_stack([apply(I[:, j], d) for j in range(n)])


def run(A, meth, k=4):
    P, Rm, Q, Pbar = elements(A, meth); n, nc = P.shape; I = np.eye(n); Ad = A.toarray()
    Qb = np.linalg.solve(Q.T @ Q, Q.T) @ (I - P @ Pbar)                    # P-side dual, eq. (2.3)
    ap = MT.paired_solver(sp.csr_matrix(A), sp.csr_matrix(Q)); M = dense_op(ap, n, 'f')
    Ah = M @ Ad; T = I - Ah                                                # T_f, Ahat = M A
    Aff = Q.T @ Ad @ Q; nf = Aff.shape[0]; If = np.eye(nf)
    lq = MT.line_solver(sp.csr_matrix(Aff)); Lf = dense_op(lq, nf, 'f'); Ub = dense_op(lq, nf, 'b')
    N = Lf + Ub - Ub @ Aff @ Lf                                            # forward then backward sweep on A_ff
    def SN(eta): return sum((np.linalg.matrix_power(If - N @ Aff, l - 1) @ N for l in range(1, eta + 1)), np.zeros((nf, nf)))
    def Rprime(eta): return Rm - Rm @ Ad @ Q @ SN(eta) @ Q.T              # R' = R - Z_eta Q^T
    K = Qb @ T @ Q
    def Reta(eta): return Rm @ (I - Ah @ Q @ sum((np.linalg.matrix_power(K, l - 1) for l in range(1, eta + 1)), np.zeros_like(K)) @ Qb)
    out = dict(n=n, nc=nc)
    # ---- A) Fig. 1 setting
    G = Qb @ T @ P; Pl = [P]; X = G
    for _ in range(k): Pl.append(Q @ X); X = K @ X
    Tp = [I]
    for _ in range(k): Tp.append(T @ Tp[-1])
    a = {}
    for r in (0, k):
        Tr = Tp[k] + sum((Pl[l] @ Pbar @ (Tp[k] - Tp[k - l]) for l in range(1, r + 1)), np.zeros((n, n)))
        for e in range(k + 1):
            Pe = sum(Pl[:e + 1]); Re = Reta(e); Rp = Rprime(e)
            Ceta = Pe @ np.linalg.solve(Re @ Ah @ Pe, Re @ Ah)
            Cp = Pe @ np.linalg.solve(Rp @ Ad @ Pe, Rp @ Ad)
            a['%d,%d' % (e, r)] = (rho(Tr - Ceta @ Tr), rho(Tr - Cp @ Tr))
    out['A'] = a
    # ---- B) Fig. 2 setting
    eta = ETA[meth]
    Peta = P - Q @ SN(eta) @ Q.T @ Ad @ P
    TF = I - Q @ Lf @ Q.T @ Ad                                             # T_F with the F-lines of A_ff
    b = {}
    for name, Rx in (('Rprime', Rprime(eta)), ('PetaT', Peta.T), ('RetaM', Reta(eta) @ M)):
        C = I - Peta @ np.linalg.solve(Rx @ Ad @ Peta, Rx @ Ad)
        b[name] = rho(T @ C @ TF @ TF)
    out['B'] = b; out['sym'] = bool(abs(A - A.T).max() < 1e-12)
    return out


if __name__ == '__main__':
    m = int(sys.argv[1]); fn = os.path.join(os.path.dirname(__file__), 'swap_R_m%d.json' % m); res = {}
    for tag, fam, name, meth in CASES:
        g, kw = R.G[fam][name]; A = sp.csr_matrix(g(m, **kw))
        res[tag] = dict(meth=meth, **run(A, meth)); json.dump(res, open(fn, 'w'))
        r = res[tag]; print(tag, 'sym' if r['sym'] else 'nonsym', 'B:', {q: round(v, 4) for q, v in r['B'].items()}, flush=True)
        print('   A (eta,rho): R_eta | R\'', '  '.join('%s %.3g|%.3g' % (q, *v) for q, v in r['A'].items()), flush=True)
