"""Exact two-grid propagator of Algorithm 1 (eq. 3.4), dense, no sparsification, truncation of entries or lumping:
  E = T_rho_f^(k) - P_eta_f (R Ahat P_eta_c)^{-1} R Ahat T_rho_c^(k),
  P^(0) = P, P^(l) = Q (Qbar T Q)^{l-1} Qbar T P,  P_eta = sum_{l<=eta} P^(l),
  T_rho^(k) = T^k + sum_{l=1}^{rho} P^(l) Pbar (T^k - T^{k-l}).
Elements as in Fig. 2: pyamg P, R and C/F split (tentative P for aggregation), Q unit vectors at F / non-root points,
Pbar = injection, Qbar = Q^+ (I - P Pbar); T = I - M A one forward line-block GS sweep on A, F points first (paired_solver).
Output: rho(E) for every k in KS, eta_f = eta_c = eta, rho_f = rho_c = r, 0 <= eta, r <= k; plus CR rate rho(Qbar T Q)
and the optimal rate |lambda_{nc+1}(T)|^k.
usage: python tg_propagator.py m [k_max]"""
import sys, os, json, numpy as np, scipy.sparse as sp
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import ml_twin as MT, ml_twin_run as R
RVAR = os.environ.get('TGR', 'fixed')   # 'fixed': pyamg R;  'flow': R_eta = R (I - Ahat Q sum_{l<=eta} (Qbar T Q)^{l-1} Qbar)
from flow_fig2 import CASES, elements
CASES = CASES + [('saaniso', 'F1 aniso', 'eps1e-02 th0.39', 'SA')]
ONLY = os.environ.get('TGONLY', '')   # comma-separated tags: run only these, merge into the existing json


def rho(E): return float(np.max(np.abs(np.linalg.eigvals(E))))


def study(A, meth, kmax):
    P, Rm, Q, Pbar = elements(A, meth); n = A.shape[0]; I = np.eye(n)
    Qp = np.linalg.solve(Q.T @ Q, Q.T); Qb = Qp @ (I - P @ Pbar)                      # Qbar: Qbar Q = I, Qbar P = 0
    assert np.allclose(Pbar @ P, np.eye(P.shape[1])) and np.allclose(Qb @ Q, np.eye(Q.shape[1])) and np.allclose(Pbar @ Q, 0)
    ap = MT.paired_solver(sp.csr_matrix(A), sp.csr_matrix(Q)); M = np.column_stack([ap(I[:, j], 'f') for j in range(n)])
    Ad = A.toarray(); Ah = M @ Ad; T = I - Ah                                         # Ahat = M A, T = I - Ahat
    K, G = Qb @ T @ Q, Qb @ T @ P
    Pl = [P]; X = G                                                                   # P^(l) = Q K^{l-1} G
    for _ in range(kmax): Pl.append(Q @ X); X = K @ X
    Tp = [I]
    for _ in range(kmax): Tp.append(T @ Tp[-1])                                      # T^j
    lam = np.sort(np.abs(np.linalg.eigvals(T)))[::-1]; nc = P.shape[1]
    out = dict(n=n, nc=nc, cr=rho(K), lam_nc1=float(lam[nc]), res={})
    for k in range(1, kmax + 1):
        Pe = [sum(Pl[:e + 1]) for e in range(k + 1)]
        Tr = [Tp[k] + sum((Pl[l] @ Pbar @ (Tp[k] - Tp[k - l]) for l in range(1, r + 1)), np.zeros((n, n))) for r in range(k + 1)]
        tab = {}
        for e in range(k + 1):
            if RVAR == 'flow' and e > 0:                                             # R_eta: Neumann series of Rtilde, same eta
                S = sum((np.linalg.matrix_power(K, l - 1) for l in range(1, e + 1)), np.zeros_like(K))
                Re = Rm @ (I - Ah @ Q @ S @ Qb)
            else: Re = Rm
            RAhP = Re @ Ah @ Pe[e]; C = Pe[e] @ np.linalg.solve(RAhP, Re @ Ah)
            for r in range(k + 1):
                tab['%d,%d' % (e, r)] = rho(Tr[r] - C @ Tr[r])                        # eta_f = eta_c = e, rho_f = rho_c = r
        out['res'][k] = tab
        print(meth, 'k', k, ' '.join('%s:%.3g' % (q, v) for q, v in tab.items()), flush=True)
    return out


if __name__ == '__main__':
    m = int(sys.argv[1]); kmax = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    fn = os.path.join(os.path.dirname(__file__), 'tg_propagator_%s_m%d.json' % (RVAR, m))
    res = json.load(open(fn)) if ONLY and os.path.exists(fn) else {}
    for tag, fam, name, meth in CASES:
        if ONLY and tag not in ONLY.split(','): continue
        g, kw = R.G[fam][name]; A = sp.csr_matrix(g(m, **kw))
        res[tag] = dict(meth=meth, fam=fam, prob=name, **study(A, meth, kmax))
        print(tag, 'CR %.3g' % res[tag]['cr'], 'opt |lam_nc+1| %.3g' % res[tag]['lam_nc1'], flush=True)
        json.dump(res, open(fn, 'w'))
