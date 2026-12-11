"""Best subset of terms of the complete expansion for a fixed cost (two-level, exact coarse solve).

Setting: baseline pyamg RS two-level setup on A gives P (classical interpolation), the C/F split and R; the basis is
[P Q], Q = unit vectors at F points, [Pbar; Qbar] = [P Q]^{-1}; R = (pyamg R) M^{-1}, so R Ah = (pyamg R) A (Galerkin for SPD); T = I - M A, M = forward point Gauss-Seidel; k sweeps.
Terms (series_propagator_check.py): memory powers m >= 0 (Theta_m = K^m W Pbar T^(k-1-m mod k)), closure j >= 1
(Gamma_j = K^(jk) Qbar (I - T^k)), K = Qbar T Q, W = Qbar T P.  Each term may be kept in the interpolation (I) and/or
the coarse equation (C).  E = Q D_I - P_I (R Ah P_C)^{-1} R Ah Q D_C,  D_X = Qbar T^k - kept terms.

Cost of a subset: number of applications of K per cycle = 1 + highest kept power (m for memory, jk for closure),
0 if nothing is kept.  Budget B: all kept powers <= B-1.  The k sweeps are the same for every subset.
Search: same subset in I and C exhaustively; separate subsets exhaustively up to 2^14, else local search
(single-bit flips, from the best same-subset and from random starts).
"""
import numpy as np, scipy.sparse as sp, pyamg, itertools, json, sys, time
import emap_problems as EP

def setup(A, k):
    A = sp.csr_matrix(A); n = A.shape[0]
    ml = pyamg.ruge_stuben_solver(A, max_levels=2, max_coarse=1, keep=True)
    C = np.flatnonzero(ml.levels[0].splitting); F = np.setdiff1d(np.arange(n), C)
    P = ml.levels[0].P.toarray(); R = ml.levels[0].R.toarray(); Q = np.eye(n)[:, F]
    Gi = np.linalg.inv(np.hstack([P, Q])); nc = P.shape[1]; Pb, Qb = Gi[:nc], Gi[nc:]
    Ad = A.toarray(); M = np.linalg.inv(np.tril(Ad)); Ah = M @ Ad; T = np.eye(n) - Ah
    R = R @ np.tril(Ad)               # paper's form: R = Rhat M^{-1}, so that R Ah = Rhat A with Rhat the pyamg restriction
    return dict(P=P, R=R, Q=Q, Pb=Pb, Qb=Qb, Ah=Ah, T=T, Ad=Ad, M=M, k=k, n=n)

class Model:
    def __init__(s, d, B):
        s.__dict__.update(d); k = s.k; mp = np.linalg.matrix_power
        s.Tk = mp(s.T, k); K = s.Qb @ s.T @ s.Q; W = s.Qb @ s.T @ s.P
        Kp = [np.eye(K.shape[0])]
        for _ in range(B): Kp.append(Kp[-1] @ K)
        Tl = [mp(s.T, i) for i in range(k)]
        s.terms = []                                    # (label, power, K^m W or None, Theta)
        for m in range(B): s.terms.append((f"m{m}", m, Kp[m] @ W, Kp[m] @ W @ s.Pb @ Tl[k - 1 - m % k]))
        for j in range(1, B):
            if j * k <= B - 1: s.terms.append((f"c{j}", j * k, None, Kp[j * k] @ s.Qb @ (np.eye(s.n) - s.Tk)))
        s.QbTk = s.Qb @ s.Tk; s.RAh = s.R @ s.Ah
    def E(s, keepI, keepC):
        def parts(keep):
            Px = s.P.copy(); D = s.QbTk.copy()
            for t, on in zip(s.terms, keep):
                if on:
                    D -= t[3]
                    if t[2] is not None: Px += s.Q @ t[2]
            return Px, D
        PI, DI = parts(keepI); PC, DC = parts(keepC)
        return s.Q @ DI - PI @ np.linalg.solve(s.RAh @ PC, s.RAh @ (s.Q @ DC))
    def rho(s, keepI, keepC):
        try: return float(max(abs(np.linalg.eigvals(s.E(keepI, keepC)))))
        except np.linalg.LinAlgError: return np.inf
    def cost(s, keepI, keepC):
        p = [t[1] for t, a, b in zip(s.terms, keepI, keepC) if a or b]
        return 1 + max(p) if p else 0

def rho_markov_sweeps(d, ks):
    T = d['T']; P, R, Ah = d['P'], d['R'], d['Ah']; Pi = P @ np.linalg.solve(R @ Ah @ P, R @ Ah)
    return float(max(abs(np.linalg.eigvals((np.eye(d['n']) - Pi) @ np.linalg.matrix_power(T, ks)))))

def search(mod, rng, exhaustive_bits=14, restarts=6):
    nt = len(mod.terms); best_same = (np.inf, None)
    for bits in itertools.product([0, 1], repeat=nt):
        r = mod.rho(bits, bits)
        if r < best_same[0]: best_same = (r, bits)
    if 2 * nt <= exhaustive_bits:
        best = (np.inf, None)
        for bI in itertools.product([0, 1], repeat=nt):
            for bC in itertools.product([0, 1], repeat=nt):
                r = mod.rho(bI, bC)
                if r < best[0]: best = (r, (bI, bC))
        return best_same, best, 'exhaustive'
    def local(x):
        x = list(x); r = mod.rho(x[:nt], x[nt:]); improved = True
        while improved:
            improved = False
            for i in rng.permutation(2 * nt):
                x[i] ^= 1; r2 = mod.rho(x[:nt], x[nt:])
                if r2 < r - 1e-12: r = r2; improved = True
                else: x[i] ^= 1
        return r, (tuple(x[:nt]), tuple(x[nt:]))
    starts = [list(best_same[1]) * 2] + [list(rng.integers(0, 2, 2 * nt)) for _ in range(restarts)]
    best = min((local(x0) for x0 in starts), key=lambda t: t[0])
    return best_same, best, 'local search'

def label(mod, keep): return "{" + ",".join(t[0] for t, on in zip(mod.terms, keep) if on) + "}"

if __name__ == '__main__':
    m = int(sys.argv[1]) if len(sys.argv) > 1 else 16; k = 2; Bmax = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    probs = {'aniso eps=1e-2 th=pi/8': EP.aniso(m, 1e-2, np.pi / 8), 'aniso eps=1e-2 th=0': EP.aniso(m, 1e-2, 0.0),
             'jump checker 1e4': EP.jump(m, 1e4, 'checker'), 'convdiff recirc 1e-2': EP.convdiff(m, 1e-2, 'recirc'),
             'convdiff const 1e-2': EP.convdiff(m, 1e-2, 'const')}
    rng = np.random.default_rng(0); out = {}
    for name, A in probs.items():
        d = setup(A, k); rk = rho_markov_sweeps(d, k); res = []
        print(f"\n== {name}  n={d['n']}  k={k}  Markovian rho={rk:.3f}", flush=True)
        for B in range(1, Bmax + 1):
            t0 = time.time(); mod = Model(d, B); nt = len(mod.terms)
            first = tuple(1 if t[0].startswith('m') else 0 for t in mod.terms)        # first B powers, no closure
            allk = tuple([1] * nt)                                                     # every term up to power B-1
            r_first = mod.rho(first, first); r_all = mod.rho(allk, allk)
            (rs, bs), (rb, (bI, bC)), how = search(mod, rng)
            r_sw = rho_markov_sweeps(d, k + B)
            res.append(dict(B=B, first=r_first, all=r_all, same=rs, same_set=label(mod, bs), best=rb,
                            best_I=label(mod, bI), best_C=label(mod, bC), markov_extra_sweeps=r_sw, how=how))
            print(f"  B={B}: first B powers {r_first:.3f} | all terms<=B-1 {r_all:.3f} | best same {rs:.3f} {label(mod, bs)} | "
                  f"best separate {rb:.3f} I={label(mod, bI)} C={label(mod, bC)} ({how}) | Markovian k+B sweeps {r_sw:.3f}  [{time.time()-t0:.0f}s]", flush=True)
        out[name] = dict(markov=rk, rows=res)
    json.dump(out, open(f'subset_search_m{m}.json', 'w'), indent=1)
