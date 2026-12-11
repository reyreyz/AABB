"""Two-level budget study of the flowed method in the language of the complete expansion.

Basis [P Q]: P = the start of the method (C/F: the baseline P; aggregation: the tentative prolongation), Q = the complement, twin relaxation
T = I - Q N Q^T A with N the symmetric line-block Gauss-Seidel step on A_Q = Q^T A Q, CR operator K = I - N A_Q.

  s : flow steps on P (and on R^T)  = memory powers m < s retained in the interpolation and in the coarse equation
  k : symmetric complement steps per cycle (pre-relaxation only)

Since P-bar T = P-bar, k projected steps give Q K^k Q^T + P'_k P-bar, and the cycle with (s, k) has the propagator
  E(s, k) = (I - Pi(P_s, R_s)) Q K^k [Q^T - sum_{k <= m < s} K^{m-k} W P-bar]          (s >= k),
so with the ideal restriction (R A Q = 0) rho(E) = rho(K)^k for every s, and s acts only through R_s A Q != 0.
Both s and k are counted in applications of K (one flow step on a column block = one application of N).
usage: python budget_study.py out.jsonl m
"""
import sys, os, json, time, numpy as np, scipy.sparse as sp
import twogrid as TG, twogrid_blk as TB, emap_problems as PP

out, m = sys.argv[1], int(sys.argv[2])
PROBS_ALL = [('F1 aniso', 'eps1e-02 th0.39'), ('F2 jump', 'checker c1e+06'), ('F3 convdiff', 'recirc eps1e-02'),
         ('F3 convdiff', 'const eps1e-04'), ('F4 transport', 'jump')]
PROBS = PROBS_ALL if len(sys.argv) < 4 else PROBS_ALL[:int(sys.argv[3])]
METHS = ('RS', 'SA')
S = (0, 1, 2, 3, 4, 6, 8)
K = (1, 2, 3, 4, 6)
RULE = {'RS': dict(drop=0.02, rowsum=True, dropR=0.01), 'SA': dict(drop=0.05, dropR=0.01, bc_mult=True)}
gen = {(f, l): (g, kw) for f, L in PP.FAMILIES.items() for l, g, kw in L}
done = {(d['prob'], d['method']) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
for fam, lab in PROBS:
    g, kw = gen[(fam, lab)]; A = sp.csr_matrix(g(m, **kw))
    for meth in METHS:
        if (lab, meth) in done: continue
        t0 = time.time(); o = dict(fam=fam, prob=lab, method=meth, m=m, n=A.shape[0])
        ml = TG.ml_E(A, meth); Q, P0, R0, _ = TG.complement(A, meth, ml, 'cf' if meth in ('RS', 'RSd', 'AIR') else 'r0')
        if meth in ('RS', 'RSd', 'AIR'): P0, R0 = sp.csr_matrix(ml.levels[0].P), sp.csr_matrix(ml.levels[0].R)   # start = baseline transfers (the method's rule)
        o['nc'] = P0.shape[1]
        o['rhoK'] = TB.cr_rate(A, Q, ops=(('q', 'f'), ('q', 'b')))           # one symmetric step = one application of K
        o['rho_E'] = TG.rho_E(A, ml)                                         # the baseline as shipped
        sw = lambda k: [('q', 'f'), ('q', 'b')] * k
        o['ideal'] = {str(k): TB.twin_mixed(A, Q, P0, R0, sw(k), []) for k in K}  # s = infinity
        for mode in ('exact', 'trunc'):
            tab = {}
            for s in S:
                if s == 0: P, R = P0.toarray(), R0.toarray()
                elif mode == 'exact': P, R, _ = TB.flow_PR(A, Q, P0, R0, s, drop=0.0)
                else:
                    kw2 = dict(RULE[meth]); Bc = np.ones((P0.shape[1], 1)) if kw2.get('bc_mult') else None
                    P, R, _ = TB.flow_PR_pdrop(A, Q, P0, R0, s, Bc=Bc, **kw2)
                nnzP = int((np.abs(P) > 1e-14).sum())
                tab[str(s)] = dict(nnzP=nnzP, rho={str(k): TB.twin_mixed(A, Q, P0, R0, sw(k), [], PR=(P, R)) for k in K})
            o[mode] = tab
        o['t'] = time.time() - t0
        open(out, 'a').write(json.dumps(o) + '\n'); print(lab, meth, 'rhoK=%.3f' % o['rhoK'], 't=%.0fs' % o['t'], flush=True)
