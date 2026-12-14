"""Why is T_b^2 C T'_f^2 poor on SA recirculation eps=1e-4?  Two-level, n = m^2.
(1) CR factors: G_d = I - M_{Q,d}^{-1} A_Q (A_Q = Q^T A Q, M_{Q,d} the line-block GS splitting, d = f/b): rho and ||G^p||_2.
(2) sweep directions: pre in {ff, bb, fb, bf} x post in {bb, ff, fb, bf}, truncated and ideal transfers: rho(E) by power iteration.
usage: RBCYCLE=tpt python diag_sarecirc.py m"""
import sys, json, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
import ml_twin as MT, ml_twin_run as R, tg_tpt as TT, twogrid as TG
m = int(sys.argv[1]); g, kw = R.G['F3 convdiff']['recirc eps1e-04']; A = sp.csr_matrix(g(m, **kw)); n = A.shape[0]; meth = 'SA'
lv = MT.twin_level(A, meth, np.ones(n), local=True); Q = sp.csr_matrix(lv['Q']); AQ = sp.csr_matrix(lv['AQ']); nf = AQ.shape[0]
out = dict(m=m, n=n, nf=nf, nc=lv['P'].shape[1], sym=bool(lv['sym']), QtQ_dev=float(abs(Q.T @ Q - sp.eye(nf)).max()),
           AQ_check=float(abs(Q.T @ A @ Q - AQ).max()))
sq = MT.line_solver(AQ)
lab = MT.TB.strong_labels(AQ, 0.5, 128); out['line_sizes'] = dict(mean=float(np.bincount(lab).mean()), max=int(np.bincount(lab).max()), n_lines=int(lab.max() + 1))
def G(d): return lambda v: v - sq(AQ @ v, d)
rng = np.random.default_rng(0)
def rho_pow(op, k=300):
    v = rng.standard_normal(nf); r = []
    for i in range(k):
        w = op(v); nv = np.linalg.norm(w); r.append(nv); v = w / nv
    return float(np.exp(np.mean(np.log(r[-60:]))))
def normp(op, ps=(1, 2, 4, 8, 16), it=40):           # ||G^p||_2 by power iteration on (G^p)^T G^p via dense G when small
    Gd = np.column_stack([op(e) for e in np.eye(nf)]) if nf <= 5000 else None
    if Gd is None: return None
    return {p: float(np.linalg.norm(np.linalg.matrix_power(Gd, p), 2)) for p in ps}, float(np.abs(np.linalg.eigvals(Gd)).max())
for d in ('f', 'b'):
    nm, rh = normp(G(d)); out['CR_' + d] = dict(rho=rh, norms=nm)
fb = lambda v: G('b')(G('f')(v)); nm, rh = normp(fb); out['CR_fb'] = dict(rho=rh, norms=nm)
P, Rr = TT.ideal(A, lv); z = np.zeros(n)
for tr in ('trunc', 'ideal'):
    l0 = dict(lv)
    if tr == 'ideal': l0['P'], l0['R'] = P, Rr
    T = MT.TwinML(A, meth, max_levels=2, afilt=0.0, lv0=l0)
    for pre in ('ff', 'bb', 'fb', 'bf'):
        for post in ('bb', 'ff', 'fb', 'bf', ''):
            for L in T.L: L['pre'], L['post'] = [('q', c) for c in pre], [('a', c) for c in post]
            out['%s|%s|%s' % (tr, pre, post)] = float(TG.rho_power(lambda e: T.cycle(e, z), n, it=120, seed=1))
    for L in T.L: L['pre'], L['post'] = [('a', 'f'), ('q', 'b')], [('q', 'f'), ('a', 'b')]
    out['%s|hybrid' % tr] = float(TG.rho_power(lambda e: T.cycle(e, z), n, it=120, seed=1))
    for L in T.L: L['pre'], L['post'] = [('q', 'b'), ('q', 'f')], [('q', 'f'), ('q', 'b')]
    out['%s|qq|qq (CR only, both sides)' % tr] = float(TG.rho_power(lambda e: T.cycle(e, z), n, it=120, seed=1))
print(json.dumps(out)); open('logs_cmp/diag_sarecirc.jsonl', 'a').write(json.dumps(out) + '\n')
