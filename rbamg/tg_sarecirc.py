"""Two-level (exact coarse solve, no coarse filter) results for SA on recirculation eps = 1e-4, cycles:
  h   : the Dec 10 hybrid cycle (sweep on A + complement sweep on each side)
  11  : T_b C T'_f (last night)          22 : T_b^2 C T'_f^2 (theory-consistent 2+2)
each with the method's truncated transfers (sp) and the ideal transfers (id); pyamg as shipped (E), matched 1+1 (M1), matched 2+2 (M2).
usage: RBCYCLE=tpt python tg_sarecirc.py m"""
import sys, json, numpy as np, scipy.sparse as sp
import ml_twin as MT, twogrid as TG, ml_twin_run as R, tg_tpt as TT, tpt22_run as T22
m = int(sys.argv[1]); g, kw = R.G['F3 convdiff']['recirc eps1e-04']; A = sp.csr_matrix(g(m, **kw)); meth = 'SA'
CYC = {'h': ([('a', 'f'), ('q', 'b')], [('q', 'f'), ('a', 'b')]), '11': ([('q', 'f')], [('a', 'b')]), '22': ([('q', 'f')] * 2, [('a', 'b')] * 2)}
o = dict(m=m, n=A.shape[0])
ml = TG.ml_E(A, meth); o['E'] = MT.measure(MT.pyamg_cycle(ml), A, maxit=1000)
ml = TG.ml_E(A, meth); ml, W = MT.ml_matched(A, meth, ml=ml); o['M1'] = MT.measure(MT.pyamg_cycle(ml), A, maxit=1000) + (W,)
ml = TG.ml_E(A, meth); MT.ml_full_orig = MT.ml_full; MT.ml_full = lambda *a, **k: ml
ml2, W = T22.matched22(A, meth); MT.ml_full = MT.ml_full_orig; o['M2'] = MT.measure(MT.pyamg_cycle(ml2), A, maxit=1000) + (W,)
lv = MT.twin_level(A, meth, np.ones(A.shape[0]), local=True); P, Rr = TT.ideal(A, lv)
for tr in ('sp', 'id'):
    l0 = dict(lv)
    if tr == 'id': l0['P'], l0['R'] = P, Rr
    T = MT.TwinML(A, meth, max_levels=2, afilt=0.0, lv0=l0)
    for c, (pre, post) in CYC.items():
        for L in T.L: L['pre'], L['post'] = pre, post
        o[c + '_' + tr] = MT.measure(T.cycle, A, maxit=1000) + (T.stats()['W'],)
print(json.dumps(o)); open('logs_cmp/tg_sarecirc.jsonl', 'a').write(json.dumps(o) + '\n')
