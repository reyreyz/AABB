"""Check of the direction finding at larger n: SA recirculation eps=1e-4, two-level, truncated transfers,
pre T'_f^2, post T_b^2 / T_b T_f / T_f T_b; and the hybrid cycle.  usage: RBCYCLE=tpt python diag_sarecirc128.py m"""
import sys, json, numpy as np, scipy.sparse as sp
import ml_twin as MT, ml_twin_run as R, twogrid as TG
m = int(sys.argv[1]); g, kw = R.G['F3 convdiff']['recirc eps1e-04']; A = sp.csr_matrix(g(m, **kw)); n = A.shape[0]; z = np.zeros(n)
lv = MT.twin_level(A, 'SA', np.ones(n), local=True); T = MT.TwinML(A, 'SA', max_levels=2, afilt=0.0, lv0=dict(lv)); o = dict(m=m)
for name, pre, post in (('ff|bb', 'ff', 'bb'), ('ff|fb', 'ff', 'fb'), ('ff|bf', 'ff', 'bf')):
    for L in T.L: L['pre'], L['post'] = [('q', c) for c in pre], [('a', c) for c in post]
    o[name] = float(TG.rho_power(lambda e: T.cycle(e, z), n, it=120, seed=1))
for L in T.L: L['pre'], L['post'] = [('a', 'f'), ('q', 'b')], [('q', 'f'), ('a', 'b')]
o['hybrid'] = float(TG.rho_power(lambda e: T.cycle(e, z), n, it=120, seed=1))
print(json.dumps(o)); open('logs_cmp/diag_sarecirc128.jsonl', 'a').write(json.dumps(o) + '\n')
