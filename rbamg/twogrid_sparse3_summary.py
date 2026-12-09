"""v3 (k=2, drop 0.02 for RS/RSd/AIR/PW) vs v2 (k=1 C/F drop .05; PW k=2 drop .05), vs E and E_best, at 2D m=64 and 3D m=16."""
import json, glob, numpy as np
def load(fs): return {(r['fam'], r['prob'], r['method']): r for f in fs for r in map(json.loads, open(f)) if 'err' not in r}
for lab, f3, f2, fF in (('2D m=64', 'results_twogrid_sparse3_m64_p*.jsonl', 'results_twogrid_sparse2_m64?.jsonl', 'results_twogrid_final_m64?.jsonl'),
                        ('3D m=16', 'results_twogrid_sparse3_m16_3d.jsonl', 'results_twogrid_sparse2_m16_3d.jsonl', 'results_twogrid_final_m16_3d*.jsonl')):
    V3, V2, F = load(glob.glob(f3)), load(glob.glob(f2)), load(glob.glob(fF))
    ks = [k for k in V3 if k in V2 and k in F]
    if not ks: continue
    best = lambda r: min(v for kk, v in r.items() if kk in ('rhoE', 'rhoE_ff', 'rhoE_blk', 'rhoE_blkfull'))
    r3, r2 = np.array([V3[k]['rho_sp'] for k in ks]), np.array([V2[k]['rho_sp'] for k in ks])
    rE, rB = np.array([F[k]['rhoE'] for k in ks]), np.array([best(F[k]) for k in ks])
    n3, n2 = np.array([V3[k]['nnzP'] for k in ks]), np.array([V2[k]['nnzP'] for k in ks])
    t = lambda a, b: (int((a < b - 2e-3).sum()), int((a > b + 2e-3).sum()))
    print('\n## %s, %d pairs (RS/RSd/AIR/PW)' % (lab, len(ks)))
    print('v3 vs v2   better/worse: %d/%d   median rho v2 %.3f -> v3 %.3f   median nnz/col %.1f -> %.1f' % (*t(r3, r2), np.median(r2), np.median(r3), np.median(n2), np.median(n3)))
    print('v2 vs E    better/worse: %d/%d ;  vs E_best %d/%d' % (*t(r2, rE), *t(r2, rB)))
    print('v3 vs E    better/worse: %d/%d ;  vs E_best %d/%d' % (*t(r3, rE), *t(r3, rB)))
    print('non-trivial (E_best >= 0.1 and v3 <= E_best/2): v2 %d, v3 %d' % (((rB >= .1) & (r2 <= rB / 2)).sum(), ((rB >= .1) & (r3 <= rB / 2)).sum()))
    for i in np.argsort(r2 - r3):
        if r3[i] > r2[i] + 0.02 or r3[i] > rB[i] + 2e-3: print('  %-9s %-22s %-4s E %.3f Ebest %.3f v2 %.3f (%.0f) v3 %.3f (%.0f)' % (*ks[i], rE[i], rB[i], r2[i], n2[i], r3[i], n3[i]))
