"""v5 (SA/UA/PW: k=4, multiplicative P Phi1) vs v2 (preserve P 1_c), vs E and E_best."""
import json, glob, numpy as np
def load(fs): return {(r['fam'], r['prob'], r['method']): r for f in fs for r in map(json.loads, open(f)) if 'err' not in r and 'rho_sp' in r}
for lab, f4, f2, fF in (('2D m=64', 'results_twogrid_sparse5_m64_p*.jsonl', 'results_twogrid_sparse2_m64?.jsonl', 'results_twogrid_final_m64?.jsonl'),
                        ('3D m=16', 'results_twogrid_sparse5_m16_3d.jsonl', 'results_twogrid_sparse2_m16_3d.jsonl', 'results_twogrid_final_m16_3d*.jsonl')):
    V4, V2, F = load(glob.glob(f4)), load(glob.glob(f2)), {(r['fam'], r['prob'], r['method']): r for f in glob.glob(fF) for r in map(json.loads, open(f)) if 'err' not in r}
    ks = [k for k in V4 if k in V2 and k in F]
    if not ks: continue
    best = lambda r: min(v for kk, v in r.items() if kk in ('rhoE', 'rhoE_ff', 'rhoE_blk', 'rhoE_blkfull'))
    r4, r2 = np.array([V4[k]['rho_sp'] for k in ks]), np.array([V2[k]['rho_sp'] for k in ks])
    rE, rB, rX = (np.array([f(F[k]) for k in ks]) for f in (lambda r: r['rhoE'], best, lambda r: r['rho_tw']))
    t = lambda a, b: (int((a < b - 2e-3).sum()), int((a > b + 2e-3).sum()))
    print('\n## %s, %d pairs (SA/UA/PW)' % (lab, len(ks)))
    print('v5 vs v2 better/worse %d/%d; median rho %.3f -> %.3f; nnz %.1f -> %.1f' % (*t(r4, r2), np.median(r2), np.median(r4), np.median([V2[k]['nnzP'] for k in ks]), np.median([V4[k]['nnzP'] for k in ks])))
    print('v2 vs E %d/%d, vs E_best %d/%d;  v5 vs E %d/%d, vs E_best %d/%d' % (*t(r2, rE), *t(r2, rB), *t(r4, rE), *t(r4, rB)))
    print('non-trivial (E_best>=0.1, rho<=E_best/2): v2 %d, v5 %d' % (((rB >= .1) & (r2 <= rB / 2)).sum(), ((rB >= .1) & (r4 <= rB / 2)).sum()))
    for i in np.argsort(r4 - r2):
        if abs(r4[i] - r2[i]) > 0.02: print('  %-10s %-28s E %.3f Ebest %.3f exact-twin %.3f | v2 %.3f -> v5 %.3f' % (ks[i][0], ks[i][1] + ' ' + ks[i][2], rE[i], rB[i], rX[i], r2[i], r4[i]))
