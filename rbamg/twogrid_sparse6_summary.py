"""RS/RSd: v2 (k=1, d.05) vs v3 (k=2, d.02) vs v6 (k=4, d.05); vs E / E_best."""
import json, glob, numpy as np
def L(fs): return {(r['fam'], r['prob'], r['method']): r for f in fs for r in map(json.loads, open(f)) if 'rho_sp' in r}
for lab, d in (('2D m=64', 'm64'), ('3D m=16', 'm16_3d')):
    V6 = L(glob.glob('results_twogrid_sparse6_%s*.jsonl' % d)); V3 = L(glob.glob('results_twogrid_sparse3_%s*.jsonl' % d))
    V2 = L(glob.glob('results_twogrid_sparse2_%s*.jsonl' % ('m64?' if d == 'm64' else d)))
    F = {(r['fam'], r['prob'], r['method']): r for f in glob.glob('results_twogrid_final_%s*.jsonl' % d) for r in map(json.loads, open(f)) if 'err' not in r}
    ks = [k for k in V6 if k in V3 and k in V2 and k in F]
    if not ks: continue
    a = {n: np.array([V[k]['rho_sp'] for k in ks]) for n, V in (('v2', V2), ('v3', V3), ('v6', V6))}
    nz = {n: np.median([V[k]['nnzP'] for k in ks]) for n, V in (('v2', V2), ('v3', V3), ('v6', V6))}
    rB = np.array([min(v for kk, v in F[k].items() if kk in ('rhoE', 'rhoE_ff', 'rhoE_blk')) for k in ks]); rE = np.array([F[k]['rhoE'] for k in ks])
    t = lambda x, y: '%d/%d' % ((x < y - 2e-3).sum(), (x > y + 2e-3).sum())
    print('\n## %s, %d RS/RSd pairs; median nnz v2 %.1f v3 %.1f v6 %.1f' % (lab, len(ks), nz['v2'], nz['v3'], nz['v6']))
    print('v6 vs v2 %s, v6 vs v3 %s; vs E: v2 %s v3 %s v6 %s; vs E_best: v2 %s v3 %s v6 %s' % (t(a['v6'], a['v2']), t(a['v6'], a['v3']), *(t(a[n], rE) for n in a), *(t(a[n], rB) for n in a)))
    print('non-trivial wins: ' + ', '.join('%s %d' % (n, ((rB >= .1) & (a[n] <= rB / 2)).sum()) for n in a))
    for i in np.argsort(a['v3'] - a['v6']):
        if abs(a['v6'][i] - a['v3'][i]) > 0.02: print('  %-10s %-26s E %.3f Ebest %.3f | v2 %.3f v3 %.3f v6 %.3f' % (ks[i][0], ks[i][1] + ' ' + ks[i][2], rE[i], rB[i], a['v2'][i], a['v3'][i], a['v6'][i]))
