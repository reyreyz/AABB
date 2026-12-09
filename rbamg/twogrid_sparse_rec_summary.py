"""Recommended fixed sparse rule (per method, never per problem):
  RS, RSd : v3 (k=2 from P_E, drop 0.02, row-sum)          AIR : v2 (k=1, drop 0.05, R = R_E)
  SA, UA, PW : v5 (k=4 from T, drop 0.05, multiplicative P Phi1 rescale)
vs E (as shipped) and E_best (min of E, E_ff, E_blk, E_blkfull), 2D m=64 and 3D m=16. Writes results_twogrid_sparse_rec.md"""
import json, glob, numpy as np
def L(pat): return {(r['fam'], r['prob'], r['method']): r for f in glob.glob(pat) for r in map(json.loads, open(f)) if 'rho_sp' in r}
SRC = {'RS': 'sparse3', 'RSd': 'sparse3', 'AIR': 'sparse2', 'SA': 'sparse5', 'UA': 'sparse5', 'PW': 'sparse5'}
out = ['# Recommended sparse twin rule: two-grid ρ at 2D m=64 and 3D m=16', '', __doc__.split('\n', 1)[1], '']
for lab, d2, d in (('2D m=64', 'm64?', 'm64_p*'), ('3D m=16', 'm16_3d', 'm16_3d')):
    D = {'sparse2': L('results_twogrid_sparse2_%s.jsonl' % d2)}
    for v in ('sparse3', 'sparse5'): D[v] = L('results_twogrid_%s_%s.jsonl' % (v, d))
    F = {(r['fam'], r['prob'], r['method']): r for f in glob.glob('results_twogrid_final_%s*.jsonl' % d[:6].rstrip('_p*').replace('m64_', 'm64')) for r in map(json.loads, open(f)) if 'err' not in r}
    rows = []
    for k, f in F.items():
        s = D[SRC[k[2]]].get(k)
        if s is None: continue
        rB = min(v for kk, v in f.items() if kk in ('rhoE', 'rhoE_ff', 'rhoE_blk', 'rhoE_blkfull'))
        rows.append((k, f['rhoE'], rB, f['rho_tw'], s['rho_sp'], s['nnzP']))
    r = np.array([x[1:] for x in rows]); t = lambda a, b: '%d / %d / %d' % ((a < b - 2e-3).sum(), (abs(a - b) <= 2e-3).sum(), (a > b + 2e-3).sum())
    out += ['## %s: %d pairs' % (lab, len(rows)), '', '| | better / tie / worse |', '|---|---|',
            '| sparse twin vs E | %s |' % t(r[:, 3], r[:, 0]), '| sparse twin vs E_best | %s |' % t(r[:, 3], r[:, 1]), '',
            'non-trivial wins (E_best ≥ 0.1 and ρ′ ≤ E_best/2): %d; median nnz/col %.1f; median ρ: E %.3f, E_best %.3f, sparse twin %.3f, exact twin %.3f' % (
                ((r[:, 1] >= .1) & (r[:, 3] <= r[:, 1] / 2)).sum(), np.median(r[:, 4]), *np.median(r[:, [0, 1, 3, 2]], axis=0)), '',
            '| family | problem | method | E | E_best | sparse E′ (nnz/col) | exact E′ |', '|---|---|---|---|---|---|---|']
    for x in sorted(rows, key=lambda x: x[2] / max(x[4], 1e-4), reverse=True):
        if x[2] >= 0.1 and x[4] <= x[2] / 2: out.append('| %s | %s | %s | %.3f | %.3f | %.3f (%.0f) | %.3f |' % (*x[0], x[1], x[2], x[4], x[5], x[3]))
    worse = [x for x in rows if x[4] > x[2] + 2e-3]
    out += ['', 'worse than E_best: ' + ('; '.join('%s %s %s %.3f vs %.3f' % (*x[0], x[4], x[2]) for x in worse) or 'none'), '']
open('results_twogrid_sparse_rec.md', 'w').write('\n'.join(out)); print('\n'.join(l for l in out if not l.startswith('| F')))
