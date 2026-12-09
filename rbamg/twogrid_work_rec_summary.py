"""work-normalised rates rho^(1/W) for E vs the recommended sparse twin rule (2D m=64, 3D m=16)."""
import json, glob, numpy as np
SRC = {'RS': 'sparse3', 'RSd': 'sparse3', 'AIR': 'sparse2', 'SA': 'sparse5', 'UA': 'sparse5', 'PW': 'sparse5'}
def L(pat, key='rho_sp'): return {(r['fam'], r['prob'], r['method']): r for f in glob.glob(pat) for r in map(json.loads, open(f)) if key in r}
for lab, d2, d, dF in (('2D m=64', 'm64?', 'm64_p*', 'm64?'), ('3D m=16', 'm16_3d', 'm16_3d', 'm16_3d*')):
    W = L('results_twogrid_work_rec_%s.jsonl' % d, 'WT'); F = L('results_twogrid_final_%s.jsonl' % dF, 'rhoE')
    S = {'sparse2': L('results_twogrid_sparse2_%s.jsonl' % d2), 'sparse3': L('results_twogrid_sparse3_%s.jsonl' % d), 'sparse5': L('results_twogrid_sparse5_%s.jsonl' % d)}
    rows = []
    for k, w in W.items():
        s = S[SRC[k[2]]].get(k)
        if s is None or k not in F: continue
        rE, rT = max(F[k]['rhoE'], 1e-6), max(s['rho_sp'], 1e-6)
        rows.append((k, rE, rT, w['WE'], w['WT'], rE ** (1 / w['WE']), rT ** (1 / w['WT'])))
    if not rows: continue
    r = np.array([x[1:] for x in rows]); nt = r[:, 0] >= 0.2
    print('\n## %s: %d pairs; per-work rate better %d / worse %d; median W: E %.2f, twin %.2f' % (lab, len(rows), (r[:, 5] < r[:, 4] - 2e-3).sum(), (r[:, 5] > r[:, 4] + 2e-3).sum(), *np.median(r[:, 2:4], axis=0)))
    sp_ = np.log(r[nt, 1]) / r[nt, 3] / (np.log(r[nt, 0]) / r[nt, 2])
    print('rho_E >= 0.2: %d pairs, twin better per work on %d; median speed-up (digits per unit work, twin / E) %.1f, min %.2f' % (nt.sum(), (r[nt, 5] < r[nt, 4]).sum(), np.median(sp_), sp_.min()))
    for x in rows:
        if x[6] > x[5] + 2e-3: print('  worse per work: %s %s %s  E %.3f (W %.1f)  twin %.3f (W %.1f)' % (*x[0], x[1], x[3], x[2], x[4]))
