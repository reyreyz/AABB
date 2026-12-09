"""work-normalised comparison: rate per unit work  r = rho^(1/W)  (smaller is better), E vs sparse twin v2"""
import json, numpy as np
def load(f): return {(r['fam'], r['prob'], r['method']): r for r in map(json.loads, open(f)) if 'err' not in r}
for suf in ('m32', 'm12_3d'):
    W, S, B = load('results_twogrid_work_%s.jsonl' % suf), load('results_twogrid_sparse2_%s.jsonl' % suf), load('results_twogrid_blk_%s.jsonl' % suf)
    rows = []
    for k, w in W.items():
        if k not in S or k not in B: continue
        rE, rT = max(B[k]['rhoE'], 1e-6), max(S[k]['rho_sp'], 1e-6)
        rows.append((k, rE, rT, w['WE'], w['WT'], rE ** (1 / w['WE']), rT ** (1 / w['WT']), w['ocE'], w['ocT']))
    b = sum(r[6] < r[5] - 2e-3 for r in rows); wo = [r for r in rows if r[6] > r[5] + 2e-3]
    print('\n### %s: %d pairs; per-work rate rho^(1/W): twin better %d, worse %d' % (suf, len(rows), b, len(wo)))
    print('median W: E %.2f, twin %.2f; median operator complexity: E %.2f, twin %.2f' % tuple(np.median([[r[3], r[4], r[7], r[8]] for r in rows], axis=0)))
    nt = [r for r in rows if r[1] >= 0.2]
    print('problems with rho_E >= 0.2: %d; twin better per work on %d; median speed-up in iterations-per-work log(rE)/W / (log(rT)/W): %.1f' % (
        len(nt), sum(r[6] < r[5] for r in nt), np.median([np.log(r[2]) / r[4] / (np.log(r[1]) / r[3]) for r in nt])))
    for r in wo: print('  worse: %s %s %s rhoE %.3f (W %.1f) twin %.3f (W %.1f)' % (r[0][0], r[0][1], r[0][2], r[1], r[3], r[2], r[4]))
