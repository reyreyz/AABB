"""sparse-transfer twin (k=2, drop 0.05, row-sum) vs E and E_best, with transfer widths"""
import json, numpy as np
TOL = 2e-3; import sys; KEY = sys.argv[1] if len(sys.argv) > 1 else 'sparse'
def load(f):
    try: return {(r['fam'], r['prob'], r['method']): r for r in map(json.loads, open(f)) if 'err' not in r}
    except FileNotFoundError: return {}
for suf in ('m32', 'm12_3d'):
    sp_, ff, bk, pb = (load('results_twogrid_%s_%s.jsonl' % (k, suf)) for k in (KEY, 'ff', 'blk', 'pb'))
    rows = []
    for k, s in sp_.items():
        if k not in bk: continue
        a, b, c = ff.get(k, {}), bk[k], pb.get(k, {})
        Eb = min([b['rhoE'], b['rhoE_blk']] + ([a['rhoE_ff']] if 'rhoE_ff' in a else []) + ([c['rhoE_blkfull']] if 'rhoE_blkfull' in c else []))
        rows.append((k, b['rhoE'], Eb, s['rho_sp'], s['nnzP'], s['nnzE']))
    print('\n### %s: %d pairs' % (suf, len(rows)))
    for j, nm in ((1, 'E'), (2, 'E_best')):
        b = sum(r[3] < r[j] - TOL for r in rows); w = [r for r in rows if r[3] > r[j] + TOL]
        print("sparse E' vs %-6s better %d tie %d worse %d" % (nm, b, len(rows) - b - len(w), len(w)))
        for r in w: print('   worse: %s %s %s  %.3f -> %.3f' % (r[0][0], r[0][1], r[0][2], r[j], r[3]))
    big = [r for r in rows if r[2] >= 0.2 and r[3] <= 0.5 * r[2]]
    print('non-trivial wins (E_best >= .2, sparse E\' <= E_best/2): %d' % len(big))
    print('median nnz/col: P_k %.1f, E P %.1f' % (np.median([r[4] for r in rows]), np.median([r[5] for r in rows])))
    for r in sorted(big, key=lambda r: r[3] / r[2])[:40]:
        print('   %-12s %-22s %-4s E=%.2f Ebest=%.2f sparseE\'=%.3f  nnz %.0f vs %.0f' % (r[0][0], r[0][1], r[0][2], r[1], r[2], r[3], r[4], r[5]))
