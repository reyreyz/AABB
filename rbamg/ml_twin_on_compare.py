"""Recheck of the multilevel comparison (24 promoted cases) with the O(n) twin configuration.
Variants of E': 'global' = the original run (global flow, no filtering); 'local' = O(n) local subdomain flow;
'local+.005', 'local+.001' = local flow + coarse filtering at that tolerance ('path' lumping on symmetric levels);
'auto' = local flow + automatic fallback (ml_twin.twin_auto: .005 -> .001 -> none, accept rho_est <= 0.3, else least estimated work).
Baseline: ML-E_best = best by rho of ML-E, ML-E_blk, ML-E_blkfull (AIR), ML-E_ff (unchanged; taken from the original run).
Per variant: rho wins vs ML-E_best (strict), work-to-1e-8 wins, median work ratio, median cycles, median oc.
Writes results_ml_twin_on_compare.txt (stdout)."""
import json, os, numpy as np
key = lambda o: (o['fam'], o['prob'], o['method'])
def load(f): return {key(o): o for o in map(json.loads, open(f))} if os.path.exists(f) else {}
def best(o):
    ks = [k for k in ('E', 'blk', 'blkfull', 'ff') if k in o and 'rho' in o[k]]
    return o[min(ks, key=lambda k: (o[k]['rho'], o[k]['W']))]
wk = lambda s: s['W'] * s['its'] if s.get('its') else np.inf
ORD = ['RS', 'RSd', 'AIR', 'SA', 'UA', 'PW']
for m in (64, 128):
    base = load('results_ml_twin_m%d.jsonl' % m)
    V = [('global', {k: o['tw'] for k, o in base.items()})] + [(lab, {k: o['tw'] for k, o in load('results_ml_twin_on_m%d_f%s.jsonl' % (m, f)).items()})
                                                              for lab, f in (('local', '0'), ('local+.005', '0.005'), ('local+.001', '0.001'), ('auto', 'auto'))]
    keys = sorted(base, key=lambda k: (ORD.index(k[2]), k[0], k[1]))
    print('\n## m = %d (n = %d), %d cases' % (m, m * m, len(keys)))
    print('%-34s | %-17s |' % ('case', 'ML-E_best rho its') + ''.join(' %-24s|' % (lab + ': rho its oc') for lab, _ in V))
    for k in keys:
        b = best(base[k]); line = '%-34s | %.3f %4s      |' % ((k[2] + ' ' + k[0].split()[1] + ' ' + k[1])[:34], b['rho'], b['its'])
        for lab, D in V:
            s = D.get(k, {}); line += (' %6.3f %4s %5.2f        |' % (s['rho'], s['its'], s['oc'])) if 'rho' in s else ' %-24s|' % '--'
        print(line)
    print('\n%-11s | %5s | %-12s | %-12s | %-14s | %-11s | %-7s' % ('variant', 'cases', 'rho better', 'work better', 'med work ratio', 'med cycles', 'med oc'))
    for lab, D in V:
        ks = [k for k in keys if 'rho' in D.get(k, {})]
        if not ks: continue
        rw = sum(D[k]['rho'] < best(base[k])['rho'] for k in ks)
        r = np.array([wk(D[k]) / wk(best(base[k])) if np.isfinite(wk(best(base[k]))) else (0 if np.isfinite(wk(D[k])) else 1) for k in ks])
        cy = [D[k]['its'] or 200 for k in ks]
        print('%-11s | %5d | %3d / %-6d | %3d / %-6d | %14.2f | %11.1f | %7.2f' % (lab, len(ks), rw, len(ks), (r < 1).sum(), len(ks), np.median(r), np.median(cy), np.median([D[k]['oc'] for k in ks])))
    bk = [best(base[k]) for k in keys]
    print('%-11s | %5d | %-12s | %-12s | %14s | %11.1f | %7.2f' % ('ML-E_best', len(keys), '', '', '', np.median([b['its'] or 200 for b in bk]), np.median([b['oc'] for b in bk])))
