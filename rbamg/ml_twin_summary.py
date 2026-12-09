"""Summary of the multilevel comparison: per case rho, cycles to 1e-8, work/cycle, work to 1e-8 (W x cycles), for E' and baselines.
usage: python ml_twin_summary.py results_ml_twin_m64.jsonl [more files]"""
import sys, json, numpy as np
rows = [json.loads(l) for f in sys.argv[1:] for l in open(f)]
def best(o):
    ks = [k for k in ('E', 'blk', 'blkfull', 'ff') if k in o and 'rho' in o[k]]
    return min(ks, key=lambda k: (o[k]['rho'], o[k]['W'])) if ks else None
def wk(s): return s['W'] * s['its'] if s.get('its') else np.inf
for m in sorted({o['m'] for o in rows}):
    R = [o for o in rows if o['m'] == m]; print('\n## m = %d (n = %d), %d cases' % (m, R[0]['n'], len(R)))
    print('%-4s %-28s | %-28s | %-34s | %-34s | work-to-1e-8 E\'/best' % ('', 'case', 'ML-E: rho its W', 'ML-E_best (which): rho its W', "ML-E': rho its W oc lev"))
    win = loss = 0; ratios = []
    for o in sorted(R, key=lambda o: (['RS', 'RSd', 'AIR', 'SA', 'UA', 'PW'].index(o['method']), o['fam'])):
        b = best(o); t = o['tw']; e = o['E']
        if 'rho' not in t: print(o['method'], o['prob'], 'twin error', t.get('err')); continue
        rB = wk(o[b]); rT = wk(t); ratios.append(rT / rB if np.isfinite(rB) else 0)
        win += t['rho'] < o[b]['rho']; loss += t['rho'] > o[b]['rho']
        print('%-4s %-28s | %.3f %4s %5.1f | %.3f %4s %5.1f (%-7s) | %.3f %4s %5.1f oc %.2f L%d | %.2f' % (o['method'], (o['fam'].split()[1] + ' ' + o['prob'])[:28],
              e['rho'], e['its'], e['W'], o[b]['rho'], o[b]['its'], o[b]['W'], b, t['rho'], t['its'], t['W'], t['oc'], t['levels'], rT / rB if np.isfinite(rB) else 0))
    r = np.array(ratios); print("E' vs ML-E_best by rho: better %d, worse %d; work to 1e-8 ratio E'/best: median %.2f, E' cheaper on %d / %d" % (win, loss, np.median(r), (r < 1).sum(), len(r)))
