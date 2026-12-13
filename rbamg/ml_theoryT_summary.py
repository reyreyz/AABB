"""Summary of ml_theoryT (+ _blk): V-cycle work per digit, method as used / strict theory / pyamg / pyamg + line blocks."""
import glob, json, sys
import numpy as np
m = int(sys.argv[1]) if len(sys.argv) > 1 else 128
ld = lambda pat: {(r['fam'], r['prob'], r['method']): r for f in sorted(glob.glob(pat)) for r in map(json.loads, open(f))}
a = ld('results_ml_theoryT_m%d.jsonl.part*' % m); b = ld('results_ml_theoryT_blk_m%d.jsonl.part*' % m)
def wd(d):
    if not d or 'rho' not in d: return np.nan
    return d['W'] / np.log10(1 / max(d['rho'], 1e-16)) if d['rho'] < 1 else np.inf
out = open('results_ml_theoryT_m%d.md' % m, 'w'); p = lambda *s: (print(*s), print(*s, file=out))
p('# V-cycle, n = %d^2: strict theory cycle vs method as used vs pyamg (W/digit, rho in brackets)\n' % m)
p('| problem | method | as used | strict (T + pointwise Q) | pyamg | pyamg + line blocks | pyamg / used | pyamg / strict |')
p('|---|---|---|---|---|---|---|---|')
R1, R2 = [], []
for k, r in a.items():
    pb = b.get(k, {}).get('pyamg_blk')
    c = [r.get('used'), r.get('strict'), r.get('pyamg'), pb]; w = [wd(x) for x in c]
    f = lambda x, d: ('%.1f (%.3f)' % (x, d['rho']) if np.isfinite(x) else 'div (%.2f)' % d['rho']) if d and 'rho' in d else '-'
    q1 = w[2] / w[0] if np.isfinite(w[0]) else np.nan; q2 = w[2] / w[1] if np.isfinite(w[1]) else np.nan
    R1.append(q1); R2.append(q2)
    p('| %s %s | %s | %s | %s | %s | %s | %.1f | %.1f |' % (k[0].split()[1], k[1], k[2], *(f(x, d) for x, d in zip(w, c)), q1, q2))
R1, R2 = np.array(R1), np.array(R2); ok = np.isfinite(R1) & np.isfinite(R2)
p('\nmedian margin pyamg/used %.1f, pyamg/strict %.1f (finite pairs %d; inf = pyamg diverges)' % (np.median(R1[ok]), np.median(R2[ok]), ok.sum()))
