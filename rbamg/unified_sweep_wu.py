"""Cost-aware comparison: effective factor per work unit rho^(1/W) for the cheap schemes (no implicit CR)."""
import json, sys, numpy as np
from collections import Counter
f = sys.argv[1] if len(sys.argv) > 1 else 'logs_cmp/unified_sweep_wu_m15.jsonl'
rows = [json.loads(l) for l in open(f)]
D = ['Markov', 'nonMarkov', 'half mem', 'ladder N=2k', 'ladder N=4k']
Sw = ['CR lag (5.13)', 'all lag (defect)', 'half impl+lag', 'I impl/C lag', 'half mem, CR lag']
def options(r):
    o = {}
    for c in D:
        if r[c] is not None and r['W:' + c]: o[c] = (r[c], r['W:' + c])
    for c in Sw:
        v = r[c]
        if v is None: continue
        for J in (1, 3): o[f'{c} J={J}'] = (v[f'E{J}'], v[f'W{J}'])
    return {c: (rh, W, rh ** (1 / W) if rh > 0 else 0.0) for c, (rh, W) in o.items()}
for Rm in ('PT', 'inj'):
    for lab, cond in (('convergent', lambda r: r['rhoT'] < 1), ('divergent', lambda r: r['rhoT'] >= 1)):
        rs = [r for r in rows if r['R'] == Rm and cond(r)]
        best = Counter(); beatM = Counter(); eff = {}
        for r in rs:
            o = options(r); b = min(o, key=lambda c: o[c][2]); best[b] += 1
            for c in o:
                eff.setdefault(c, []).append(o[c][2]); beatM[c] += o[c][2] < o['Markov'][2]
        print(f"\nR={Rm}, {lab} smoothers ({len(rs)} cases): median effective factor per WU, #better than Markov per WU, #best")
        for c in sorted(eff, key=lambda c: np.median(eff[c])):
            print(f"   {c:26s} {np.median(eff[c]):6.3f}  {beatM[c]:2d}/{len(rs)}  best {best[c]}")
