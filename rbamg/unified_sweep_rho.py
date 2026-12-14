"""Spectral-radius comparison (per two-grid cycle) of the unified-sweep configurations, per restriction."""
import json, sys, numpy as np
from collections import Counter
f = sys.argv[1] if len(sys.argv) > 1 else 'logs_cmp/unified_sweep_wu_m15.jsonl'
rows = [json.loads(l) for l in open(f)]
D = ['Markov', 'nonMarkov', 'closure(3.1)', 'half mem', 'half mem+clos', 'ladder N=2k', 'ladder N=4k']
Sw = ['CR lag (5.13)', 'all lag (defect)', 'half impl+lag', 'I impl/C lag', 'half mem, CR lag']
def opts(r, exact=True):
    o = {c: r[c] for c in D if r[c] is not None and (exact or c not in ('closure(3.1)', 'half mem+clos'))}
    for c in Sw:
        if r[c] is None: continue
        for J in (1, 3): o[f'{c} J={J}'] = r[c][f'E{J}']
        o[f'{c} J=inf'] = r[c]['Einf'] if r[c]['rhoN'] < 1 else np.inf
    return o
for Rm in ('PT', 'inj'):
    for lab, cond in (('convergent', lambda r: r['rhoT'] < 1), ('divergent', lambda r: r['rhoT'] >= 1)):
        rs = [r for r in rows if r['R'] == Rm and cond(r)]
        vals = {}; beat = Counter(); best = Counter()
        for r in rs:
            o = opts(r, exact=False); b = min(o, key=o.get); best[b] += 1
            for c, v in opts(r).items():
                vals.setdefault(c, []).append(v); beat[c] += v < r['Markov']
        print(f"\nR={Rm}, {lab} smoothers ({len(rs)} cases): median rho, #rho<1, #rho<Markov, #best excl. implicit closure; J=inf is the limit, inf if rho(N)>=1")
        for c in sorted(vals, key=lambda c: np.median(vals[c])):
            v = np.array(vals[c]); print(f"   {c:24s} {np.median(v):9.2e}  {int((v < 1).sum()):2d}/{len(v)}  {beat[c]:2d}/{len(v)}  best {best[c]}")
