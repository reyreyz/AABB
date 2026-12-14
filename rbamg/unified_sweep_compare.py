"""Compare the unified-propagator sweep across grid sizes."""
import json, numpy as np
D = ['Markov', 'nonMarkov', 'closure(3.1)', 'half mem', 'half mem+clos', 'ladder N=2k', 'ladder N=4k']
Sw = ['CR lag (5.13)', 'all lag (defect)', 'half impl+lag', 'I impl/C lag', 'half mem, CR lag']
data = {m: [json.loads(l) for l in open(f'logs_cmp/unified_sweep_m{m}.jsonl')] for m in (9, 15, 21)}
val = lambda r, c: (r[c]['rhoN'] if isinstance(r[c], dict) else r[c]) if r[c] is not None else np.inf
print(f"{'config':18s}" + ''.join(f"  conv m={m:<3d} div m={m:<3d}" for m in data))
for c in D + Sw:
    s = f"{c:18s}"
    for m, rows in data.items():
        cv = [val(r, c) for r in rows if r['rhoT'] < 1]; dv = [val(r, c) for r in rows if r['rhoT'] >= 1]
        s += f"  {sum(x < 1 for x in cv):2d}/{len(cv)} med{np.median(cv):6.3f} {sum(x < 1 for x in dv):2d}/{len(dv)}     "
    print(s)
print("\nclosure(3.1) max rho (should be 0):", {m: max(r['closure(3.1)'] for r in rows) for m, rows in data.items()})
print("half mem+clos, convergent smoother, median rho:", {m: round(float(np.median([r['half mem+clos'] for r in rows if r['rhoT'] < 1])), 4) for m, rows in data.items()})
print("half mem+clos < half mem (conv):", {m: f"{sum(r['half mem+clos'] < r['half mem'] for r in rows if r['rhoT']<1)}/30" for m, rows in data.items()})
print("ladder 4k < nonMarkov (conv):", {m: f"{sum(r['ladder N=4k'] < r['nonMarkov'] for r in rows if r['rhoT']<1)}/30" for m, rows in data.items()})
print("CR-lag rho(N)/nonMarkov median:", {m: round(float(np.median([r['CR lag (5.13)']['rhoN'] / r['nonMarkov'] for r in rows])), 4) for m, rows in data.items()})
print("defect rho(N)/Markov median (conv):", {m: round(float(np.median([r['all lag (defect)']['rhoN'] / r['Markov'] for r in rows if r['rhoT']<1])), 4) for m, rows in data.items()})
for m, rows in data.items():
    print(f"m={m} nonMarkov<1, Markov>=1:", [(r['problem'], r['k'], r['smoother'], round(r['Markov'], 2), round(r['nonMarkov'], 2)) for r in rows if r['Markov'] >= 1 and r['nonMarkov'] < 1])
for m, rows in data.items():
    print(f"m={m} half mem+clos <1 with divergent smoother, by problem:", {p: sum(r['half mem+clos'] < 1 for r in rows if r['rhoT'] >= 1 and r['problem'] == p) for p in dict.fromkeys(r['problem'] for r in rows)})
for m, rows in data.items():
    print(f"m={m} rho(T) range divergent:", round(min(r['rhoT'] for r in rows if r['rhoT']>=1),2), round(max(r['rhoT'] for r in rows),2), " n,nc example:", rows[0]['n'], rows[0]['nc'])
