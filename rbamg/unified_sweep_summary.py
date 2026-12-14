"""Compact table from logs_cmp/unified_sweep_m*.jsonl."""
import json, sys
f = sys.argv[1] if len(sys.argv) > 1 else 'logs_cmp/unified_sweep_m9.jsonl'
rows = [json.loads(l) for l in open(f)]
D = ['Markov', 'nonMarkov', 'closure(3.1)', 'half mem', 'half mem+clos', 'ladder N=2k', 'ladder N=4k']
Sw = ['CR lag (5.13)', 'all lag (defect)', 'half impl+lag', 'I impl/C lag', 'half mem, CR lag']
fmt = lambda v: '   --  ' if v is None else (f'{v:7.0e}' if (v < 1e-3 or v >= 100) else f'{v:7.3f}')
print(f"{'problem':9s} k {'smooth':6s} {'rhoT':>6s} {'rCR':>6s} | " + ' '.join(f'{c[:7]:>7s}' for c in D) + ' | ' + ' '.join(f'{c[:7]:>7s}' for c in Sw) + '   (sweeps: rho(N); E_inf if not ~0)')
for r in rows:
    s = f"{r['problem']:9s} {r['k']} {r['smoother']:6s} {r['rhoT']:6.2f} {fmt(r['rhoKk'])} | " + ' '.join(fmt(r[c]) for c in D) + ' | '
    s += ' '.join(fmt(r[c]['rhoN']) if r[c] else '   --  ' for c in Sw)
    ex = [f"{c[:6]}:Einf={r[c]['Einf']:.2g}" for c in Sw if r[c] and r[c]['Einf'] > 1e-8]
    print(s + ('   ' + ' '.join(ex) if ex else ''))
