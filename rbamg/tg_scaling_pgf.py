"""latex/data/tg_<case>.dat from results_twogrid_tg_scaling.jsonl: two-grid factor and cycles to 1e-8 against n, pyamg (as shipped) and flowed.
cycles = ceil(8 / -log10(factor)), the count at the asymptotic factor; counts above 1000 (or factor >= 1) are written as 1000."""
import json, math
TAG = {('recirc eps1e-04', 'RS'): 'rsrecirc', ('eps1e-06', 'RS'): 'rsheat', ('eps1e-02 th0.39', 'AIR'): 'airaniso',
       ('checker c1e+06', 'SA'): 'sachk', ('eps1e-02 th0.39', 'PW'): 'pwaniso'}
cyc = lambda r: 1000 if r >= 1 else min(1000, math.ceil(8 / -math.log10(max(r, 1e-16))))
rows = {}
for d in map(json.loads, open('results_twogrid_tg_scaling.jsonl')):
    if 'rho_sp' in d: rows.setdefault(TAG[(d['prob'], d['method'])], {})[d['m']] = d   # last entry per size wins
for t, g in rows.items():
    with open('latex/data/tg_%s.dat' % t, 'w') as f:
        f.write('n rhoB rhoF cycB cycF\n')
        for m in sorted(g):
            d = g[m]; f.write('%d %.6g %.6g %d %d\n' % (m * m, d['rhoE'], d['rho_sp'], cyc(d['rhoE']), cyc(d['rho_sp'])))
    print(t, open('latex/data/tg_%s.dat' % t).read())
