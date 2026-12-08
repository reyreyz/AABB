r"""results_twin_sgd_mlstudy*.jsonl -> pgfplots data in latex/pgfplots/data:
  mls_<tag>_<var>.dat          n cyc WU fac oc   converged runs (cycles / work units to relative residual 1e-10)
  mls_<tag>_<var>_fail.dat     n cyc WU kind     failed runs, plotted in the band at the top of the panel:
                                                 kind 0 = stopped by the 300-cycle cap (still contracting),
                                                 1 = diverged (asymptotic factor >= 1), 2 = setup breakdown (singular coarse matrix)
  mlsew_<tag>_<m>_<var>.dat    W E R             per cycle: cumulative work units, ||x*-x||/||x*||, ||b-Ax||/||b||
  mls_limits.tex               \mlsTop<Tag><Cyc|WU>: y of the failure band, 1.7 x the largest converged value of the panel"""
import json, glob, numpy as np
D = '/home/user/AABB/rbamg/latex/pgfplots/data'
TAG = {'lognormal s=2': 'logn', 'rotated aniso FE': 'rot', 'recirculating': 'recirc', 'counterflow': 'cflow'}
VAR = {'twin W0': 'tw0', 'twin SGD': 'twsgd', 'PyAMG RS': 'rs', 'PyAMG SA': 'sa', 'PyAMG AIR': 'air'}
rows = [json.loads(l) for f in sorted(glob.glob('/home/user/AABB/rbamg/results_twin_sgd_mlstudy*.jsonl')) for l in open(f)]
last = {}
for r in rows: last[(r['prob'], r['m'], r['v'])] = r                      # latest row wins (resumable runs)
by = {}
for (p, m, v), r in last.items():
    if p in TAG and v in VAR: by.setdefault((TAG[p], VAR[v]), []).append(r)
top = {}
for (t, v), rs in by.items():
    for r in rs:
        if r.get('ok'):
            top[t, 'Cyc'] = max(top.get((t, 'Cyc'), 1), r['cyc']); top[t, 'WU'] = max(top.get((t, 'WU'), 1), r['wu'])
for (t, v), rs in sorted(by.items()):
    rs.sort(key=lambda r: r['n'])
    with open(f'{D}/mls_{t}_{v}.dat', 'w') as f:
        f.write('n cyc WU fac oc\n')
        for r in rs:
            if r.get('ok'): f.write('%d %d %.2f %.4f %.3f\n' % (r['n'], r['cyc'], r['wu'], r['fac'], r['oc']))
    with open(f'{D}/mls_{t}_{v}_fail.dat', 'w') as f:
        f.write('n cyc WU kind\n')
        for r in rs:
            if r.get('ok'): continue
            kind = 2 if 'err_msg' in r else (1 if r.get('fac', 99) >= 1 else 0)
            f.write('%d %.4g %.4g %d\n' % (r['n'], 1.7 * top.get((t, 'Cyc'), 300), 1.7 * top.get((t, 'WU'), 1e3), kind))
    for r in rs:
        if 'wus' not in r: continue
        with open(f'{D}/mlsew_{t}_{r["m"]}_{v}.dat', 'w') as f:
            f.write('W E R\n')
            for w, e, q in zip(r['wus'], r['err'], r['res']):
                if np.isfinite(e) and e < 1e4: f.write('%.3f %.4e %.4e\n' % (w, max(e, 1e-16), max(q, 1e-16)))
import os
for t in TAG.values():                                                     # header-only placeholders so every panel compiles
    for v in VAR.values():
        for fn, hd in ((f'mls_{t}_{v}.dat', 'n cyc WU fac oc'), (f'mls_{t}_{v}_fail.dat', 'n cyc WU kind')) + tuple(
                (f'mlsew_{t}_{m}_{v}.dat', 'W E R') for m in (63, 511)):
            if not os.path.exists(f'{D}/{fn}'): open(f'{D}/{fn}', 'w').write(hd + '\n')
        for q in ('Cyc', 'WU'): top.setdefault((t, q), 300 if q == 'Cyc' else 1e3)
with open(f'{D}/mls_limits.tex', 'w') as f:
    for (t, q), y in sorted(top.items()): f.write('\\def\\mlsTop%s%s{%.4g}\n' % (t.capitalize(), q, 1.7 * y))
print('wrote', len(by), 'series;', sorted({k[0] for k in by}), sorted({k[1] for k in by}))
