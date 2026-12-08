"""results_twin_nontriv_study.jsonl -> latex/pgfplots/data/nt_<prob>_<var>.dat (n cyc WU oc) and
ntew_<prob>_<m>_<var>.dat (W R E): per cycle cumulative work, relative residual, relative error"""
import json, numpy as np
D = '/home/user/AABB/rbamg/latex/pgfplots/data'
VAR = {'twin non-trivial': 'nt', 'twin trivial': 'tr', 'PyAMG AIR': 'air', 'PyAMG RS': 'rs', 'PyAMG SA': 'sa'}
rows = {}
for l in open('/home/user/AABB/rbamg/results_twin_nontriv_study.jsonl'):
    r = json.loads(l); rows[r['prob'], r['m'], r['v']] = r
for p in {k[0] for k in rows}:
    for v, t in VAR.items():
        rs = sorted([r for k, r in rows.items() if k[0] == p and k[2] == v], key=lambda r: r['n'])
        with open(f'{D}/nt_{p}_{t}.dat', 'w') as f:
            f.write('n cyc WU oc\n')
            for r in rs:
                if r['ok']: f.write('%d %d %.2f %.3f\n' % (r['n'], r['cyc'], r['wu'], r['oc']))
        with open(f'{D}/nt_{p}_{t}_fail.dat', 'w') as f:
            f.write('n\n')
            for r in rs:
                if not r['ok']: f.write('%d\n' % r['n'])
        for r in rs:
            with open(f'{D}/ntew_{p}_{r["m"]}_{t}.dat', 'w') as f:
                f.write('W R E\n')
                for w, q, e in zip(r['wus'], r['res'], r['err']):
                    if np.isfinite(w) and np.isfinite(q) and q < 1e3: f.write('%.3f %.4e %.4e\n' % (w, max(q, 1e-16), max(e, 1e-16)))
print('ok')
