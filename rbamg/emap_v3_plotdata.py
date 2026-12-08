"""data for latex/pgfplots/emap_v3.tex: (a) 3D rotated anisotropy, (b,c,d) PW twin k4 PT vs PW/SA in 2D (WU vs n)"""
import json, os
D = 'latex/pgfplots/data'; os.makedirs(D, exist_ok=True)
def write(name, rows):
    with open(os.path.join(D, name), 'w') as f:
        f.write('n WU\n'); [f.write('%d %.1f\n' % r) for r in sorted(rows)]
# (a) 3D rotated anisotropy
R = [json.loads(l) for l in open('results_rot3d_scaling.jsonl')]
for m in (16, 24, 32):
    for l in open('results_emap_3dh_m%d.jsonl' % m):
        r = json.loads(l)
        if r['prob'] == 'aniso3d rot 1e-3': R.append(dict(r, n=m ** 3))
best = {}
for r in R:
    key = (r['method'], 'tw' if r['rung'].startswith('tw') else 'E', r['n'])
    if r['method'] in ('SA', 'RS', 'PW') and r.get('ok') and (r['rung'] in ('E', 'tw JG', 'tw FGS')):
        best[key] = min(best.get(key, 1e9), r['wu'])
for meth, kind, f in (('SA', 'E', 'e3_rot3d_SA'), ('PW', 'E', 'e3_rot3d_PW'), ('RS', 'E', 'e3_rot3d_RS'), ('RS', 'tw', 'e3_rot3d_RStwin')):
    write(f + '.dat', [(n, w) for (a, b, n), w in best.items() if a == meth and b == kind])
# (b-d) PW twin, 2D, m = 128, 256, 512
P = [dict(json.loads(l), v=json.loads(l)['v'].replace('PW twin', 'PW twin k2 R1')) for l in open('results_emap_pwr.jsonl') if json.loads(l)['v'] in ('PW', 'SA', 'PW twin')]
P += [json.loads(l) for l in open('results_pw_k4_all.jsonl')]   # newer (300-cycle cap) overrides the older pwr rows
P += [json.loads(l) for l in open('results_pwk512.jsonl')] if os.path.exists('results_pwk512.jsonl') else []
for prob in ('heatflux', 'aniso2', 'aniso4'):
    for v, f in (('PW', 'PW'), ('SA', 'SA'), ('PW twin k2 R1', 'k2'), ('PW twin k4 PT', 'k4')):
        rows = {}
        for r in P:
            if r.get('prob') == prob and r.get('v') == v and r.get('m', 0) >= 64: rows[r['m'] ** 2] = r
        write('e3_%s_%s.dat' % (prob, f), [(n, r['wu']) for n, r in rows.items() if r.get('ok')])
        write('e3_%s_%s_bad.dat' % (prob, f), [(n, r['wu']) for n, r in rows.items() if not r.get('ok') and 'wu' in r])
