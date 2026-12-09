"""Hard-problem table at the largest sizes (2D m=64, 3D m=16): pairs with rho_E >= 0.2.
columns: rho_E | rho_E_best | rho_E' (exact limit transfers, final rules) | rho_E' sparse (k-step flow, drop .05) [nnz/col P' / E's P]"""
import json
D = {}; S = {}
for f in ('results_twogrid_final_m64a.jsonl', 'results_twogrid_final_m64b.jsonl', 'results_twogrid_final_m64c.jsonl', 'results_twogrid_final_m16_3d.jsonl', 'results_twogrid_final_m16_3dh.jsonl'):
    for r in map(json.loads, open(f)):
        if 'err' not in r: D[(r['fam'], r['prob'], r['method'])] = r
for f in ('results_twogrid_sparse2_m64a.jsonl', 'results_twogrid_sparse2_m64b.jsonl', 'results_twogrid_sparse2_m64c.jsonl', 'results_twogrid_sparse2_m16_3d.jsonl'):
    for r in map(json.loads, open(f)):
        if 'err' not in r: S[(r['fam'], r['prob'], r['method'])] = r
L = ['| family | problem | method | ρ_E | ρ_E_best | ρ_E′ exact | ρ_E′ sparse (nnz/col vs E) |', '|---|---|---|---|---|---|---|']
n = 0
for k, d in D.items():
    if d['rhoE'] < 0.2: continue
    Eb = min(d['rhoE'], d['rhoE_blk'], d['rhoE_ff'], d.get('rhoE_blkfull', 9)); s = S.get(k)
    sp_ = '%.3f (%.0f vs %.0f)' % (s['rho_sp'], s['nnzP'], s['nnzE']) if s else ''
    L.append('| %s | %s | %s | %.2f | %.2f | **%.3f** | %s |' % (k[0], k[1], k[2], d['rhoE'], Eb, d['rho_tw'], sp_)); n += 1
out = '\n'.join(L); open('results_twogrid_hard_table.md', 'w').write('# Hard pairs (rho_E >= 0.2), 2D m=64 / 3D m=16: %d pairs\n\n' % n + __doc__ + '\n' + out + '\n'); print(n)
