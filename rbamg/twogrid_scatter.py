"""Scatter of rho(E') vs rho(E_best) for all pairs at the largest sizes (2D m=64, 3D m=16), final fixed rules, exact transfers."""
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fs = ['results_twogrid_final_m64a.jsonl', 'results_twogrid_final_m64b.jsonl', 'results_twogrid_final_m64c.jsonl',
      'results_twogrid_final_m16_3d.jsonl', 'results_twogrid_final_m16_3dh.jsonl']
R = [r for f in fs for r in map(json.loads, open(f)) if 'err' not in r]
fl = 1e-4
groups = {'C/F (RS, RSd, AIR)': ('#2a6fdb', 'o', ('RS', 'RSd', 'AIR')), 'aggregation (SA, UA, PW)': ('#e07b39', 's', ('SA', 'UA', 'PW'))}
fig, ax = plt.subplots(figsize=(5.6, 5.2), dpi=200)
ax.fill_between([fl, 1.2], [fl, 1.2], [1.2, 1.2], color='#f2dede', alpha=.5, lw=0)
for lab, (c, mk, ms) in groups.items():
    for dim, alpha in (('2D', 0.85), ('3D', 0.85)):
        S = [r for r in R if r['method'] in ms and (r['n'] == 4096 and (r['fam'][:2] in ('F8', 'F9')) == (dim == '3D'))]
        x = [max(min(r['rhoE'], r['rhoE_blk'], r['rhoE_ff'], r.get('rhoE_blkfull', 9)), fl) for r in S]; y = [max(r['rho_tw'], fl) for r in S]
        ax.scatter(x, y, s=16 if dim == '2D' else 22, c=c if dim == '2D' else 'white', edgecolors=c, marker=mk, linewidths=1, alpha=alpha,
                   label='%s, %s' % (lab, '2D m=64' if dim == '2D' else '3D m=16'), zorder=3)
ax.plot([fl, 1.2], [fl, 1.2], color='#555', lw=1); ax.plot([fl, 1.2], [fl / 10, .12], color='#999', lw=.8, ls='--')
ax.text(1.5e-4, 7e-1, 'E′ worse', color='#a94442', fontsize=8); ax.text(0.12, 1.5e-2, '10× smaller ρ', color='#777', fontsize=7, rotation=45)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(fl, 1.2); ax.set_ylim(fl, 1.2)
ax.set_xlabel('ρ(E_best): literature method, best of its smoother options'); ax.set_ylabel("ρ(E′): limit transfers + twin smoother")
ax.set_title('Two-grid convergence factors, %d (problem, method) pairs (values < 1e-4 drawn at 1e-4)' % len(R), fontsize=8.5)
ax.grid(True, which='major', color='#ddd', lw=.6); ax.legend(fontsize=7, loc='upper left', bbox_to_anchor=(0.0, 0.93), frameon=True)
fig.tight_layout(); fig.savefig('latex/figures/twogrid_scatter.png'); fig.savefig('latex/figures/twogrid_scatter.pdf')
print(len(R))
