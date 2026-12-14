"""Adds T_b T_f C T'_f^2 (alternating post-smoothing) to the two-level SA recirculation 64^2 study (tg_sarecirc_powers.py):
dense E, rho(E), ||E^p||_2 for p = 1..30, truncated and ideal transfers; replots with all cycles.
usage: RBCYCLE=tpt python tg_sarecirc_powers_alt.py"""
import json, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import ml_twin as MT, ml_twin_run as R, tg_tpt as TT
m, PMAX = 64, 30; g, kw = R.G['F3 convdiff']['recirc eps1e-04']; A = sp.csr_matrix(g(m, **kw)); n = A.shape[0]; z = np.zeros(n)
out = json.load(open('logs_cmp/tg_sarecirc_powers.json')); ALT = "2+2 T_b T_f C T'_f²"
lv = MT.twin_level(A, 'SA', np.ones(n), local=True); P, Rr = TT.ideal(A, lv)
for tr in ('truncated', 'ideal'):
    l0 = dict(lv)
    if tr == 'ideal': l0['P'], l0['R'] = P, Rr
    T = MT.TwinML(A, 'SA', max_levels=2, afilt=0.0, lv0=l0)
    for L in T.L: L['pre'], L['post'] = [('q', 'f')] * 2, [('a', 'f'), ('a', 'b')]
    I = np.eye(n); E = np.column_stack([T.cycle(I[:, j].copy(), z) for j in range(n)])
    rho = float(np.abs(np.linalg.eigvals(E)).max()); X = np.eye(n); nr = []
    for p in range(PMAX): X = E @ X; nr.append(float(spla.svds(X, k=1, return_singular_vectors=False)[0]))
    out['%s, %s' % (ALT, tr)] = dict(rho=rho, norms=nr)
    print('%-36s rho %.4f  ||E|| %.3g  ||E^5|| %.3g  ||E^10|| %.3g  ||E^30|| %.3g' % (ALT + ', ' + tr, rho, nr[0], nr[4], nr[9], nr[-1]), flush=True)
json.dump(out, open('logs_cmp/tg_sarecirc_powers.json', 'w'))
STY = {'pyamg as shipped': ('#8a8a8a', '--'), 'matched 1+1': ('#b0b0b0', ':'), 'matched 2+2': ('#5a5a5a', '-'),
       'Dec 10 hybrid': '#257de0', "1+1 T_b C T'_f": '#f47230', "2+2 T_b² C T'_f²": '#2a9d5c', ALT: '#9b4dca'}
fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True, constrained_layout=True); p = np.arange(1, PMAX + 1)
for ax, tr in zip(axs, ('truncated', 'ideal')):
    for k in ('pyamg as shipped', 'matched 1+1', 'matched 2+2'):
        c, ls = STY[k]; ax.semilogy(p, out[k]['norms'], color=c, ls=ls, lw=1.5, label='%s  (ρ=%.3f)' % (k, out[k]['rho']))
    for k in ('Dec 10 hybrid', "1+1 T_b C T'_f", "2+2 T_b² C T'_f²", ALT):
        d = out['%s, %s' % (k, tr)]; c = STY[k]
        ax.semilogy(p, d['norms'], color=c, lw=2.4 if k == ALT else 1.8, label='%s  (ρ=%.3f)' % (k, d['rho']))
        ax.semilogy(p, d['rho'] ** p, color=c, lw=1, ls=(0, (2, 2)), alpha=.7)
    ax.axhline(1, color='#999999', lw=.8); ax.set_xlabel('p'); ax.grid(alpha=.2, lw=.5)
    ax.set_title('ours with %s transfers' % tr, fontsize=10); ax.legend(fontsize=8, frameon=False, loc='lower left')
axs[0].set_ylabel('‖Eᵖ‖₂')
fig.suptitle('Two-level SA, recirculation ε=10⁻⁴, n=64²: ‖Eᵖ‖₂ (solid) and ρᵖ (thin dotted, ours)', fontsize=11)
fig.savefig('logs_cmp/tg_sarecirc_powers.png', dpi=130); fig.savefig('logs_cmp/tg_sarecirc_powers.pdf')
