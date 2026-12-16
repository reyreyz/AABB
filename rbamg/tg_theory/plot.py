import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'#e6e6e6'})
blue=['#c6dbef','#6baed6','#2171b5','#08306b']; grey='#808080'
fig,ax=plt.subplots(1,4,figsize=(17,4.2))
# (a) truncation: red-black, wind, injection R and ideal R
T={(d['problem'],d['R']):np.array(d['tab']) for d in json.load(open('trunc_rb.json'))}
for rk,ls in [('inj','--'),('ideal','-')]:
    tab=T[('wind',rk)]
    ax[0].plot(range(4),[tab[i,i] for i in range(4)],ls,marker='o',color='#2171b5',label=f'η=ρ, R {"injection" if rk=="inj" else "ideal"}')
    ax[0].plot(range(4),tab[:,0],ls,marker='s',color=grey,label=f'η only (ρ=0), R {"injection" if rk=="inj" else "ideal"}')
ax[0].axhline(0.2**3,color='k',lw=0.8,ls=':'); ax[0].text(2.1,0.2**3*1.2,'ρ(Q̄TQ)³ = 0.008',fontsize=8.5)
ax[0].set_yscale('log'); ax[0].set_xticks(range(4)); ax[0].set_xlabel('memory terms kept (η, ρ)'); ax[0].set_ylabel('ρ(E)')
ax[0].set_title('(a) truncation, wind 31², red-black, k=3'); ax[0].legend(fontsize=7.5,frameon=False,loc='upper right',bbox_to_anchor=(1.0,0.93))
# (b) k sweep, full coarsening, injection P and R, poisson
d=[x for x in json.load(open('ksweep.json')) if x['problem']=='poisson'][0]['rows']; k=[r['k'] for r in d]
ax[1].plot(k,[r['markov'] for r in d],'--',color=grey,marker='o',ms=4,label='Markovian (0,0)')
ax[1].plot(k,[r['genmarkov'] for r in d],color=blue[1],marker='o',ms=4,label='gen. Markovian (k,0)')
ax[1].plot(k,[r['nm'] for r in d],color=blue[3],marker='o',ms=4,label='fully non-Markovian (k,k)')
ax[1].plot(k,[r['crk'] for r in d],':',color='k',label='ρ(Q̄TQ)^k')
ax[1].set_yscale('log'); ax[1].set_xlabel('relaxation sweeps k'); ax[1].set_title('(b) Poisson 31², full coarsening, injection')
ax[1].legend(fontsize=7.5,frameon=False)
# (c) scaling red-black
S=json.load(open('scaling_rb.json')); ms=[15,31,63,127]
for prob,mk in [('poisson','o'),('wind','s'),('swirl','^')]:
    for rk,ls in [('inj','--'),('ideal','-')]:
        r=[x for x in S if x['problem']==prob and x['R']==rk and x['k']==3]
        ax[2].plot([x['m'] for x in r],[x['nm'] for x in r],ls,marker=mk,ms=4,color=(grey if rk=='inj' else blue[3]),
                   label=f'{prob}, R {"inj." if rk=="inj" else "ideal"}')
ax[2].set_xscale('log',base=2); ax[2].set_yscale('log'); ax[2].set_xticks(ms); ax[2].set_xticklabels([f'{m}²' for m in ms])
ax[2].set_xlabel('n'); ax[2].text(15,0.0095,'R ideal: all three = 0.2³',fontsize=8.5,color='#08306b'); ax[2].set_title('(c) fully non-Markovian, red-black, k=3'); ax[2].legend(fontsize=7,frameon=False,ncol=2)
# (d) flow
F=[x for x in json.load(open('flow3.json')) if x['problem']=='lognormal' and x['omega']==0.5][0]; rows=F['rows']; t=[r['t'] for r in rows]
ax[3].plot(t,[r['sinP'] for r in rows],color=blue[3],label='sin∠(P(τ), optimal)')
ax[3].plot(t,[r['sinR'] for r in rows],'--',color=blue[1],label='sin∠(R(τ)ᴴ, optimal)')
ax[3].plot(t,[r['rhoTG']-F['opt'] for r in rows],color='#d95f02',label='ρ_TG(τ) − ρ_opt')
ax[3].plot(t,[F['rate']**tt*1.2 for tt in t],':',color='k',label='(|μ_nc|/|μ_nc+1|)^τ')
ax[3].set_yscale('log'); ax[3].set_ylim(1e-6,2); ax[3].set_xlabel('flow step τ')
ax[3].set_title('(d) flow from injection, lognormal 15², ω=0.5'); ax[3].legend(fontsize=7.5,frameon=False)
plt.tight_layout(); plt.savefig('tg_theory.png',dpi=150)
