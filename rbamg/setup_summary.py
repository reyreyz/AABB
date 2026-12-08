import json, sys, numpy as np
for f in sys.argv[1:]:
    R=[json.loads(l) for l in open(f)]; P={}
    for r in R: P.setdefault((r['fam'],r['prob']),[]).append(r)
    print(f); G=[]
    for k,L in P.items():
        tot=lambda r: r['solve']+r['setup'] if r.get('ok') else np.inf
        sol=lambda r: r['solve'] if r.get('ok') else np.inf
        E=[r for r in L if r['rung']=='E']; T=[r for r in L if r['rung']!='E']
        be=min(E,key=tot); bt=min(T,key=tot); g=tot(be)/tot(bt); gs=min(map(sol,E))/min(map(sol,T)); G.append(g)
        print('  %-12s %-22s bestE %6.0f %-4s twin %6.0f %-16s total %.2f solve-only %.2f'%(k[0],k[1],tot(be),be['method'],tot(bt),bt['method']+' '+bt['rung'],g,gs))
    G=np.array(G); print('  wins %d/%d, median %.2f'%((G>1).sum(),len(G),np.median(G)))
