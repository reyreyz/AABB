import warnings; warnings.filterwarnings('ignore')
import numpy as np, json
from tg_exact import TG, problem
m=31; out=[]
for name in ['poisson','wind','swirl']:
    for rk in ['inj','ideal']:
        tg=TG(problem(name,m),m,k=3,split='rb',rkind=rk); tab=np.zeros((4,4))
        for eta in range(4):
            for rho in range(4): tab[eta,rho]=tg.specrad((eta,eta,rho,rho))
        out.append(dict(problem=name,R=rk,m=m,tab=tab.tolist()))
        print(f"\n{name} R={rk}  rows eta=0..3, cols rho=0..3")
        for eta in range(4): print("  eta=%d "%eta+" ".join(f"{v:8.4f}" for v in tab[eta]))
json.dump(out,open('trunc_rb.json','w'))
