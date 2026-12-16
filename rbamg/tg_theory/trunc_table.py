import warnings; warnings.filterwarnings('ignore')
import numpy as np, json, scipy.sparse.linalg as sla
from tg_exact import TG, problem
m=31; out=[]
for name in ['poisson','aniso','wind','swirl']:
    tg=TG(problem(name,m),m)
    cr=float(max(abs(np.linalg.eigvals(tg.Tff.toarray()))))
    tab=np.zeros((4,4))
    for eta in range(4):
        for rho in range(4): tab[eta,rho]=tg.specrad((eta,eta,rho,rho))
    out.append(dict(problem=name,m=m,cr=cr,crk=cr**3,tab=tab.tolist()))
    print(f"\n{name} m={m}  rho(Tff)={cr:.3f}  rho(Tff)^k={cr**3:.3f}\n rows eta=0..3, cols rho=0..3")
    for eta in range(4): print("  eta=%d  "%eta+"  ".join(f"{v:8.3f}" for v in tab[eta]))
json.dump(out,open('trunc_table.json','w'))
