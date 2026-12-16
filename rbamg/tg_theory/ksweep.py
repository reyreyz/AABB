import warnings; warnings.filterwarnings('ignore')
import numpy as np, json
from tg_exact import TG, problem
m=31; ks=[1,2,3,4,6,8,12,16,24,32]; out=[]
for name in ['poisson','aniso','wind','swirl']:
    A=problem(name,m); rows=[]
    for k in ks:
        tg=TG(A,m,k=k); cr=float(max(abs(np.linalg.eigvals(tg.Tff.toarray()))))
        r=dict(k=k,markov=tg.specrad((0,0,0,0)),genmarkov=tg.specrad((k,k,0,0)),relaxonly=tg.specrad((0,0,k,k)),nm=tg.specrad((k,k,k,k)),crk=cr**k)
        rows.append(r); print(name,k,"  ".join(f"{a}={b:.3e}" for a,b in r.items() if a!='k'),flush=True)
    out.append(dict(problem=name,m=m,rows=rows))
json.dump(out,open('ksweep.json','w'))
