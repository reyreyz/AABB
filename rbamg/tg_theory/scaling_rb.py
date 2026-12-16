import warnings; warnings.filterwarnings('ignore')
import numpy as np, json, scipy.sparse.linalg as sla
from tg_exact import TG, problem
def cr(tg):
    T=tg.Tff
    if T.shape[0]<1500: return float(max(abs(np.linalg.eigvals(T.toarray()))))
    return float(max(abs(sla.eigs(T,k=3,which='LM',return_eigenvectors=False,maxiter=50000,ncv=40))))
out=[]
for name in ['poisson','aniso','wind','swirl']:
    for m in [15,31,63,127]:
        for k,rk in [(1,'inj'),(3,'inj'),(1,'ideal'),(3,'ideal')]:
            tg=TG(problem(name,m),m,k=k,split='rb',rkind=rk)
            r=dict(problem=name,split='rb',R=rk,m=m,k=k,cr=cr(tg),markov=tg.specrad((0,0,0,0)),genmarkov=tg.specrad((k,k,0,0)),nm=tg.specrad((k,k,k,k)))
            out.append(r); print(r,flush=True); json.dump(out,open('scaling_rb.json','w'))
