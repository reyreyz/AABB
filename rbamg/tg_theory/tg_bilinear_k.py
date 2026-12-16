import warnings; warnings.filterwarnings('ignore')
import numpy as np, scipy.sparse.linalg as sla, json
from tg_bilinear import TGB, errhist
from tg_bilinear_R import Rk
from swirl_scan import swirl
eps=1e-2; out=dict(ksweep=[],scal=[],hist={})
def cfgs(tg,k):
    r={}; R0=tg.R
    r['markov']=tg.specrad((0,0,0,0)); r['nmP']=tg.specrad((k,k,k,k))
    tg.R=Rk(tg); r['nmPR']=tg.specrad((k,k,k,k)); tg.R=R0; return r
m=63; A=swirl(m,eps)
cr=float(max(abs(np.linalg.eigvals(TGB(A,m,k=1).Tff.toarray()))))
for k in [1,2,3,4,6,8,12,16]:
    tg=TGB(A,m,k=k); r=dict(k=k,crk=cr**k,**cfgs(tg,k)); out['ksweep'].append(r); print(r,flush=True)
    json.dump(out,open('tg_bilinear_k.json','w'))
for m in [15,31,63,127]:
    A=swirl(m,eps)
    for k in [3,8]:
        tg=TGB(A,m,k=k); r=dict(m=m,k=k,**cfgs(tg,k)); out['scal'].append(r); print(r,flush=True)
        if m==127 and k==8:
            out['hist']['markov']=errhist(tg,(0,0,0,0),30); out['hist']['nmP']=errhist(tg,(k,k,k,k),30)
            tg.R=Rk(tg); out['hist']['nmPR']=errhist(tg,(k,k,k,k),30)
        json.dump(out,open('tg_bilinear_k.json','w'))
print('done')
