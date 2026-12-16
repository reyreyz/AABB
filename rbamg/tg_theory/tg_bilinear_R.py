import warnings; warnings.filterwarnings('ignore')
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, json
from tg_bilinear import TGB
from swirl_scan import swirl
def Rk(tg):   # left analogue: R_k^T = P + Q sum_{l<k} (Qbar T^T Q)^l Qbar T^T P   (one R-flow step, eta=k)
    TT=tg.T.T.tocsr(); K=(tg.Qb@TT@tg.Q).tocsr(); X=(tg.Qb@TT@tg.P0).tocsr(); S=X
    for _ in range(1,tg.k): X=(K@X).tocsr(); S=S+X
    return (tg.P0+tg.Q@S).T.tocsr()
if __name__=="__main__":
    eps=1e-2; k=3; out=[]
    for m in [15,31,63,127]:
        tg=TGB(swirl(m,eps),m,k=k); R0=tg.R
        cr=float(max(abs(sla.eigs(tg.Tff,k=3,which='LM',return_eigenvectors=False,ncv=40,maxiter=50000)))) if m>15 else float(max(abs(np.linalg.eigvals(tg.Tff.toarray()))))
        r=dict(m=m,cr=cr,crk=cr**k)
        r['markov']=tg.specrad((0,0,0,0)); r['nmP']=tg.specrad((k,k,k,k))
        tg.R=Rk(tg); r['raq']=float(abs((tg.R@tg.Ah@tg.Q)).max()); r['markovR']=tg.specrad((0,0,0,0)); r['nmPR']=tg.specrad((k,k,k,k)); r['genPR']=tg.specrad((k,k,0,0))
        out.append(r); print(r,flush=True); json.dump(out,open('tg_bilinear_R.json','w'))
