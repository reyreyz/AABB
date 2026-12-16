import warnings; warnings.filterwarnings('ignore')
import numpy as np, scipy.sparse as sp
from tg_exact import TG
from flow import flow, sin_angle
def swirl(m,eps):
    from tg_exact import lap1,d1up
    h=1/(m+1); I=sp.identity(m); x=np.arange(1,m+1)*h; X,Y=np.meshgrid(x,x,indexing='ij'); u,v=2*X-1,2*Y-1
    bx,by=(2*v*(1-u**2)).ravel(),(-2*u*(1-v**2)).ravel(); L=(sp.kron(lap1(m),I)+sp.kron(I,lap1(m)))/h**2
    Dxm=sp.kron(d1up(m),I)/h; Dxp=-sp.kron(d1up(m).T,I)/h; Dym=sp.kron(I,d1up(m))/h; Dyp=-sp.kron(I,d1up(m).T)/h
    C=sp.diags(np.maximum(bx,0))@Dxm+sp.diags(np.minimum(bx,0))@Dxp+sp.diags(np.maximum(by,0))@Dym+sp.diags(np.minimum(by,0))@Dyp
    return (eps*L+C).tocsr()
if __name__=="__main__":
  for m in [11,13,15]:
   for eps in [1e-2,3e-2,1e-1]:
     for om in [0.5]:
         tg=TG(swirl(m,eps),m,k=3,omega=om); T=tg.T.toarray(); Ah=tg.Ah.toarray(); n=tg.n; C,F=tg.C,tg.F; nc=len(C)
         mu,V=np.linalg.eig(Ah); o=np.argsort(abs(mu)); mu,V=mu[o],V[:,o]; VL=np.linalg.inv(V)
         gap=abs(mu[nc-1])/abs(mu[nc]); cond=np.linalg.cond(V[:nc][:, :0].T) if False else np.linalg.cond(V[C][:, :nc])
         hp=flow(T,C,F,'inf',300); hr=flow(T.T,C,F,'inf',300)
         ok=len(hp)==301 and len(hr)==301
         s=(sin_angle(np.vstack([np.eye(nc),hp[-1]])[np.argsort(np.r_[C,F])],V[:,:nc]),sin_angle(np.vstack([np.eye(nc),hr[-1]])[np.argsort(np.r_[C,F])],VL[:nc].conj().T)) if ok else None
         print(f"m={m} eps={eps} om={om} gap={gap:.3f} condVC={cond:.1e} flow_ok={ok} sin={s}",flush=True)
