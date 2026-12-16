import warnings; warnings.filterwarnings('ignore')
import numpy as np, json, scipy.linalg as sl
from tg_exact import TG, problem
from flow import flow, sin_angle
m=15; k=3
for name in ['poisson','wind','swirl','aniso']:
    tg=TG(problem(name,m),m,k=k); T=tg.T.toarray(); Ah=tg.Ah.toarray(); n=tg.n; C,F=tg.C,tg.F; nc=len(C)
    mu,VR=np.linalg.eig(Ah); o=np.argsort(abs(mu)); mu,VR=mu[o],VR[:,o]; VL=np.linalg.inv(VR)
    Dr,Dl=VR[:,:nc],VL[:nc].conj().T
    lam=1-mu; pred={}
    for eta in [1,3,'inf']:
        lf=lam[nc:]; mf=mu[nc:]; mc=mu[:nc]
        fac=(np.ones_like(lf) if eta=='inf' else lf**eta)
        g=(lambda a: a)(np.max(np.abs(fac[None,:]*0+ (0 if eta=='inf' else lf[None,:]**eta) + (1-(0 if eta=='inf' else lf[None,:]**eta))*mc[:,None]/mf[None,:])))
        pred[str(eta)]=float(g)
    # does the optimal (near-kernel) subspace complement F? check P-form exists
    blk=Dr[C]; cond=np.linalg.cond(blk)
    print(f"\n{name}: |mu_nc|={abs(mu[nc-1]):.4f} |mu_nc+1|={abs(mu[nc]):.4f}  cond(V_C block)={cond:.1e}  predicted local rate {pred}")
    for eta in [1,3,'inf']:
        hp=flow(T,C,F,eta,200); hr=flow(T.T,C,F,eta,200)
        for t in [0,5,10,20,50,100,200]:
            if t>=len(hp) or t>=len(hr): print(f"   eta={eta} t={t}: diverged"); break
            P=np.zeros((n,nc),complex); P[C]=np.eye(nc); P[F]=hp[t]; R=np.zeros((n,nc)); R[C]=np.eye(nc); R[F]=hr[t]
            E=(np.eye(n)-P@np.linalg.solve(R.T@Ah@P,R.T@Ah))@np.linalg.matrix_power(T,k)
            print(f"   eta={str(eta):3s} t={t:3d} sinP={sin_angle(P,Dr):.2e} sinR={sin_angle(R,Dl):.2e} rhoTG={max(abs(np.linalg.eigvals(E))):.4f}")
