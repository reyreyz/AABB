"""Flow (4.2) for P and (transposed) for R, from injection, stationary dual Pbar(0), Q(0).
P(t)=P0+Q0 W, Qbar(t)=Q0^T-W P0^T. Update W <- W + sum_{l=1}^{eta} (Tff - W Tcf)^{l-1} G(W),
G(W)=Qbar T P = Tfc + Tff W - W Tcc - W Tcf W.  R-flow: same with T^T."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, json, scipy.linalg as sl
from tg_exact import TG, problem
def flow(T,C,F,eta,steps):
    Tcc,Tcf,Tfc,Tff=T[np.ix_(C,C)],T[np.ix_(C,F)],T[np.ix_(F,C)],T[np.ix_(F,F)]
    W=np.zeros((len(F),len(C))); hist=[W.copy()]
    for _ in range(steps):
        G=Tfc+Tff@W-W@Tcc-W@Tcf@W; K=Tff-W@Tcf
        if eta=='inf': W=W+np.linalg.solve(np.eye(len(F))-K,G)
        else:
            S=G.copy(); acc=G.copy()
            for l in range(2,eta+1): S=K@S; acc+=S
            W=W+acc
        hist.append(W.copy())
        if not np.isfinite(W).all() or np.abs(W).max()>1e8: break
    return hist
def sin_angle(U,V):
    Qu=sl.orth(U); Qv=sl.orth(V); return float(np.linalg.norm(Qu-Qv@(Qv.conj().T@Qu),2))
if __name__=="__main__":
    m=15; k=3; res=[]
    for name in ['poisson','wind','swirl']:
        tg=TG(problem(name,m),m,k=k); T=tg.T.toarray(); Ah=tg.Ah.toarray(); n=tg.n; C,F=tg.C,tg.F; nc=len(C)
        lam,VR=np.linalg.eig(T); o=np.argsort(-abs(lam)); lam,VR=lam[o],VR[:,o]; VL=np.linalg.inv(VR)  # rows: left eigvecs
        gap=(abs(lam[nc-1]),abs(lam[nc])); opt=abs(lam[nc])**k
        Dr=VR[:,:nc]; Dl=VL[:nc].conj().T
        for eta in [1,3,'inf']:
            hp=flow(T,C,F,eta,60); hr=flow(T.T,C,F,eta,60)
            rows=[]
            for t in range(min(len(hp),len(hr))):
                P=np.zeros((n,nc)); P[C]=np.eye(nc); P[F]=hp[t]
                R=np.zeros((n,nc)); R[C]=np.eye(nc); R[F]=hr[t]; R=R.T
                if not (np.isfinite(P).all() and np.isfinite(R).all()): break
                E=(np.eye(n)-P@np.linalg.solve(R@Ah@P,R@Ah))@np.linalg.matrix_power(T,k)
                Bi=np.linalg.inv(np.hstack([P,tg.Q.toarray()])); Qb=Bi[nc:]
                rows.append(dict(t=t,sinP=sin_angle(P,Dr),sinR=sin_angle(R.T,Dl),resP=float(np.abs(Qb@T@P).max()),
                                 rhoTG=float(max(abs(np.linalg.eigvals(E))))))
            res.append(dict(problem=name,m=m,k=k,eta=str(eta),lam_nc=gap[0],lam_nc1=gap[1],opt=opt,rows=rows))
            r0,rl=rows[0],rows[-1]
            print(f"{name:8s} eta={str(eta):3s} |l_nc|={gap[0]:.4f} |l_nc+1|={gap[1]:.4f} opt={opt:.4f} | t=0: sinP={r0['sinP']:.2e} sinR={r0['sinR']:.2e} rhoTG={r0['rhoTG']:.4f} | t={rl['t']}: sinP={rl['sinP']:.2e} sinR={rl['sinR']:.2e} resP={rl['resP']:.1e} rhoTG={rl['rhoTG']:.4f}",flush=True)
    json.dump(res,open('flow.json','w'))
