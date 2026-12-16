import warnings; warnings.filterwarnings('ignore')
import numpy as np, scipy.sparse as sp, scipy.linalg as sl, json
from tg_exact import TG
from flow import flow, sin_angle
def lognormal(m,wind=0.0,seed=0):
    rng=np.random.default_rng(seed); h=1/(m+1); n=m*m
    g=rng.standard_normal((m+2,m+2)); from scipy.ndimage import gaussian_filter; g=gaussian_filter(g,1.5); g/=g.std()
    kap=np.exp(1.5*g)                      # cell-ish coefficient at nodes incl. boundary
    idx=lambda i,j: i*m+j; rows=[];cols=[];vals=[]
    for i in range(m):
        for j in range(m):
            d=0
            for di,dj in [(1,0),(-1,0),(0,1),(0,-1)]:
                kf=0.5*(kap[i+1,j+1]+kap[i+1+di,j+1+dj])/h**2; d+=kf
                ii,jj=i+di,j+dj
                if 0<=ii<m and 0<=jj<m: rows.append(idx(i,j));cols.append(idx(ii,jj));vals.append(-kf)
            if wind:                       # upwind, constant wind (cos30, sin30)
                bx,by=wind*np.cos(np.pi/6),wind*np.sin(np.pi/6); d+=(bx+by)/h
                if i>0: rows.append(idx(i,j));cols.append(idx(i-1,j));vals.append(-bx/h)
                if j>0: rows.append(idx(i,j));cols.append(idx(i,j-1));vals.append(-by/h)
            rows.append(idx(i,j));cols.append(idx(i,j));vals.append(d)
    return sp.csr_matrix((vals,(rows,cols)),shape=(n,n))
m=15; k=3; out=[]
for name,A in [('lognormal',lognormal(m)),('lognormal+wind',lognormal(m,wind=30.0))]:
    for om in [0.5,0.8]:
        tg=TG(A,m,k=k,omega=om); T=tg.T.toarray(); Ah=tg.Ah.toarray(); n=tg.n; C,F=tg.C,tg.F; nc=len(C)
        mu,VR=np.linalg.eig(Ah); o=np.argsort(abs(mu)); mu,VR=mu[o],VR[:,o]; VL=np.linalg.inv(VR)
        lam=np.linalg.eigvals(T); lamabs=np.sort(abs(lam))[::-1]
        same=np.allclose(np.sort(abs(1-mu[:nc])),np.sort(lamabs[:nc]))
        Dr,Dl=VR[:,:nc],VL[:nc].conj().T; cond=np.linalg.cond(Dr[C]); condL=np.linalg.cond(Dl[C])
        rate=abs(mu[nc-1])/abs(mu[nc]); opt=lamabs[nc]**k
        print(f"\n{name} omega={om}: |mu_nc|/|mu_nc+1|={rate:.3f} cond(VR_C)={cond:.1e} cond(VL_C)={condL:.1e} near-kernel==dominant|lam|: {same}  optimal rho_TG={opt:.4f}  min Re(lam)={lam.real.min():.2f}")
        hp=flow(T,C,F,'inf',400); hr=flow(T.T,C,F,'inf',400); rows=[]
        for t in range(min(len(hp),len(hr))):
            P=np.zeros((n,nc)); P[C]=np.eye(nc); P[F]=hp[t]; R=np.zeros((n,nc)); R[C]=np.eye(nc); R[F]=hr[t]
            if t%1==0:
                E=(np.eye(n)-P@np.linalg.solve(R.T@Ah@P,R.T@Ah))@np.linalg.matrix_power(T,k)
                rows.append(dict(t=t,sinP=sin_angle(P,Dr),sinR=sin_angle(R,Dl),rhoTG=float(max(abs(np.linalg.eigvals(E))))))
        for r in rows:
            if r['t'] in (0,1,2,5,10,20,50,100,200,400) or r is rows[-1]: print(f"   t={r['t']:3d} sinP={r['sinP']:.2e} sinR={r['sinR']:.2e} rhoTG={r['rhoTG']:.4f}")
        out.append(dict(problem=name,omega=om,m=m,k=k,rate=rate,opt=opt,cond=cond,rows=rows))
json.dump(out,open('flow3.json','w'))
