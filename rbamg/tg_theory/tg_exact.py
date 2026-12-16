"""Exact two-grid study of Algorithm 1 (no dropping, no filtering).
P0 = injection [I;0], Q = [0;I], Pbar = [I 0], Qbar = [0 I], R = injection, weighted Jacobi, k sweeps.
E(eta_f,eta_c,rho_f,rho_c) = T_rho_f - P_eta_f (R Ah P_eta_c)^{-1} R Ah T_rho_c       (3.4)
"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, sys, json
def lap1(m): return sp.diags([-1,2,-1],[-1,0,1],(m,m))
def d1up(m): return sp.diags([-1,1],[-1,0],(m,m))
def problem(name,m):
    h=1/(m+1); I=sp.identity(m); x=np.arange(1,m+1)*h; X,Y=np.meshgrid(x,x,indexing='ij')
    L=(sp.kron(lap1(m),I)+sp.kron(I,lap1(m)))/h**2
    if name=='poisson': return L.tocsr()
    if name=='aniso': return ((1e-2*sp.kron(lap1(m),I)+sp.kron(I,lap1(m)))/h**2).tocsr()
    eps=1e-2
    if name=='wind': bx,by=np.cos(np.pi/6)*np.ones_like(X),np.sin(np.pi/6)*np.ones_like(X)
    if name=='swirl': u,v=2*X-1,2*Y-1; bx,by=2*v*(1-u**2),-2*u*(1-v**2)
    bx,by=bx.ravel(),by.ravel()
    Dxm=sp.kron(d1up(m),I)/h; Dxp=-sp.kron(d1up(m).T,I)/h; Dym=sp.kron(I,d1up(m))/h; Dyp=-sp.kron(I,d1up(m).T)/h
    C=sp.diags(np.maximum(bx,0))@Dxm+sp.diags(np.minimum(bx,0))@Dxp+sp.diags(np.maximum(by,0))@Dym+sp.diags(np.minimum(by,0))@Dyp
    return (eps*L+C).tocsr()
class TG:
    def __init__(s,A,m,k=3,omega=0.8,split='full',rkind='inj'):
        n=m*m; idx=np.arange(n).reshape(m,m); Cmask=np.zeros((m,m),bool)
        if split=='full': Cmask[1::2,1::2]=True
        else: I_,J_=np.meshgrid(range(m),range(m),indexing='ij'); Cmask=((I_+J_)%2==0)
        s.C=idx[Cmask]; s.F=idx[~Cmask]; nc=len(s.C); s.n,s.nc,s.k=n,nc,k
        E=sp.identity(n,format='csr'); s.P0=E[:,s.C]; s.Q=E[:,s.F]; s.Pb=s.P0.T.tocsr(); s.Qb=s.Q.T.tocsr()
        s.A=A; s.Ah=(sp.diags(omega/A.diagonal())@A).tocsr(); s.T=(E-s.Ah).tocsr(); s.R=s.Pb
        if rkind=='ideal':   # R A^ Q = 0 ; needs A^_ff diagonal (red-black)
            Aff=(s.Qb@s.Ah@s.Q).tocsr(); Acf=(s.Pb@s.Ah@s.Q).tocsr()
            assert Aff.nnz==Aff.shape[0]
            s.R=(s.Pb-Acf@sp.diags(1/Aff.diagonal())@s.Qb).tocsr()
        Tff=(s.Qb@s.T@s.Q).tocsr(); Tfc=(s.Qb@s.T@s.P0).tocsr()
        s.Pl=[s.P0]; W=Tfc
        for l in range(1,k+1): s.Pl.append((s.Q@W).tocsr()); W=(Tff@W).tocsr()   # P^(l)=Q Tff^{l-1} Tfc
        s.Tff=Tff
    def Peta(s,eta): return sum(s.Pl[:eta+1]).tocsr()
    def Trho(s,rho,v):
        Tv=[v]
        for _ in range(s.k): Tv.append(s.T@Tv[-1])
        out=Tv[s.k].copy()
        for l in range(1,rho+1): out+=s.Pl[l]@(s.Pb@(Tv[s.k]-Tv[s.k-l]))
        return out
    def Eop(s,ef,ec,rf,rc):
        Pf=s.Peta(ef); Ac=(s.R@s.Ah@s.Peta(ec)).tocsc(); lu=sla.splu(Ac)
        def mv(v):
            v=np.asarray(v).ravel()
            return s.Trho(rf,v)-Pf@lu.solve(s.R@(s.Ah@s.Trho(rc,v)))
        return mv
    def specrad(s,cfg):
        mv=s.Eop(*cfg)
        if s.n<=1100:
            E=np.column_stack([mv(e) for e in np.eye(s.n)]); return float(max(abs(np.linalg.eigvals(E))))
        op=sla.LinearOperator((s.n,s.n),matvec=mv,dtype=float)
        ev=sla.eigs(op,k=6,which='LM',return_eigenvectors=False,tol=1e-8,maxiter=50000,ncv=60)
        return float(max(abs(ev)))
    def alg1(s,b,x0,ef,ec,rf,rc):            # Algorithm 1, line 11 with '+'
        M=sp.diags(0.8/s.A.diagonal()); x=[x0]
        for _ in range(s.k): x.append(s.T@x[-1]+M@b)
        y=[x[-1]]
        for l in range(1,max(rf,rc)+1): y.append(y[-1]+s.Pl[l]@(s.Pb@(x[s.k]-x[s.k-l])))
        r=M@b-s.Ah@y[rc]
        return y[rf]+s.Peta(ef)@sla.spsolve((s.R@s.Ah@s.Peta(ec)).tocsc(),s.R@r)
if __name__=='__main__':
    # check: operator == Algorithm 1
    m=15; A=problem('swirl',m); tg=TG(A,m); rng=np.random.default_rng(0)
    xs=rng.standard_normal(m*m); b=A@xs; x0=rng.standard_normal(m*m)
    for cfg in [(0,0,0,0),(3,3,3,3),(2,1,1,3)]:
        print(cfg, np.abs((xs-tg.alg1(b,x0,*cfg))-tg.Eop(*cfg)(xs-x0)).max())
