"""Exact two-grid, recirculating flow, tentative P = bilinear, R = P^T, full coarsening, Jacobi.
Pbar = injection (P[C]=I), Q = [0;I], Qbar = Q^T - W Pbar (W = P[F]); P^(l) = Q (Qbar T Q)^{l-1} Qbar T P.
E(eta_f,eta_c,rho_f,rho_c) as in (3.4)."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, json, sys
from tg_exact import TG
from swirl_scan import swirl
def bilinear(m):
    mc=(m-1)//2; p=sp.lil_matrix((m,mc))
    for j in range(mc): p[2*j+1,j]=1; p[2*j,j]=.5; p[2*j+2,j]=.5
    return sp.kron(p.tocsr(),p.tocsr()).tocsr()
class TGB(TG):
    def __init__(s,A,m,k=3,omega=0.8):
        super().__init__(A,m,k=k,omega=omega)
        P=bilinear(m); assert abs(P[s.C].toarray()-np.eye(len(s.C))).max()==0
        s.P0=P; W=P[s.F]; s.Qb=(s.Q.T-W@s.Pb).tocsr(); s.R=P.T.tocsr()
        K=(s.Qb@s.T@s.Q).tocsr(); G=(s.Qb@s.T@P).tocsr(); s.Pl=[P]; X=G
        for l in range(1,k+1): s.Pl.append((s.Q@X).tocsr()); X=(K@X).tocsr()
        s.Tff=K
def errhist(tg,cfg,cycles=40,seed=0):
    mv=tg.Eop(*cfg); e=np.random.default_rng(seed).standard_normal(tg.n); e/=np.linalg.norm(e); h=[1.0]
    for _ in range(cycles): e=mv(e); h.append(float(np.linalg.norm(e)))
    return h
if __name__=='__main__':
    eps=1e-2; k=3; out=dict(trunc={},scal=[],hist={})
    m=63; tg=TGB(swirl(m,eps),m,k=k)
    for eta in range(k+1):
        for rho in range(k+1): out['trunc'][f'{eta},{rho}']=tg.specrad((eta,eta,rho,rho)); print(eta,rho,out['trunc'][f'{eta},{rho}'],flush=True)
    for m in [15,31,63,127]:
        tg=TGB(swirl(m,eps),m,k=k)
        r=dict(m=m,markov=tg.specrad((0,0,0,0)),genmarkov=tg.specrad((k,k,0,0)),nm=tg.specrad((k,k,k,k)))
        out['scal'].append(r); print(r,flush=True)
        if m==127:
            for lab,cfg in [('markov',(0,0,0,0)),('genmarkov',(k,k,0,0)),('nm',(k,k,k,k))]: out['hist'][lab]=errhist(tg,cfg)
    json.dump(out,open('tg_bilinear.json','w'))
