import numpy as np
rng=np.random.default_rng(3); n,nc,k=12,4,3; mp=np.linalg.matrix_power; I=np.eye(n)
A=np.diag(4+rng.random(n))-0.6*rng.random((n,n)); A+=np.diag(np.abs(A).sum(1)-np.diag(A)+.5)
Mi=np.linalg.inv(np.tril(A)); Ah=Mi@A; T=I-Ah
G=rng.standard_normal((n,n)); P,Q=G[:,:nc],G[:,nc:]; Gi=np.linalg.inv(G); Pb,Qb=Gi[:nc],Gi[nc:]; R=rng.standard_normal((nc,n))
K=Qb@T@Q; S=Q@mp(K,k)@Qb; Tk=mp(T,k)
mem=sum(Q@mp(K,l)@Qb@T@P@Pb@(Tk-mp(T,k-l-1)) for l in range(k))
Tsig=Tk+mem                                   # the board's T_sigma
Pp=P+Q@sum(mp(K,l) for l in range(k))@Qb@T@P # P'
Pi=Pp@np.linalg.solve(R@Ah@Pp,R@Ah)
tele=Q@sum(mp(K,l)@Qb@mp(T,k+1) for l in range(k))-Q@sum(mp(K,l)@Qb@Tk for l in range(1,k+1))-Q@Qb@Tk+S
print("|T_sigma - S|            =",np.abs(Tsig-S).max())
print("|T_sigma - S - P'Pbar T^k| =",np.abs(Tsig-S-Pp@Pb@Tk).max())
print("|mem - telescoped|        =",np.abs(mem-tele).max())
print("|(I-Pi)T_sigma-(I-Pi)S|   =",np.abs((I-Pi)@Tsig-(I-Pi)@S).max())
# general T_phi != T_sigma, scheme from iterates vs E = D_phi + S - P_phi A^{-1} R Ah (D_sigma + S)
def Pm(m): return P+Q@sum((mp(K,l) for l in range(m)),np.zeros_like(K))@Qb@T@P
def Dm(m): return Q@sum((mp(K,l)@Qb@T@P@Pb@mp(T,k-l-1) for l in range(m,k)),np.zeros((n-nc,n)))
def Tm(m): return Tk+Q@sum((mp(K,l)@Qb@T@P@Pb@(Tk-mp(T,k-l-1)) for l in range(m)),np.zeros((n-nc,n)))
for tf,ts in [(0,0),(3,3),(2,1),(1,3),(3,0)]:
    A_s=R@Ah@Pm(ts); E=Dm(tf)+S-Pm(tf)@np.linalg.solve(A_s,R@Ah@(Dm(ts)+S))
    Ebox=Tm(tf)-Pm(tf)@np.linalg.solve(A_s,R@Ah@Tm(ts))
    worst=0
    for _ in range(3):  # scheme from iterates
        e0=rng.standard_normal(n); xs=rng.standard_normal(n); b=A@xs; x=[xs-e0]
        for _ in range(k): x.append(x[-1]+Mi@(b-A@x[-1]))
        rh=Mi@(b-A@x[k]); d=lambda j: Pb@(x[k]-x[j])          # eps_sig^(j) = eps_sig^(k) + d(j)
        Pl=lambda l: Q@mp(K,l-1)@Qb@T@P
        lhs=R@Ah@Pm(ts); rhs=R@rh-R@Ah@sum((Pl(l)@d(k-l) for l in range(1,ts+1)),np.zeros(n))
        es=np.linalg.solve(lhs,rhs)
        ef=sum((mp(K,l)@Qb@T@P@(es+d(k-l-1)) for l in range(tf)),np.zeros(n-nc))
        worst=max(worst,np.abs((xs-(x[k]+P@es+Q@ef))-E@e0).max())
    print(tf,ts,"|E-Ebox|=%.1e  |scheme-E|=%.1e"%(np.abs(E-Ebox).max(),worst))
