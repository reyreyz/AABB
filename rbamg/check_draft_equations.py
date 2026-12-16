import numpy as np, scipy.linalg as sl
mp=np.linalg.matrix_power; f=lambda X: float(np.abs(X).max())
out=[]
def rep(tag,val,expect0=True): out.append((tag,val,expect0))
def problems():
    rng=np.random.default_rng(0); n,nc=10,4
    A=4*np.eye(n)+rng.standard_normal((n,n)); M=0.7*np.diag(1/np.diag(A))
    B=rng.standard_normal((n,n))+3*np.eye(n); yield "random",A,M,B[:,:nc],B[:,nc:],rng
    m=5; h=1/(m+1); eps=0.1; I=np.eye(m)
    D2=(2*np.eye(m)-np.eye(m,k=1)-np.eye(m,k=-1))/h**2; D1=(np.eye(m)-np.eye(m,k=-1))/h
    A=eps*(np.kron(I,D2)+np.kron(D2,I))+np.kron(I,D1)+0.5*np.kron(D1,I); n=m*m
    M=0.8*np.diag(1/np.diag(A)); idx=np.arange(n); C=[i for i in idx if (i//m)%2==1 and (i%m)%2==1]
    F=[i for i in idx if i not in C]; perm=np.array(F+C); # F first ordering for tests; P=[W;I] style
    E=np.eye(n); Q=E[:,F]; P0=E[:,C]; W=np.random.default_rng(1).uniform(0,.5,(len(F),len(C)))
    P=P0+Q@W; yield "conv-diff 5x5",A,M,P,Q,np.random.default_rng(2)
for name,A,M,P,Q,rng in problems():
    n=A.shape[0]; nc=P.shape[1]; I=np.eye(n); Ah=M@A; T=I-Ah
    Bi=np.linalg.inv(np.hstack([P,Q])); Pb,Qb=Bi[:nc],Bi[nc:]; k=3
    R=rng.standard_normal((nc,n)); xs=rng.standard_normal(n); b=A@xs
    x=[rng.standard_normal(n)]
    for _ in range(k): x.append(x[-1]+M@(b-A@x[-1]))                 # (1.2)
    e=[xs-xx for xx in x]; S=lambda v: Pb@v; Fi=lambda v: Qb@v
    rep(f"[{name}] (2.3) duality", f(np.block([[Pb@P,Pb@Q],[Qb@P,Qb@Q]])-np.eye(n)))
    rep(f"[{name}] (1.6) e=Te", max(f(e[l]-T@e[l-1]) for l in range(1,k+1)))
    rep(f"[{name}] (2.5)", f(Fi(e[k])-(Qb@T@P@S(e[k-1])+Qb@T@Q@Fi(e[k-1]))))
    rep(f"[{name}] (2.7)", f(Fi(e[k])-(Qb@T@P@S(e[k-1])+Qb@T@Q@Qb@T@P@S(e[k-2])+mp(Qb@T@Q,2)@Fi(e[k-2]))))
    rep(f"[{name}] (2.8)", f(Fi(e[k])-(sum(mp(Qb@T@Q,l-1)@Qb@T@P@S(e[k-l]) for l in range(1,k+1))+mp(Qb@T@Q,k)@Fi(e[0]))))
    Pl=[P,Q@Qb@T@P]
    for l in range(1,k): Pl.append(Q@(Qb@T@Q)@Qb@Pl[l])               # (2.10)
    rep(f"[{name}] (2.10)=(QQbT)^l P", max(f(Pl[l]-mp(Q@Qb@T,l)@P) for l in range(k+1)))
    rep(f"[{name}] (2.11) as printed: shape", f"{(mp(Qb@T@Q,0)@Qb@T@P).shape} vs P^(1) {Pl[1].shape}", False)
    rep(f"[{name}] (2.11) with Q", max(f(Pl[l]-Q@mp(Qb@T@Q,l-1)@Qb@T@P) for l in range(1,k+1)))
    N=Q@mp(Qb@T@Q,k)@Qb
    rep(f"[{name}] (2.12)", f(e[k]-(sum(Pl[l]@S(e[k-l]) for l in range(k+1))+N@e[0])))
    rh=M@b-Ah@x[k]
    rep(f"[{name}] Ah e=Ah T^k e0=rhat", f(Ah@e[k]-rh)+f(Ah@mp(T,k)@e[0]-rh))
    rep(f"[{name}] (2.13)", f(sum(R@Ah@Pl[l]@S(e[k-l]) for l in range(k+1))-(R@rh-R@Ah@N@e[0])))
    rep(f"[{name}] (2.15)", max(f(S(e[k-l])-(S(e[k])-Pb@(mp(T,k)-mp(T,k-l))@e[0])) for l in range(k+1)))
    Pt=lambda t: sum(Pl[:t+1]); Tr=lambda r: mp(T,k)+sum((Pl[l]@Pb@(mp(T,k)-mp(T,k-l)) for l in range(r+1)),0*I)
    rep(f"[{name}] (2.16)", f(R@Ah@Pt(k)@S(e[k])-R@Ah@(Tr(k)-N)@e[0]))
    rep(f"[{name}] (2.18)", f(e[k]-(Pt(k)@S(e[k])-(Tr(k)-mp(T,k)-N)@e[0])))
    es=rng.standard_normal(nc)  # arbitrary approximation eps_sigma
    eps=Pt(k)@es-(Tr(k)-mp(T,k)-N)@e[0]
    rep(f"[{name}] (2.19)", f((e[k]-eps)-((Tr(k)-N)@e[0]-Pt(k)@es)))
    rep(f"[{name}] (2.19) E=0 if eps_sigma exact", f((Tr(k)-N)@e[0]-Pt(k)@S(e[k])))
    # Section 3
    Eg=lambda ef,ec,rf,rc,RR=R: Tr(rf)-Pt(ef)@np.linalg.solve(RR@Ah@Pt(ec),RR@Ah@Tr(rc))
    for ef,ec,rf,rc in [(1,2,0,3),(3,0,2,1)]:
        es_=np.linalg.solve(R@Ah@Pt(ec),R@Ah@Tr(rc)@e[0])                               # (3.2)
        rep(f"[{name}] (3.3)->(3.4) {ef,ec,rf,rc}", f((Tr(rf)@e[0]-Pt(ef)@es_)-Eg(ef,ec,rf,rc)@e[0]))
    rep(f"[{name}] (3.5) rho_f=rho_c, eta_f!=eta_c", f(Eg(1,2,2,2)-(I-Pt(1)@np.linalg.solve(R@Ah@Pt(2),R@Ah))@Tr(2)))
    rep(f"[{name}] (3.8)", f(Eg(0,0,0,0)-(I-P@np.linalg.solve(R@Ah@P,R@Ah))@mp(T,k)))
    Rh=R@M; rep(f"[{name}] (3.8) Rhat=RM form", f((I-P@np.linalg.solve(Rh@A@P,Rh@A))-(I-P@np.linalg.solve(R@Ah@P,R@Ah))))
    rep(f"[{name}] (3.10)", f(Eg(k,k,k,k)-(I-Pt(k)@np.linalg.solve(R@Ah@Pt(k),R@Ah))@Tr(k)))
    rep(f"[{name}] (3.11)", f(mp(T,k)-(sum(Pl[l]@Pb@mp(T,k-l) for l in range(k+1))+N)))
    rep(f"[{name}] Tk^(k)=PkPbT^k+N (used in 3.12)", f(Tr(k)-(Pt(k)@Pb@mp(T,k)+N)))
    rep(f"[{name}] (3.13)", f(Eg(k,k,k,k)-(I-Pt(k)@np.linalg.solve(R@Ah@Pt(k),R@Ah))@N))
    rep(f"[{name}] (3.15)", f(Eg(2,1,0,0)-(I-Pt(2)@np.linalg.solve(R@Ah@Pt(1),R@Ah))@mp(T,k)))
    # Algorithm 1
    for ef,ec,rf,rc in [(k,k,k,k),(1,2,2,1),(0,0,0,0)]:
        y=[x[k].copy()]
        for l in range(1,max(rf,rc)+1): y.append(y[-1]+Pl[l]@Pb@(x[k]-x[k-l]))
        rr=M@b-Ah@y[rc]; c=Pt(ef)@np.linalg.solve(R@Ah@Pt(ec),R@rr)
        ex=Eg(ef,ec,rf,rc)@e[0]
        rep(f"[{name}] Alg1 line11 '-' {ef,ec,rf,rc}", f((xs-(y[rf]-c))-ex))
        rep(f"[{name}] Alg1 line11 '+' {ef,ec,rf,rc}", f((xs-(y[rf]+c))-ex))
    rep(f"[{name}] (3.6) as printed (= +(xk-xk-l)_sigma)", f((S(e[k])-S(e[k-1]))-(Pb@x[k]-Pb@x[k-1])),False)
    rep(f"[{name}] (3.6) with minus", f((S(e[k])-S(e[k-1]))+(Pb@x[k]-Pb@x[k-1])))
    # Semi-Markovian
    U,s,Vt=np.linalg.svd((Ah@Q).T); Rs=Vt[n-nc:]
    rep(f"[{name}] (3.16) RAhP_eta=RAhP", f(Rs@Ah@Pt(2)-Rs@Ah@P))
    rep(f"[{name}] (3.16) last '= T Ah P0'", f(Rs@Ah@P-T@Ah@P) if False else "dimension n x nc != nc x nc", False)
    rep(f"[{name}] line346 T_rho=T^k as printed", f(Tr(2)-mp(T,k)),False)
    rep(f"[{name}] line346 R Ah T_rho=R Ah T^k", f(Rs@Ah@(Tr(2)-mp(T,k))))
    rep(f"[{name}] (3.17)", f(Eg(2,1,2,3,Rs)-(Tr(2)-Pt(2)@np.linalg.solve(Rs@Ah@P,Rs@Ah@mp(T,k)))))
    rep(f"[{name}] (3.18)", f(Eg(k,1,k,2,Rs)-(Pt(k)@Pb@mp(T,k)+N-Pt(k)@np.linalg.solve(Rs@Ah@P,Rs@Ah@mp(T,k)))))
    rep(f"[{name}] line354 Pbar Ah Q=0 (claimed)", f(Pb@Ah@Q),False)
    rep(f"[{name}] (RAhP)^-1 RAh = Pbar", f(np.linalg.solve(Rs@Ah@P,Rs@Ah)-Pb))
    rep(f"[{name}] (3.19)", f(Eg(k,0,k,1,Rs)-N))
    # Section 4
    Pn=P+Q@sum(mp(Qb@T@Q,l-1)@Qb@T@P for l in range(1,k+1))                       # (4.2)
    Qc=Q@Qb
    rep(f"[{name}] (4.2) = sum_l (QcT)^l P (upper limit eta)", f(Pn-sum(mp(Qc@T,l)@P for l in range(k+1))))
    rep(f"[{name}] Pbar(P(t+1)-P(t))=0", f(Pb@(Pn-P)))
    rep(f"[{name}] [P(t+1) Q(0)] dual: Qc(t)=I-P(t+1)Pbar(0)", f(Q@np.linalg.inv(np.hstack([Pn,Q]))[nc:]-(I-Pn@Pb)))
    rep(f"[{name}] (4.4) P'=P_k", f(Pt(k)-(P+Q@sum(mp(Qb@T@Q,l) for l in range(k))@Qb@T@P)))
    rep(f"[{name}] A_sigma=sum A^(l)=R Ah P'", f(sum(R@Ah@Pl[l] for l in range(k+1))-R@Ah@Pt(k)))
    # k->inf flow
    rhoCR=max(abs(np.linalg.eigvals(Qb@T@Q)))
    Pinf=P+Q@sum(mp(Qb@T@Q,l) for l in range(400))@Qb@T@P
    Pi=I-Q@np.linalg.solve(Qb@Ah@Q,Qb@Ah)
    rep(f"[{name}] k->inf flow = Pi_Ah P (rho_CR={rhoCR:.2f})", f(Pinf-Pi@P))
    rep(f"[{name}] Pi_Ah projection; range=ker(Qbar Ah)", f(Pi@Pi-Pi)+f(Qb@Ah@Pi))
    rep(f"[{name}] range Pi vs Ah-orth compl of Q: Q^H Ah Pi", f(Q.T@Ah@Pi),False)
    # 4.3 fixed point: iterate flow with eta=k
    lam_,VR_=np.linalg.eig(T); o_=np.argsort(-abs(lam_)); VR_=VR_[:,o_]
    Pf=VR_[:,:nc]; Bi2=np.linalg.inv(np.hstack([Pf,Q])); Qbf=Bi2[nc:]
    rep(f"[{name}] (4.3) invariant P: Qbar T P=0", f(Qbf@T@Pf))
    rep(f"[{name}] invariant P is fixed point of (4.2)", f(Q@sum(np.linalg.matrix_power(Qbf@T@Q,l-1)@Qbf@T@Pf for l in range(1,k+1))))
    rep(f"[{name}] Qbar T = (QbarTQ)Qbar (left inv.)", f(Qbf@T-(Qbf@T@Q)@Qbf))
    # (4.5)-(4.7) C/F block form, C first
    if name.startswith("conv"):
        perm=np.r_[np.where(np.abs(P).sum(1)==0)[0],[]].astype(int)
    Cidx=np.arange(nc); Fidx=np.arange(nc,n)
    E=np.eye(n); P0=E[:,Cidx]; Q0=E[:,Fidx]
    Tff=T[np.ix_(Fidx,Fidx)]; Tfc=T[np.ix_(Fidx,Cidx)]; Aff=Ah[np.ix_(Fidx,Fidx)]; Afc=Ah[np.ix_(Fidx,Cidx)]; Acf=Ah[np.ix_(Cidx,Fidx)]
    Wk=sum(mp(Tff,l)@Tfc for l in range(k)); P1=P0+Q0@Wk
    Pkb=P0+Q0@sum(mp(Q0.T@T@Q0,l) for l in range(k))@Q0.T@T@P0
    rep(f"[{name}] (4.6) P1=[I;W] equals P' from (4.4)", f(P1-Pkb))
    rep(f"[{name}] (4.6) W=-sum (I-Aff)^l Afc", f(Wk+sum(mp(np.eye(n-nc)-Aff,l)@Afc for l in range(k))))
    rf=max(abs(np.linalg.eigvals(Tff)))
    if rf<1: rep(f"[{name}] W_ideal=-Aff^-1 Afc (rho(Tff)={rf:.2f})", f(sum(mp(Tff,l)@Tfc for l in range(2000))+np.linalg.solve(Aff,Afc)))
    Q1b=np.hstack([-Wk,np.eye(n-nc)])
    rep(f"[{name}] (4.7) Qbar1 dual to [P1 Q0]", f(np.vstack([np.hstack([np.eye(nc),np.zeros((nc,n-nc))]),Q1b])@np.hstack([P1,Q0])-I))
    Rid=np.hstack([np.eye(nc),-Acf@np.linalg.inv(Aff)])
    rep(f"[{name}] ideal R: R Ah Q0=0", f(Rid@Ah@Q0))
    Mut=np.triu(M) if False else None
    # Rhat claim with block-upper-triangular M
    Mb=M.copy(); Mb[np.ix_(Fidx,Cidx)]=0.3*rng.standard_normal((n-nc,nc))*0; Mb[np.ix_(Cidx,Fidx)]=0.05*rng.standard_normal((nc,n-nc))
    Ahb=Mb@A; Aff_b=Ahb[np.ix_(Fidx,Fidx)]; Afc_b=Ahb[np.ix_(Fidx,Cidx)]; Acf_b=Ahb[np.ix_(Cidx,Fidx)]
    rep(f"[{name}] M block-upper: -Ahff^-1 Ahfc = -Aff^-1 Afc", f(np.linalg.solve(Aff_b,Afc_b)-np.linalg.solve(A[np.ix_(Fidx,Fidx)],A[np.ix_(Fidx,Cidx)])))
    Rb=np.hstack([np.eye(nc),-Acf_b@np.linalg.inv(Aff_b)])@Mb; Rstd=np.hstack([np.eye(nc),-A[np.ix_(Cidx,Fidx)]@np.linalg.inv(A[np.ix_(Fidx,Fidx)])])
    rep(f"[{name}] Rhat=RM = (left factor) x [I -Acf Aff^-1]", f(Rb-Rb[:,:nc]@Rstd))
    Pt_=(I-Q@np.linalg.solve(Qb@Ah@Q,Qb@Ah))@P; Rt_=R@(I-Ah@Q@np.linalg.solve(Qb@Ah@Q,Qb))
    rep(f"[{name}] line424 Qbar Ah Ptilde=0, Rtilde Ah Q=0", f(Qb@Ah@Pt_)+f(Rt_@Ah@Q))
    # Optimal
    lam,VR=np.linalg.eig(T); o=np.argsort(-abs(lam)); lam,VR=lam[o],VR[:,o]; VL=np.linalg.inv(VR)
    Zc=rng.standard_normal((nc,nc))+3*np.eye(nc); Zf=rng.standard_normal((n-nc,n-nc))+3*np.eye(n-nc)
    Pinf=VR[:,:nc]@Zc; Pinfb=np.linalg.solve(Zc,VL[:nc]); Qinf=VR[:,nc:]@np.linalg.inv(Zf); Qinfb=Zf@VL[nc:]
    rep(f"[{name}] (4.8) biorthogonality", f(VL@VR-I))
    rep(f"[{name}] P/Q_inf duality (2.3)", f(np.vstack([Pinfb,Qinfb])@np.hstack([Pinf,Qinf])-I))
    rep(f"[{name}] Qinf^dag Ah Pinf=0", f(Qinfb@Ah@Pinf))
    Rinf=(rng.standard_normal((nc,nc))+3*np.eye(nc))@VL[:nc]
    rep(f"[{name}] R_inf Ah Q_inf=0", f(Rinf@Ah@Qinf))
    Bp=np.linalg.inv(np.hstack([Pinf,Qinf])); 
    def Einf():
        Pb_,Qb_=Bp[:nc],Bp[nc:]; Pls=[Pinf]+[Qinf@mp(Qb_@T@Qinf,l-1)@Qb_@T@Pinf for l in range(1,k+1)]
        Pk=sum(Pls); Trk=mp(T,k)+sum(Pls[l]@Pb_@(mp(T,k)-mp(T,k-l)) for l in range(1,k+1))
        return Trk-Pk@np.linalg.solve(Rinf@Ah@Pk,Rinf@Ah@Trk)
    rep(f"[{name}] e_TG = V_R^nf Lam_f^k V_L^nf", f(Einf()-VR[:,nc:]@np.diag(lam[nc:]**k)@VL[nc:]))
for t,v,z in out:
    s=f"{v:.1e}" if isinstance(v,float) else v
    flag="" if not z else ("  OK" if isinstance(v,float) and v<1e-8 else "  <-- FAIL")
    if not z: flag="  (printed form; nonzero => printed claim false)"
    print(f"{t:62s} {s}{flag}")
