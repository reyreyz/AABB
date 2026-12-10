import sys; sys.path.insert(0,'/home/user/AABB/rbamg')
import numpy as np, scipy.sparse as sp, twogrid as TG, emap_problems as PP
probs = {(f.split()[0], n): (g, kw) for f, P in PP.FAMILIES.items() for n, g, kw in P}
rho = lambda E: max(abs(np.linalg.eigvals(E))); rng=np.random.default_rng(1)
for key in [('F1','eps1e+00 th0.00'),('F1','eps1e-02 th0.39'),('F3','recirc eps1e-04'),('F5','eps1e-06')]:
    g,kw=probs[key]; A=sp.csr_matrix(g(20,**kw)); Ad=A.toarray(); n=len(Ad); I=np.eye(n)
    ml=TG.ml_E(A,'RS'); Q,P0,R0,_=TG.complement(A,'RS',ml,'cf'); Q,P0=Q.toarray(),P0.toarray()
    S=Q.T@Ad@Q; Pt=P0-Q@np.linalg.solve(S,Q.T@Ad@P0); Qbar=np.linalg.pinv(np.hstack([Pt,Q]))[Pt.shape[1]:]
    Fi=np.flatnonzero(Q.sum(1)>0); Ci=np.flatnonzero(P0.sum(1)>0); Qc=P0                 # Qc: unit vectors at C (= injection^T)
    W=Pt[Fi]; assert np.allclose(Qc, Pt - Q@W)                                          # e_c = P~ - Q W
    Mff=np.linalg.inv(np.tril(S)); Mcc=np.linalg.inv(np.tril(Ad[np.ix_(Ci,Ci)])); K=np.eye(len(Fi))-Mff@S
    TF=I-Q@Mff@Q.T@Ad
    TC=I-Qc@Mcc@Qc.T@Ad                     # pointwise C-sweep (C-half of F-first full GS)
    TCi=I-Pt@Mcc@Qc.T@Ad                    # same C-sweep, correction interpolated by P~
    X=rng.standard_normal((Pt.shape[1],n))*0.1; TX=TF-Pt@X@Ad                           # any coarse-valued add-on
    d=lambda T: np.abs(Qbar@T@Q-K).max()
    SC=np.eye(len(Fi))+W@Mcc@Ad[np.ix_(Ci,Fi)]
    print(key,'|proj(TCi TF)-K|=%.0e  |proj(TF-P~XA)-K|=%.0e  |proj(TC TF)-SC K|=%.0e  rho K=%.4f  rho SC K=%.4f'%(
        d(TCi@TF),d(TX),np.abs(Qbar@TC@TF@Q-SC@K).max(),rho(K),rho(SC@K)))
