"""The twin map E -> E': P -> P~ (ideal), T -> T_F with F-block K = Q^T T Q.  Checks, for full GS ordered F first:
   Q^T T Q = I - M_ff A_ff = K  (plain restriction: exactly the complement sweep)
   Qbar T Q = (I + W M_cc A_cf) K  (oblique dual of [P~ Q], as in the non-Markovian expansion)"""
import numpy as np, scipy.sparse as sp, twogrid as TG, emap_problems as PP
probs = {(f.split()[0], n): (g, kw) for f, P in PP.FAMILIES.items() for n, g, kw in P}
for key in [('F1','eps1e+00 th0.00'),('F1','eps1e-02 th0.39'),('F3','recirc eps1e-04'),('F5','eps1e-06')]:
    g,kw=probs[key]; A=sp.csr_matrix(g(20,**kw)); Ad=A.toarray(); n=len(Ad); I=np.eye(n)
    ml=TG.ml_E(A,'RS'); Q,P0,_,_=TG.complement(A,'RS',ml,'cf'); Q,P0=Q.toarray(),P0.toarray()
    S=Q.T@Ad@Q; Pt=P0-Q@np.linalg.solve(S,Q.T@Ad@P0); Qbar=np.linalg.pinv(np.hstack([Pt,Q]))[Pt.shape[1]:]
    Fi=np.flatnonzero(Q.sum(1)>0); Ci=np.flatnonzero(P0.sum(1)>0); p=np.r_[Fi,Ci]
    Ap=Ad[np.ix_(p,p)]; Tp=np.eye(n)-np.linalg.solve(np.tril(Ap),Ap); T=np.empty_like(Tp); T[np.ix_(p,p)]=Tp   # full GS, F first
    K=np.eye(len(Fi))-np.linalg.solve(np.tril(S),S)
    print(key,'|Q^T T Q - K| = %.0e   |Qbar T Q - K| = %.2f'%(np.abs(Q.T@T@Q-K).max(),np.abs(Qbar@T@Q-K).max()))
