"""Paper's basis B = [P0 Q] (P0 = start prolongation, NOT the flowed P).  The Markovian twin of the non-Markovian scheme N with
relaxation T = I - M A is the projected sweep x <- x + Q Q# M r (CLAIMS.md, Claim 1).  Check that, for full GS on A ordered F first,
this projected sweep IS our complement sweep x <- x + Q M_ff Q^T r (M_ff = GS on Q^T A Q), and that N's limit interpolation is P~."""
import numpy as np, scipy.sparse as sp, twogrid as TG, emap_problems as PP
probs = {(f.split()[0], n): (g, kw) for f, P in PP.FAMILIES.items() for n, g, kw in P}
for key in [('F1','eps1e+00 th0.00'),('F1','eps1e-02 th0.39'),('F3','recirc eps1e-04'),('F5','eps1e-06')]:
    g,kw=probs[key]; A=sp.csr_matrix(g(20,**kw)); Ad=A.toarray(); n=len(Ad); I=np.eye(n)
    for meth in ('RS','SA'):
        ml=TG.ml_E(A,meth); Q,P0,_,_=TG.complement(A,meth,ml,'cf' if meth=='RS' else 'r0'); Q,P0=Q.toarray(),P0.toarray()
        Fi=np.argmax(Q,axis=0); Ci=np.setdiff1d(np.arange(n),Fi); p=np.r_[Fi,Ci]                    # F rows in Q's column order
        Pr=P0.copy(); Pr[Fi]=0                                                              # basis start: P0's root/C rows only (same Pbar P = I)
        Qs=np.linalg.inv(np.hstack([Pr,Q]))[Pr.shape[1]:]                                   # Q#: dual block of [Pr Q]
        Ap=Ad[np.ix_(p,p)]; Mp=np.linalg.inv(np.tril(Ap)); M=np.empty_like(Mp); M[np.ix_(p,p)]=Mp       # full GS, F first
        S=Q.T@Ad@Q; Mc=Q@np.linalg.inv(np.tril(S))@Q.T                                    # complement sweep: Q M_ff Q^T
        Mn=np.linalg.inv(np.tril(Ad))                                                     # full GS, natural order (pyamg)
        T=I-M@Ad; K=Qs@T@Q; H=Qs@T@Pr
        Pinf=Pr+Q@np.linalg.solve(np.eye(len(K))-K,H)                                      # N's interpolation as k -> inf
        Pt=P0-Q@np.linalg.solve(S,Q.T@Ad@P0)                                               # ideal P~
        print(key,meth,'|QQ#M_Ffirst - QM_ffQ^T|=%.0e  |QQ#M_natural - QM_ffQ^T|=%.2f  |P_inf - P~|=%.0e  |Q#-Q^T|=%.2f'%(
            np.abs(Q@Qs@M-Mc).max(),np.abs(Q@Qs@Mn-Mc).max(),np.abs(Pinf-Pt).max(),np.abs(Qs-Q.T).max()))
