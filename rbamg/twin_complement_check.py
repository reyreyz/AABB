import sys; sys.path.insert(0,'/home/user/AABB/rbamg')
import numpy as np, scipy.sparse as sp, twogrid as TG, emap_problems as PP
probs = {(f.split()[0], n): (g, kw) for f, P in PP.FAMILIES.items() for n, g, kw in P}
rho = lambda E: max(abs(np.linalg.eigvals(E)))
for key in [('F1','eps1e+00 th0.00'),('F1','eps1e-02 th0.39'),('F3','recirc eps1e-04'),('F5','eps1e-06')]:
    g,kw=probs[key]; A=sp.csr_matrix(g(20,**kw)); Ad=A.toarray(); n=len(Ad); I=np.eye(n)
    for meth in ('RS','SA'):
        ml=TG.ml_E(A,meth); Q,P0,R0,_=TG.complement(A,meth,ml,'cf' if meth=='RS' else 'r0'); Q,P0,R0=Q.toarray(),P0.toarray(),R0.toarray()
        S=Q.T@Ad@Q; Pt=P0-Q@np.linalg.solve(S,Q.T@Ad@P0); Rt=R0-np.linalg.solve(S.T,Q.T@Ad.T@R0.T).T@Q.T
        Cc=I-Pt@np.linalg.solve(Rt@Ad@Pt,Rt@Ad); Qbar=np.linalg.pinv(np.hstack([Pt,Q]))[Pt.shape[1]:]
        Mff_f=np.linalg.inv(np.tril(S)); Mff_b=np.linalg.inv(np.triu(S)); nf=len(S); If=np.eye(nf)
        TFf=I-Q@Mff_f@Q.T@Ad; TFb=I-Q@Mff_b@Q.T@Ad
        E=TFb@TFb@Cc@TFf@TFf; Kf=If-Mff_f@S; Kb=If-Mff_b@S
        mem=np.abs(Qbar@(I-TFf)@Pt).max()                      # interpolation memory  Qbar A^ P~
        fix=np.abs(TFf@Pt-Pt).max()                             # T_F P~ = P~
        # SPD: A-orthogonality of range P~ and range Q, and Galerkin coarse correction = A-orth projector
        aorth=np.abs(Pt.T@Ad@Q).max()
        print(key,meth,'rho(E)=%.4f  rho(Kb^2 Kf^2)=%.4f  |E-Q Kb^2Kf^2 Qbar|=%.0e  |T_F P~-P~|=%.0e  |Qbar A^ P~|=%.0e  |P~^T A Q|=%.0e'%(
            rho(E),rho(Kb@Kb@Kf@Kf),np.abs(E-Q@Kb@Kb@Kf@Kf@Qbar).max(),fix,mem,aorth))
