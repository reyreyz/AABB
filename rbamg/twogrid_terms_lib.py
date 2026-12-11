"""Dense forward line-block GS on A_Q (shared by twogrid_terms*.py)."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
import twogrid_blk as TB
from emap_q import block_parts


def Mdense(AQ, theta=0.5, cap=128):
    """forward line-block GS on AQ as a dense matrix (same blocks as the flowed method)"""
    AQ = sp.csr_matrix(AQ); lab = TB.strong_labels(AQ, theta, cap); perm = np.argsort(lab, kind='stable')
    _, LB, _ = block_parts(AQ[perm][:, perm], lab[perm]); ll = spla.splu(sp.csc_matrix(LB), permc_spec='NATURAL')
    I = np.eye(AQ.shape[0]); Mp = ll.solve(I); M = np.empty_like(I); M[np.ix_(perm, perm)] = Mp; return M
