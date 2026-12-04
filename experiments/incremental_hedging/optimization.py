"""Small integer moves in an exact or explicitly bounded delta null space."""
from itertools import product

import numpy as np


def residual_asian_strike(strike, observed, remaining):
    if remaining <= 0:
        raise ValueError("No outstanding Asian fixing")
    return ((len(observed)+remaining)*strike-np.sum(observed))/remaining


def null_space(delta):
    matrix=np.asarray(delta,dtype=float)
    _,sig,right=np.linalg.svd(matrix,full_matrices=True)
    threshold=max(matrix.shape)*np.finfo(float).eps*max(float(sig[0]) if len(sig) else 0.,1.)
    rank=int(np.count_nonzero(sig>threshold))
    return right[rank:].T,rank


def integer_overlay(delta, vega, residual, before, baseline, halfspread, tolerance, max_lots=2):
    """Minimize one-IV-point bucket risk, change risk and incremental cost squared."""
    basis,rank=null_space(delta)
    n=len(baseline)
    start=np.linalg.norm(residual)**2
    ideal=start
    if basis.shape[1]:
        a=vega@basis
        x=np.linalg.lstsq(a,-residual,rcond=None)[0]
        ideal=float(np.linalg.norm(residual+a@x)**2)
    if not n:
        return np.zeros(0,dtype=int),rank,ideal
    grid=np.array(list(product(range(-max_lots,max_lots+1),repeat=n)),dtype=int)
    signed=np.sign(baseline)
    allowed=np.all(np.abs(grid@delta.T)<=tolerance+1e-8,axis=1)
    allowed &= np.all((baseline+grid)*signed>=0,axis=1)
    grid=grid[allowed]
    change=grid@vega.T
    next_risk=np.sum((residual+change)**2,axis=1)
    added_cost=np.maximum((np.abs(baseline+grid-before)-np.abs(baseline-before))@halfspread,0.)
    loss=next_risk+np.sum(change**2,axis=1)+added_cost**2
    # Zero trades win ties.
    best=np.lexsort((np.abs(grid).sum(axis=1),loss))[0]
    return grid[best],rank,ideal

