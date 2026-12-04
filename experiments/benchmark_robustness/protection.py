"""Causal low-lot front protection under shared economic price/IV shocks."""
import numpy as np


CORRELATIONS=(-.8,0.,.8)
SETTINGS=((1,2.),(2,2.),(4,2.),(2,4.))


def economic_grid(forwards,price_shock=.02,iv_shock=.01):
    """Fixed marginal shocks, varying their joint weights without changing either marginal."""
    f=np.asarray(forwards,dtype=float)
    signs=np.array([[1,1],[1,-1],[-1,1],[-1,-1]])
    shifts=np.vstack((signs[:,0,None]*(price_shock*f),.005*f*np.array([1.,-1.]),-.005*f*np.array([1.,-1.])))
    vols=np.r_[iv_shock*signs[:,1],0.,0.]
    weights=np.array([np.r_[.8*(1+rho*signs.prod(axis=1))/4,.1,.1] for rho in CORRELATIONS])
    return shifts,vols,weights


def choose_front(residual, unit, weights, prior, bid, ask, lot, cap, multiple):
    """Choose executable target or retain the attained position when quotes disappear."""
    if not np.isfinite([bid,ask]).all() or bid<=0 or ask<bid:
        return int(prior),False,0.
    if not np.isfinite(residual).all():
        return 0,False,0.
    q=np.arange(-cap,cap+1)
    result=residual[None,:]+q[:,None]*unit
    losses=np.sqrt((result**2)@weights.T).max(axis=1)
    risk_before=losses[cap]
    saving=risk_before-losses
    spread=lot*(ask-bid)
    permitted=(q==0)|(saving>multiple*abs(q)*spread)
    loss=losses+spread*(abs(q-prior)+abs(q))/2
    loss=np.where(permitted,loss,np.inf)
    winner=np.lexsort((abs(q),loss))[0]
    return int(q[winner]),bool(q[winner]),float(saving[winner])


def expiry_delivery(lots,kind,strike,settlement):
    """Brent auto-exercise threshold of one cent, transferred at settlement."""
    sign={"Call":1,"Put":-1}[kind]
    return int(lots*sign) if sign*(settlement-strike)>=.01-1e-8 else 0

