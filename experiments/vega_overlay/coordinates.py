"""Smile coordinate sensitivities, with no change to the valuation conventions."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import ndtr


def smile_weights(strikes, iv, strike, interpolation="pchip"):
    """Differentiate the actual interpolation at a fixed strike and fixed knots."""
    strikes, iv = np.asarray(strikes), np.asarray(iv)
    if not len(strikes) or len(strikes) != len(iv) or np.any(np.diff(strikes) <= 0):
        raise ValueError("Invalid smile knots")
    weights = np.zeros(len(strikes))
    if strike <= strikes[0] or strike >= strikes[-1]:
        weights[0 if strike <= strikes[0] else -1] = 1.
        return weights
    j = np.searchsorted(strikes, strike)
    if interpolation == "linear":
        w = (strike-strikes[j-1])/(strikes[j]-strikes[j-1])
        weights[j-1:j+1] = (1-w,w)
    elif interpolation == "pchip":
        # Derivatives at the bounding knots depend on this local stencil.
        active = np.arange(max(0,j-2), min(len(strikes),j+2))
        shifts = np.eye(len(strikes))[:,active]*1e-6
        up = PchipInterpolator(strikes, iv[:,None]+shifts, axis=0)(strike)
        down = PchipInterpolator(strikes, iv[:,None]-shifts, axis=0)(strike)
        weights[active] = (up-down)/2e-6
    else:
        raise ValueError(interpolation)
    return weights


def vanilla_iv(f, k, t, p, is_call):
    """Vectorized undiscounted Black inversion (all inputs are executable calibration rows)."""
    f,k,t,p = [np.asarray(x,dtype=float) for x in (f,k,t,p)]
    if not np.all(np.isfinite([f,k,t,p])) or np.any(f<=0) or np.any(k<=0) or np.any(t<=0):
        raise ValueError("Invalid Black inputs")
    p = np.where(is_call,p,p+f-k)
    if np.any((p<np.maximum(f-k,0)-1e-10)|(p>f)):
        raise ValueError("Black IV outside price bounds")
    lo,hi = np.full(f.shape,1e-10),np.full(f.shape,5.)
    root,logs = np.sqrt(t),np.log(f/k)
    for _ in range(40):
        iv=(lo+hi)/2
        w=iv*root
        d1=logs/w+w/2
        call=f*ndtr(d1)-k*ndtr(d1-w)
        lo=np.where(call<p,iv,lo)
        hi=np.where(call<p,hi,iv)
    return (lo+hi)/2


def black_vega_delta(f,k,t,iv,is_call):
    root=np.sqrt(t)
    w=iv*root
    d1=np.log(f/k)/w+w/2
    vega=f*root*np.exp(-d1*d1/2)/np.sqrt(2*np.pi)
    return vega,ndtr(d1)-np.logical_not(is_call)


def quote_jacobian(bucket, number_of_rows, vanilla_vega):
    """Sensitivity to a row's settlement price when nodes average original row IVs."""
    return np.divide(bucket,number_of_rows*vanilla_vega,
                     out=np.zeros_like(bucket,dtype=float),where=vanilla_vega>1e-8)

