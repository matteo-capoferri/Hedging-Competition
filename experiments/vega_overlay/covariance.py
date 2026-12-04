"""Causal coverage check for a cross-contract smile shock covariance."""
import json

import numpy as np
import pandas as pd

from experiments.futures_overlay.archive import AUDIT, TrainingMarket
from .risk import calibration

OUT=AUDIT.parent/"vega_overlay"
GRIDS={"interior":(-.10,0.,.10),"with_wings":(-.25,-.10,0.,.10,.25)}


def state(market,date):
    q=calibration(market,date)
    result={}
    for c,group in q.groupby("actual_underlying_ticker"):
        by_expiry=group.groupby("expiration").strike.nunique()
        if len(by_expiry)!=1:
            continue
        expiry=by_expiry.index[0]
        curve=group.groupby("strike").iv.mean()
        forward=market.spot.at[(date,c),"settlement"]
        x=np.log(curve.index.to_numpy()/forward)
        result[c]=(expiry,x,curve.to_numpy())
    return result


def main():
    m=TrainingMarket()
    dates=m.dates
    states=[state(m,t) for t in dates]
    out={}
    for label,grid in GRIDS.items():
        changes=[]
        for i in range(1,len(dates)):
            today,yesterday=states[i],states[i-1]
            complete=set(m.contracts)<=today.keys()&yesterday.keys()
            change=[]
            if complete:
                for c in m.contracts:
                    ec,xc,vc=today[c]
                    ep,xp,vp=yesterday[c]
                    if ec!=ep or min(grid)<max(xc.min(),xp.min()) or max(grid)>min(xc.max(),xp.max()):
                        complete=False
                        break
                    change.extend(np.interp(grid,xc,vc)-np.interp(grid,xp,vp))
            if complete:
                changes.append((i,tuple(today[c][0] for c in m.contracts),change))
        report=[]
        for i,t in enumerate(dates):
            curves=states[i]
            same=tuple(curves[c][0] for c in m.contracts) if all(c in curves for c in m.contracts) else ()
            eligible=[v for j,expiry,v in changes if i-60<=j<i and expiry==same and (t-dates[j]).days<=90]
            if len(eligible)<20:
                report.append((str(t.date()),len(eligible),None,None))
                continue
            covariance=np.cov(np.asarray(eligible),rowvar=False)
            regularized=.5*covariance+.5*np.diag(np.diag(covariance))
            a=float(np.linalg.cond(covariance))
            b=float(np.linalg.cond(regularized))
            report.append((str(t.date()),len(eligible),a if np.isfinite(a) else None,b if np.isfinite(b) else None))
        selected=[x[3] for x in report if x[3] is not None]
        out[label]=dict(grid=grid,observed_consecutive_both=len(changes),
                        days_with_20_prior=len(selected),max_prior=max(x[1] for x in report),
                        median_shrunk_condition=float(np.median(selected)) if selected else None,day=report)
    (OUT/"causal_covariance_coverage.json").write_text(json.dumps(out,indent=2))
    print({k:{a:b for a,b in v.items() if a!="day"} for k,v in out.items()},flush=True)


if __name__=="__main__":
    main()

