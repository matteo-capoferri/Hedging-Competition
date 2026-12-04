"""Independent shock-scale diagnostics for a fixed conditional front policy."""
import pandas as pd

from experiments.futures_overlay.archive import TrainingMarket
from experiments.incremental_hedging.interpolation import frozen_inputs
from .protection import CORRELATIONS, choose_front
from .run import portfolio_inputs, scenario_return
from .submission import OUT


def main():
    m=TrainingMarket()
    book,base,fut,*_=frozen_inputs(m)
    result=[]
    for i in (0,25,50,75,100,125,150,175,200,225,250,275):
        day=book.index[i]
        s,o,bad=portfolio_inputs(m,day,book.iloc[i])
        if bad:
            continue
        bid,ask,mark=fut[i,:,0]
        for extra in (0,180):
            p,x,weight=scenario_return(s,o,base.second.iloc[i],m.lot,extension=extra)
            q,*_=choose_front(p,x,weight,0,bid,ask,m.lot,2,2.)
            for label,move,iv in (("normal",.02,.01),("wider_match",.03,.03),("higher_iv",.02,.03)):
                actual,unit,weight=scenario_return(s,o,base.second.iloc[i],m.lot,extension=extra,price_shock=move,iv_shock=iv)
                cost=q*m.lot*(mark-(ask if q>0 else bid)) if q else 0.
                for rho,p_rho in zip(CORRELATIONS,weight):
                    result.append((day,extra,label,rho,q,p_rho@(actual**2),p_rho@((actual+q*unit+cost)**2)))
    out=pd.DataFrame(result,columns=["date","extension","shock","correlation","front","baseline_mse","policy_mse"])
    out.to_csv(OUT/"synthetic_shock_scale.csv",index=False)
    print(out.groupby(["extension","shock","correlation"])[["baseline_mse","policy_mse"]].mean().round().to_string(),flush=True)


if __name__=="__main__":
    main()

