"""Independent, causal vega target rules for the executable training replay."""
from itertools import combinations

import numpy as np


def scale_to_budget(target,budget):
    gross=sum(abs(x) for x in target.values())
    if gross<=budget:
        return target
    return {k:int(np.trunc(x*budget/gross)) for k,x in target.items()}


def risk_targets(rows,eligible,positions,contract,mode,lot):
    """Use only the original calibration coordinates and actual tradable rows."""
    data=rows.loc[rows.actual_underlying_ticker.eq(contract)]
    if not len(data):
        return None,0
    data=data.copy()
    if not data.bucket.abs().gt(1e-4).any():
        return {},0
    data["allowed"]=data.option_ticker.isin(eligible)&data.vega.gt(.01)
    data["spread"]=(data.option_ask-data.option_bid)*lot/2
    data["efficiency"]=data.spread/data.vega
    wanted={}
    fallback_expiries=0
    for expiry, group in data.groupby("expiration"):
        if not group.bucket.abs().gt(1e-4).any():
            continue
        tradable=group.loc[group.allowed]
        if mode!="level_skew":
            group=group.loc[group.bucket.abs().gt(1e-4)]
            tradable=tradable.loc[tradable.bucket.abs().gt(1e-4)]
        picked={}
        if mode=="market_quote":
            missing=group.loc[~group.allowed,"quote_sensitivity"].abs().sum()
            if missing>lot/2:
                return None,1
            picked={r.option_ticker:int(np.rint(-r.quote_sensitivity/lot)) for r in tradable.itertuples()}
        elif mode=="bucket":
            for k, strike in group.groupby("strike"):
                candidates=tradable.loc[tradable.strike.eq(k)].sort_values(["efficiency","option_ticker"])
                allocated=strike.vega_allocated.sum()
                if candidates.empty:
                    if abs(allocated)>lot:
                        return None,1
                    continue
                possibilities=[]
                closing=sum(abs(positions.get(r.option_ticker,0))*r.spread for r in candidates.itertuples())
                for row in candidates.itertuples():
                    size=int(np.rint(-allocated/(lot*row.vega)))
                    old=positions.get(row.option_ticker,0)
                    cost=closing+row.spread*(abs(size-old)-abs(old))
                    possibilities.append((cost, row.option_ticker, size))
                _,ticker,size=min(possibilities)
                picked[ticker]=size
        else:
            k0=np.log(group.strike/group.underlying_settlement)
            exposure=np.array([group.vega_allocated.sum(),(group.vega_allocated*k0*10).sum()])
            best=None
            for p,q in combinations(tradable.itertuples(),2):
                k=np.log(np.array([p.strike/p.underlying_settlement,q.strike/q.underlying_settlement]))*10
                vegas=np.array([p.vega,q.vega])*lot
                matrix=np.stack([vegas,vegas*k])
                conditioning=np.linalg.cond(matrix)
                if not np.isfinite(conditioning) or conditioning>30:
                    continue
                lots=np.rint(np.linalg.solve(matrix,-exposure)).astype(int)
                prior=np.array([positions.get(r.option_ticker,0) for r in (p,q)])
                cost=(abs(lots-prior)-abs(prior))@np.array([p.spread,q.spread])
                rank=(cost,conditioning,p.option_ticker,q.option_ticker)
                if best is None or rank<best[0]:
                    best=(rank,{p.option_ticker:int(lots[0]),q.option_ticker:int(lots[1])})
            if best is None:
                return None,1
            picked=best[1]
        wanted.update(picked)
    return wanted,fallback_expiries


