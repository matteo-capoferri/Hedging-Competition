"""Separate causal sensitivity experiment on the second future, keeping front zero."""
import json
from dataclasses import replace

import numpy as np
import pandas as pd

from .archive import TrainingMarket
from .market_risk import CONVENTIONS, blended_second_targets
from .run import OUT, AUDIT, bootstrap, compare, held, ledger, scores, splits


def main():
    m = TrainingMarket()
    book = pd.read_csv(AUDIT/"c23884c_18_2"/"replay.csv", index_col="date", parse_dates=True)
    book["collar_value_usd"] = book.collar_value_per_barrel*m.barrels
    raw = m.spot[["bid","ask","settlement"]].unstack().reindex(book.index)
    fut = np.stack([raw[k].reindex(columns=m.contracts).to_numpy() for k in ("bid","ask","settlement")], axis=1)
    growth = m.kw["sofr"].cash_growth.to_numpy()
    risk = pd.read_csv(OUT/"daily_delta.csv", index_col="date", parse_dates=True)
    q = book[["position_april","position_may"]].to_numpy(dtype=int, copy=True)
    q[:,0] = 0
    base = ledger(book,q,fut,growth,m.lot)
    results, daily, scen = {}, {}, []
    for conv in CONVENTIONS[:2]:
        for alpha in (.5, 1.):
            key = f"{conv}_{alpha:.2f}"
            v = blended_second_targets(q, risk[f"{conv}_net_second"].to_numpy(), alpha, m.lot)
            r = ledger(book,v,fut,growth,m.lot)
            e,b = r.hedged_pnl,base.hedged_pnl
            x = dict(scores=scores(e), paired=compare(b,e), bootstrap=bootstrap(b,e),
                     quarter=splits(b,e,book.index.to_period("Q")),
                     maturity=splits(b,e,risk.maturity_bucket), call_moneyness=splits(b,e,risk.call_bucket),
                     walk_forward={str(d.date()):compare(b.iloc[i:i+45],e.iloc[i:i+45])
                                   for i,d in enumerate(book.index) if i>=60 and (i-60)%45==0},
                     peak=int(r.second.abs().max()), turnover=int(r.turnover_second.sum()),
                     delta_post_rms=float(np.mean((risk[f"{conv}_net_second"]+r.second*m.lot)**2)**.5),
                     total_execution=-float(book.option_execution_pnl.sum()+r.futures_execution.sum()),
                     accounting_error=float(r.accounting_error.abs().max()), quote_stress={})
            for label, widen, missing in (("wide2x",2.,0),("wide3x",3.,0),("one_in_five",1.,5),("combined",2.,5)):
                s = ledger(book,v,fut,growth,m.lot,widen,missing)
                ref = ledger(book,q,fut,growth,m.lot,widen,missing)
                x["quote_stress"][label] = dict(paired=compare(ref.hedged_pnl,s.hedged_pnl),
                                               blocked=int(s.blocked.gt(0).sum()))
            parts = pd.read_csv(OUT/"attribution_sticky_moneyness_0.00.csv", index_col="date", parse_dates=True)
            second_change = (r.second-base.second).shift(fill_value=0).to_numpy()*m.lot
            change = np.diff(fut[:,2,:], axis=0, prepend=fut[:1,2,:])
            parts["curve_level"] += second_change*change.mean(axis=1)
            parts["calendar_spread"] -= .5*second_change*(change[:,0]-change[:,1])
            parts["funding"] = r.funding
            parts["futures_execution"] = r.futures_execution
            np.testing.assert_allclose(parts.sum(axis=1),e,rtol=0.,atol=1e-6)
            moments = parts.T@parts/len(parts)
            x["attribution"] = moments.sum(axis=1).to_dict()
            if key == "sticky_moneyness_0.50":
                parts.to_csv(OUT/"attribution_second_sm_half.csv")
                moments.to_csv(OUT/"second_moments_second_sm_half.csv")
            results[key] = x
            daily[key] = e
    for i in (0,25,50,75,100,125,150,175,200,225,250,275):
        day = book.index[i]
        p = m.portfolio(m.collar(day),held(book.iloc[i]))
        strip = replace(p,options=())
        tests = (("up",(10,10),{},p),("down",(-10,-10),{},p),
                 ("spread_widen",(5,-5),{},p),("spread_narrow",(-5,5),{},p),
                 ("selloff_combined",(-10,-8),dict(level=.05,skew=-.03,rho=-.15),p),
                 ("selloff_extended_90",(-10,-8),dict(level=.05,skew=-.03,rho=-.15,days=90),p),
                 ("selloff_extended_180",(-10,-8),dict(level=.05,skew=-.03,rho=-.15,days=180),p),
                 ("options_absent",(-5,-5),{},strip))
        bump = np.array([0.,p.forwards[1]*.0001])
        for name,shock,params,port in tests:
            move = np.array(shock)
            days = params.get("days",0)
            for conv in CONVENTIONS[:2]:
                d = (port.values(bump,conv,days=days).sum()-port.values(-bump,conv,days=days).sum())/(2*bump[1])
                for mark in CONVENTIONS[:2]:
                    pnl = port.values(move,mark,**params).sum()-port.values(np.zeros(2),mark,days=days).sum()
                    pnl0 = pnl+q[i,1]*m.lot*move[1]
                    for alpha in (.5, 1.):
                        cum = round((1-alpha)*q[i,1]-alpha*d/m.lot)
                        pnl1 = pnl+cum*m.lot*move[1]
                        scen.append(dict(date=day,scenario=name,hedge=conv,valuation=mark,alpha=alpha,
                                         benchmark=pnl0,second_only=pnl1,lots=cum,baseline_lots=q[i,1]))
    daily["benchmark"] = base.hedged_pnl
    pd.DataFrame(daily).to_csv(OUT/"second_only_pnl.csv")
    pd.DataFrame(scen).to_csv(OUT/"second_only_stress.csv",index=False)
    (OUT/"second_only_diagnostic.json").write_text(json.dumps(results,indent=2,allow_nan=False),encoding="utf-8")
    print("Completed second-future consistency experiment",flush=True)


if __name__=="__main__":
    main()


