"""Replay a small front overlay while preserving the original option book."""
import json
import warnings

import numpy as np
import pandas as pd

from experiments.futures_overlay.archive import TrainingMarket, rebalance_future
from experiments.futures_overlay.run import bootstrap, compare, held, ledger, scores, splits
from experiments.incremental_hedging.interpolation import frozen_inputs
from backtest.run_backtest_leg_hedging import run_backtest_leg_hedging
from .protection import CORRELATIONS, SETTINGS, choose_front, economic_grid, expiry_delivery
from .submission import OUT


def portfolio_inputs(m,date,row):
    s=m.collar(date)
    options=[]
    unsupported=False
    for ticker,qty in held(row):
        m.weights.clear()
        try:
            options.append((ticker,m.option(date,ticker,qty)))
        except ValueError:
            unsupported=True
    return s,options,unsupported


def scenario_return(state,options,second,lot,*,extension=0,expiry=None,price_shock=.02,iv_shock=.01):
    f,vol,weights=economic_grid(state.forwards,price_shock,iv_shock)
    base=state.value(np.zeros(2),days=extension)
    outcome=np.array([state.value(x,level=a,days=extension)-base for x,a in zip(f,vol)])
    outcome+=lot*second*f[:,1]
    for _,o in options:
        if expiry and o.weights[0] and not o.proxy:
            if expiry=="assigned":
                delivery=expiry_delivery(o.lots,o.kind,o.strike,o.forward)
                outcome+=delivery*lot*(f@o.weights)
            continue
        p=o.shocked_value(np.zeros(2),True,0.,0.,extension)
        outcome+=np.array([o.shocked_value(x,True,a,0.,extension)-p for x,a in zip(f,vol)])
    return outcome,lot*f[:,0],weights


def frozen_scenarios(inputs,book,base,lot):
    tape=[]
    for i,((date,row),(s,pos,bad)) in enumerate(zip(book.iterrows(),inputs)):
        item=dict(date=date,unsupported=bad,futures_open=int(base.second.iloc[i]))
        item["stale"]=any(pd.notna(row[k]) and row[k]!="settlement" for k in row.index if k.startswith("held_") and k.endswith("_mark_source"))
        item["unrebalanceable"]=any(row[k] in ("stale_quote","missing_closing_quote")
                                    for k in row.index if k.endswith("_status"))
        k=row.target_call_strike
        item["extreme"]=bool(np.isfinite(k) and k>0 and abs(np.log(k/s.forwards[0]))>.25)
        item["calendar_days"]=(book.index[-1]-date).days
        item.update(dict(zip(("residual","unit","weights"),
                             (scenario_return(s,pos,base.second.iloc[i],lot) if not bad
                              else (np.full(6,np.nan),np.zeros(6),economic_grid(s.forwards)[2])))))
        tape.append(item)
    return tape


def reprice_overlay(book,scenarios,fut,growth,lot,cap,multiple,widen=1.,blackout=0):
    q=book[["position_april","position_may"]].to_numpy(dtype=int,copy=True)
    attained=0
    logs=[]
    for i,s in enumerate(scenarios):
        bid,ask,mark=fut[i,:,0]
        bid=mark+widen*(bid-mark)
        ask=mark+widen*(ask-mark)
        missing=0<i<len(q)-1 and blackout and i%blackout==0
        if missing:
            bid=ask=np.nan
        if i==len(q)-1:
            target,enabled,saving=0,False,0.
        else:
            target,enabled,saving=choose_front(s["residual"],s["unit"],s["weights"],
                                              attained,bid,ask,lot,cap,multiple)
        attained,_=rebalance_future(attained,target,bid,ask,mark,lot)
        q[i,0]=target
        logs.append(dict(date=s["date"],target=target,attained=attained,trigger=enabled,
                         expected_worst_rms_reduction=saving,front_unavailable=not np.isfinite([bid,ask]).all(),
                         stale=s["stale"],unrebalanceable=s["unrebalanceable"],extreme=s["extreme"],
                         calendar_days=s["calendar_days"]))
    result=ledger(book,q,fut,growth,lot,spread=widen,blackout=blackout)
    log=pd.DataFrame(logs).set_index("date")
    np.testing.assert_array_equal(result.front,log.attained)
    return result,log


def summarise(base,result,log):
    ref,y=base.hedged_pnl,result.hedged_pnl
    vol=log.calendar_days.gt(270)
    out=scores(y)
    out.update(paired=compare(ref,y),bootstrap=bootstrap(ref,y),
               maturities=splits(ref,y,np.where(vol,"over_270","at_most_270")),
               quarters=splits(ref,y,y.index.to_period("Q")),
               stale=splits(ref,y,np.where(log.stale,"stale","fresh")),
               blocked=splits(ref,y,np.where(log.unrebalanceable,"unrebalanceable","normal")),
               moneyness=splits(ref,y,np.where(log.extreme,"extreme","closer")),
               front_gross_turnover=int(result.turnover_front.sum()),
               second_gross_turnover=int(result.turnover_second.sum()),
               peak_front=int(result.front.abs().max()),peak_second=int(result.second.abs().max()),
               front_days=int(result.front.ne(0).sum()),quotes_missing=int(log.front_unavailable.sum()),
               stuck_days=int((log.front_unavailable&log.attained.ne(0)).sum()),
               extra_cost=float(-result.futures_execution.sum()+base.futures_execution.sum()),
               max_reconciliation=float(result.accounting_error.abs().max()))
    return out


def evaluate_execution(label,book,inputs,fut,growth,lot,widen=1.,blackout=0):
    target=book[["position_april","position_may"]].to_numpy(dtype=int,copy=True)
    target[:,0]=0
    base=ledger(book,target,fut,growth,lot,spread=widen,blackout=blackout)
    tape=frozen_scenarios(inputs,book,base,lot)
    baseline=scores(base.hedged_pnl)
    baseline["costs"]=float(-base.futures_execution.sum()-book.option_execution_pnl.sum())
    ans=dict(baseline=baseline,strategies={})
    for cap,multiple in SETTINGS:
        name=f"cap{cap}_cost{multiple:.0f}"
        result,flags=reprice_overlay(book,tape,fut,growth,lot,cap,multiple,widen,blackout)
        value=summarise(base,result,flags)
        value["costs"]=float(-result.futures_execution.sum()-book.option_execution_pnl.sum())
        ans["strategies"][name]=value
        if label=="ordinary":
            result.join(flags.drop(columns=["attained"])).to_csv(OUT/f"daily_{name}.csv")
    return ans


def synthetic(inputs,book,base,fut,lot):
    sample=[]
    for i in (0,25,50,75,100,125,150,175,200,225,250,275):
        s,pos,bad=inputs[i]
        if bad:
            continue
        bid,ask,mark=fut[i,:,0]
        for case,extra,expiry in (("normal",0,None),("long_180",180,None),("expiry_no_roll",0,"lapse"),
                                  ("expiry_delivery",0,"assigned"),("long_180_no_roll",180,"lapse")):
            residual,unit,weight=scenario_return(s,pos,base.second.iloc[i],lot,extension=extra,expiry=expiry)
            for cap,mult in ((0,2.),*SETTINGS):
                q,*_ = choose_front(residual,unit,weight,0,bid,ask,lot,cap,mult)
                slippage=q*lot*(mark-(ask if q>0 else bid)) if q else 0.
                shifted=residual+unit*q+slippage
                for rho,p in zip(CORRELATIONS,weight):
                    sample.append((s.today,case,rho,cap,mult,q,float(p@(shifted**2))))
    table=pd.DataFrame(sample,columns=["date","state","correlation","cap","multiple","front","mse"])
    table.to_csv(OUT/"synthetic_full_reprice.csv",index=False)
    return table.groupby(["state","correlation","cap","multiple"]).agg(mse=("mse","mean"),
                                                                       orders=("front",lambda x:int(x.ne(0).sum()))).reset_index()


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    m=TrainingMarket()
    book,pinned,fut,growth,_=frozen_inputs(m)
    book["collar_value_usd"]=book.collar_value_per_barrel*m.barrels
    inp=[]
    for i,(date,row) in enumerate(book.iterrows()):
        if i%75==0:
            print(f"Protection states {i}/{len(book)}",flush=True)
        inp.append(portfolio_inputs(m,date,row))
    q=book[["position_april","position_may"]].to_numpy(dtype=int,copy=True)
    q[:,0]=0
    base=ledger(book,q,fut,growth,m.lot)
    np.testing.assert_allclose(base.hedged_pnl,pinned.hedged_pnl,rtol=0.,atol=2e-7)
    out=dict(execution={},synthetic=[])
    def save():
        (OUT/"protection.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
    for label,widen,blackout in (("ordinary",1.,0),("wide2x",2.,0),("futures_blackout",1.,5),("combined_futures",2.,5)):
        print(f"Protection replay {label}",flush=True)
        out["execution"][label]=evaluate_execution(label,book,inp,fut,growth,m.lot,widen,blackout)
        save()
    out["synthetic"]=synthetic(inp,book,base,fut,m.lot).to_dict("records")
    save()
    print("Option blackout rerun",flush=True)
    unavailable=m.dates[5:-2:5]
    mark=m.raw.copy()
    mark.loc[mark.date.isin(unavailable),["option_bid","option_ask"]]=np.nan
    trade=m.trading.loc[~m.trading.date.isin(unavailable)]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message=r".*: using filtered quote.*",category=RuntimeWarning)
        masked=run_backtest_leg_hedging(m.dates,m.settings,m.spot,m.smiles,trade,**dict(m.kw,marking_quotes=mark))
    masked["collar_value_usd"]=masked.collar_value_per_barrel*m.barrels
    np.testing.assert_allclose(masked.collar_value_usd,book.collar_value_usd,rtol=0.,atol=2e-7)
    masked_inputs=[portfolio_inputs(m,date,row) for date,row in masked.iterrows()]
    out["execution"]["option_blackout"]=evaluate_execution("option_blackout",masked,masked_inputs,fut,growth,m.lot)
    save()
    print("Completed conditional front experiment",flush=True)


if __name__=="__main__":
    main()

