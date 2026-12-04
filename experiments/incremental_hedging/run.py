"""Replay and diagnose incremental hedges on the frozen benchmark marks."""
import argparse
from dataclasses import replace
import json

import numpy as np
import pandas as pd

from experiments.futures_overlay.archive import AUDIT, TrainingMarket, black_76
from experiments.futures_overlay.run import bootstrap, compare, held, ledger, scores, splits
from experiments.vega_overlay.coordinates import black_vega_delta
from experiments.vega_overlay.run import Day, keep
from .interpolation import frozen_inputs, OUT
from .optimization import integer_overlay, residual_asian_strike

MODES=("baseline","delta_exact","delta_half_lot","profile")
HISTORICAL=AUDIT.parent/"vega_overlay_executable"
LATE=270


def liquid(day,ticker):
    if ticker not in day.raw.index or ticker not in day.eligible:
        return False
    r=day.raw.loc[ticker]
    return np.isfinite([r.option_bid,r.option_ask]).all() and 0<=r.option_bid<=r.option_ask


def key(day,ticker):
    row=day.meta(ticker)
    return row.actual_underlying_ticker,row.expiration,row.strike


def column(day,ticker):
    option=day.option(ticker)
    if option is None:
        return None
    d=day.future_delta({ticker:1},"sm")-day.future_delta({},"sm")
    v,_=black_vega_delta(option.forward,option.strike,option.time,option.iv,option.kind=="Call")
    return d,v*day.market.lot/100


def cost(day,wanted,prior):
    total=0.
    for ticker in wanted.keys()|prior.keys():
        difference=abs(wanted.get(ticker,0)-prior.get(ticker,0))
        if not difference or ticker not in day.raw.index:
            continue
        row=day.raw.loc[ticker]
        spread=row.option_ask-row.option_bid
        if np.isfinite(spread) and spread>=0:
            total+=.5*spread*difference*day.market.lot
    return total


def discrete(day,base,prior,tolerance,missing):
    residual,_=day.residual(base)
    keys=[k for k in sorted(base) if not missing and liquid(day,k) and column(day,k) is not None]
    d=np.empty((2,len(keys)))
    all_buckets=list(dict.fromkeys([*residual,*(key(day,k) for k in keys)]))
    lookup={g:j for j,g in enumerate(all_buckets)}
    v=np.zeros((len(all_buckets),len(keys)))
    for i,k in enumerate(keys):
        d[:,i],unit=column(day,k)
        v[lookup[key(day,k)],i]=unit
    b=np.array([residual.get(k,0.)/100 for k in all_buckets])
    q0=np.array([base[k] for k in keys])
    qprev=np.array([prior.get(k,0) for k in keys])
    fees=np.array([(day.raw.loc[k,"option_ask"]-day.raw.loc[k,"option_bid"])*day.market.lot/2 for k in keys])
    change,rank,ideal=integer_overlay(d,v,b,qprev,q0,fees,tolerance)
    return keep(dict(base,**dict(zip(keys,q0+change)))),dict(eligible=len(keys),rank=rank,
                null_dimension=len(keys)-rank,continuous_vega_relief=np.linalg.norm(b)**2-ideal)


def collar_leg_delta(day):
    s=day.risk.state
    call=replace(s,settings=dict(s.settings,Kp=0.))
    axes=np.diag(s.forwards*1e-4)
    d=np.array([(call.value(h)-call.value(-h))/(2*h.sum()) for h in axes])
    return {"Put":day.future_delta({},"sm")-d,"Call":d}


def profile(day,base,prior,missing):
    if missing or not len(day.risk.state.mask):
        return base
    full_delta=day.future_delta(base,"sm")
    if not np.isfinite(full_delta).all():
        return base
    buckets,_=day.residual(base)
    buckets={k:v/100 for k,v in buckets.items() if abs(v)>1e-8}
    bucket_loss=sum(x*x for x in buckets.values())
    base_cost=cost(day,base,prior)
    best=(np.linalg.norm(full_delta)**2+bucket_loss+base_cost**2,base)
    s=day.risk.state
    s_legs=collar_leg_delta(day)
    target=day.rows.loc[day.rows.option_ticker.isin(day.eligible)]
    for ticker,q in base.items():
        orig=day.meta(ticker)
        if not liquid(day,ticker) or orig.actual_underlying_ticker not in day.market.contracts:
            continue
        old_column=column(day,ticker)
        if old_column is None or old_column[1]<=0.:
            continue
        underlying=orig.actual_underlying_ticker
        col=day.market.contracts.index(underlying)
        strike=s.settings["Kp" if orig.option_type=="Put" else "Kc"]
        equivalent=residual_asian_strike(strike,s.observed,len(s.mask))*s.forwards[col]/np.where(s.mask,*s.forwards).mean()
        if equivalent<=0:
            continue
        pool=target.loc[target.actual_underlying_ticker.eq(underlying)&target.expiration.eq(orig.expiration)
                        &target.option_type.eq(orig.option_type)&target.strike.between(.9*equivalent,1.1*equivalent)]
        same_leg={k:v for k,v in base.items() if day.meta(k).option_type==orig.option_type}
        hedge_delta=day.future_delta(same_leg,"sm")-day.future_delta({},"sm")
        leg_before=s_legs[orig.option_type]+hedge_delta
        for candidate in sorted(set(pool.option_ticker)-base.keys()):
            if not liquid(day,candidate):
                continue
            new_column=column(day,candidate)
            if new_column is None or new_column[1]<=0.:
                continue
            size=int(np.rint(q*old_column[1]/new_column[1]))
            if not size or abs(size)>abs(q):
                continue
            net_change=size*new_column[0]-q*old_column[0]
            moved_delta=full_delta+net_change
            if (np.max(np.abs(moved_delta)-np.abs(full_delta))>day.market.lot/2
                or np.linalg.norm(leg_before+net_change)>np.linalg.norm(leg_before)):
                continue
            changes={}
            for name,qmove,vc in ((ticker,-q,old_column[1]),(candidate,size,new_column[1])):
                group=key(day,name)
                changes[group]=changes.get(group,0.)+qmove*vc
            next_loss=bucket_loss+sum((buckets.get(k,0.)+change)**2-buckets.get(k,0.)**2 for k,change in changes.items())
            wanted=base.copy()
            wanted.pop(ticker)
            wanted[candidate]=size
            value=np.linalg.norm(moved_delta)**2+next_loss+cost(day,wanted,prior)**2
            if value<best[0]-1e-8:
                best=(value,wanted)
    return best[1]


def gamma(day,positions):
    # Decompose centred repricing by instrument before adding large market marks.
    s=day.risk.state
    bump=.1
    zero=np.zeros(2)
    a,b=np.eye(2)*bump
    stencil=[zero,a,-a,b,-b,a+b,a-b,-a+b,-a-b]
    if not hasattr(day,"gamma_cache"):
        def greeks(values):
            p,up,down,up2,down2,pp,pm,mp,mm=values
            return np.array([up+down-2*p,up2+down2-2*p,(pp-pm-mp+mm)/4])/bump**2
        day.gamma_calc=greeks
        day.gamma_cache={None:greeks([s.value(x) for x in stencil])}
        day.gamma_stencil=stencil
    result=day.gamma_cache[None].copy()
    for ticker,qty in positions.items():
        if ticker not in day.gamma_cache:
            o=day.option(ticker)
            if o is None:
                return np.full(3,np.nan)
            day.gamma_cache[ticker]=day.gamma_calc([o.shocked_value(x,True,0.,0.,0)
                                                  for x in day.gamma_stencil])
        result+=qty*day.gamma_cache[ticker]
    return result


def types(day,pos):
    net={}
    for k,q in pos.items():
        kind=day.meta(k).option_type
        group=key(day,k)
        net.setdefault(group,{"Put":0,"Call":0})[kind]+=q
    a=np.array([[v["Put"],v["Call"]] for v in net.values()]).reshape(-1,2)
    paired=np.where(a[:,0]*a[:,1]<0,np.sign(a[:,1])*np.abs(a).min(axis=1),0)
    return dict(net_put=int(a[:,0].sum()),net_call=int(a[:,1].sum()),
                gross_put=int(np.abs(a[:,0]).sum()),gross_call=int(np.abs(a[:,1]).sum()),
                same_strike_synthetic_gross_lots=int(np.abs(paired).sum()),
                all_put_conversion_gross_lots=int(np.abs(a[:,0]).sum()))


def option_flow(day,old,prior_marks,wanted,widen,missing,profile_mode=False):
    marks={k:day.mark(k) for k in old.keys()|wanted.keys()}
    realized=sum(q*day.market.lot*(marks[k][0]-prior_marks[k]) for k,q in old.items())
    actual,fees,blocked=day.execute(old,wanted,widen,missing,limit_replacements=profile_mode)
    model_marks=sum(marks[k][1]=="model" for k in old.keys()|actual.keys())
    next_marks={k:marks[k][0] for k in actual}
    turnover=sum(abs(old.get(k,0)-actual.get(k,0)) for k in old.keys()|actual.keys())
    return actual,next_marks,realized,fees,blocked,model_marks,turnover


def replay(days,book,fut,growth,widen=1.,blackout=0,modes=MODES):
    state={mode:({}, {}, [], []) for mode in modes}
    fails={}
    for i,day in enumerate(days):
        if i%75==0:
            print(f"Incremental replay {i}/{len(days)} spread={widen} blackout={blackout}",flush=True)
        missing=0<i<len(days)-1 and blackout and i%blackout==0
        reference=day.baseline
        for mode,(old,prior_marks,rec,held) in state.items():
            if mode in fails:
                continue
            tolerance=1e-6 if mode=="delta_exact" else day.market.lot/2
            diag={}
            try:
                wanted=day.baseline
                if mode=="baseline":
                    pass
                elif i==len(days)-1:
                    wanted={}
                elif mode=="profile":
                    wanted=profile(day,reference,old,bool(missing))
                else:
                    wanted,diag=discrete(day,reference,old,tolerance,bool(missing))
                flow=option_flow(day,old,prior_marks,wanted,widen,missing,mode=="profile")
                actual,marks,mtm,execution,blocked,models,turnover=flow
                diff=day.future_delta(actual,"sm")-day.future_delta(reference,"sm")
                failed_bound=False
                if mode.startswith("delta_") and np.any(np.abs(diff)>tolerance+1e-6):
                    failed_bound=True
                    actual,marks,mtm,execution,blocked,models,turnover=option_flow(day,old,prior_marks,reference,widen,missing)
                    diff=day.future_delta(actual,"sm")-day.future_delta(reference,"sm")
                if i==len(days)-1 and actual:
                    raise ValueError(f"{day.date.date()} nonzero options at liquidation")
            except ValueError as exc:
                if mode=="baseline":
                    raise
                fails[mode]=str(exc)
                continue
            if mode=="baseline":
                reference=actual
            d=day.future_delta(actual,"sm")
            buckets,level=day.residual(actual)
            component=np.array(list(level.values()),dtype=float).reshape(-1,2)
            rec.append(dict(date=day.date,options_pnl=mtm,option_execution_pnl=execution,models=models,
                            blocked=blocked,turnover=turnover,peak_options=max(map(abs,actual.values()),default=0),
                            peak_gross=sum(map(abs,actual.values())),delta_front=d[0],delta_second=d[1],
                            delta_drift_front=diff[0],delta_drift_second=diff[1],rollback=failed_bound,
                            executed_overlay=actual!=reference,bucket_norm=np.linalg.norm(list(buckets.values()))/100,
                            level_norm=np.linalg.norm(component[:,0])/100,skew_norm=np.linalg.norm(component[:,1]),
                            **diag))
            held.append(actual)
            state[mode]=(actual,marks,rec,held)
    result={}
    for mode,(q,m,rec,held) in state.items():
        if mode in fails:
            continue
        option=pd.DataFrame(rec).set_index("date")
        frozen=book.copy()
        frozen[["options_pnl","option_execution_pnl"]]=option[["options_pnl","option_execution_pnl"]]
        qf=book[["position_april","position_may"]].to_numpy(dtype=int,copy=True)
        qf[:,0]=0
        run=ledger(frozen,qf,fut,growth,days[0].market.lot,spread=widen,blackout=blackout)
        result[mode]=(run,option,held)
    return result,fails


def stress_pos(day,pos,futures,scenario,shift,iv,skew,extension):
    risk=day.risk
    pnl=risk.tilt([iv]*2,[skew]*2,extension,shift)-risk.tilt([0,0],[0,0],extension)
    for k,q in pos.items():
        o=day.option(k)
        if o is None:
            return dict(date=day.date,scenario=scenario,pnl=np.nan)
        expiry=o.time+extension/365
        vol=max(.005,o.iv+iv+skew*np.log(o.strike/o.forward))
        p0=black_76(o.forward,o.strike,expiry,o.iv,o.kind)
        p1=black_76(o.forward+o.weights@shift,o.strike,expiry,vol,o.kind)
        pnl+=q*day.market.lot*(p1-p0)
    return dict(date=day.date,scenario=scenario,pnl=pnl+day.market.lot*(futures@shift))


def summary(ref,run,opt,days,observed):
    p=run.hedged_pnl
    result=scores(p)
    result.update(paired=compare(ref,p),bootstrap=bootstrap(ref,p),
        by_quarter=splits(ref,p,run.index.to_period("Q")),
        by_maturity=splits(ref,p,np.where(days>LATE,"over_270","at_most_270")),
        by_mark=splits(ref,p,np.where(observed,"both_observed","one_or_more_model")),
        costs=float(-run.futures_execution.sum()-opt.option_execution_pnl.sum()),
        turnover_options=int(opt.turnover.sum()),
        turnover_futures=pd.Series([run.turnover_front.sum(),run.turnover_second.sum()]).astype(int).tolist(),
        peak_options=int(opt.peak_options.max()),peak_options_gross=int(opt.peak_gross.max()),
        peak_futures=run[["front","second"]].abs().max().astype(int).tolist(),
        max_reconciliation=float(run.accounting_error.abs().max()), 
        executed_days=int(opt.executed_overlay.sum()), blocked_days=int(opt.blocked.gt(0).sum()),
        rejected_delta=int(opt.rollback.sum()),
        vega_bucket_rms=float(np.sqrt(np.mean(opt.bucket_norm**2))), 
        delta_rms_bbl=np.sqrt(((opt[["delta_front","delta_second"]].to_numpy()+
                                1000*run[["front","second"]].to_numpy())**2).mean(axis=0)).tolist(),
        max_delta_drift_bbl=opt[["delta_drift_front","delta_drift_second"]].abs().max().tolist(),
        walk_forward={str(x.date()):compare(ref.iloc[i:i+45],p.iloc[i:i+45])
                      for i,x in enumerate(p.index) if i>=60 and (i-60)%45==0},
        worst_day_share=float((p*p).max()/(p*p).sum()))
    result["exclude_worst"]={}
    for k in (1,5,10):
        old=ref.to_numpy()
        new=p.to_numpy()
        cut=np.union1d(np.argsort(abs(old))[-k:],np.argsort(abs(new))[-k:])
        result["exclude_worst"][k]=compare(np.delete(old,cut),np.delete(new,cut))
    if "null_dimension" in opt:
        result["positive_null_days"]=int(opt.null_dimension.gt(0).sum())
        result["continuous_vega_relief_mean"]=float(opt.continuous_vega_relief.mean())
        result["eligible_days"]=int(opt.eligible.gt(0).sum())
    return result


def compare_old(days):
    reports=[]
    for mode in ("baseline","bucket_zero","bucket_delta","market_quote","level_skew"):
        tape=pd.read_csv(HISTORICAL/f"daily_{mode}.csv",index_col="date",parse_dates=True)
        positions=pd.read_csv(HISTORICAL/f"held_{mode}.csv",parse_dates=["date"])
        by_date={d:dict(zip(p.ticker,p.quantity)) for d,p in positions.groupby("date")}
        d=[]
        for day in days:
            q=by_date.get(day.date,{})
            g=gamma(day,q)
            net=day.future_delta(q,"sm")
            direct=day.future_delta({},"sm")
            p=types(day,q)
            p.update(date=day.date,mode=mode,collar_delta_front=direct[0],natural_delta_front=net[0],natural_delta_second=net[1],
                     gamma_front=g[0],gamma_second=g[1],gamma_cross=g[2],
                     option_execution=tape.at[day.date,"option_execution_pnl"],model_marks=tape.at[day.date,"model_marks"],
                     bucket_norm=tape.at[day.date,"bucket_norm"]/100)
            reports.append(p)
    result=pd.DataFrame(reports)
    result.to_csv(OUT/"put_call_diagnostic.csv",index=False)
    return result


def shock_stability(days,results):
    shocks=(
        ("down_iv_up",(-10.,-8.),.05,-.2,0),
        ("down_iv_flat",(-10.,-8.),0.,0.,0),
        ("down_iv_down",(-10.,-8.),-.05,.2,0),
        ("long_180_down_iv_up",(-10.,-8.),.05,-.2,180),
        ("long_180_down_iv_flat",(-10.,-8.),0.,0.,180),
        ("long_180_down_iv_down",(-10.,-8.),-.05,.2,180),
        ("spread_widen",(5.,-5.),0.,0.,0),
        ("spread_narrow",(-5.,5.),0.,0.,0),
    )
    output=[]
    for i in (0,25,50,75,100,125,150,175,200,225,250,275):
        for mode,(run,option,held) in results.items():
            f=run.iloc[i][["front","second"]].to_numpy(dtype=float)
            for name,moves,iv,skew,days_extra in shocks:
                r=stress_pos(days[i],held[i],f,name,np.asarray(moves),iv,skew,days_extra)
                output.append(dict(r,mode=mode))
    pd.DataFrame(output).to_csv(OUT/"synthetic_stress.csv",index=False)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--execution-stress",action="store_true")
    parser.add_argument("--mode",choices=MODES,action="append")
    args=parser.parse_args()
    modes=tuple(dict.fromkeys(["baseline",*args.mode])) if args.mode else MODES
    OUT.mkdir(exist_ok=True,parents=True)
    market=TrainingMarket()
    book,pinned,fut,growth,_=frozen_inputs(market)
    book["collar_value_usd"]=book.collar_value_per_barrel*market.barrels
    days=[]
    for i,(date,row) in enumerate(book.iterrows()):
        day=Day(market,date,row,quote_coordinates=False)
        days.append(day)
        if i%75==0:
            print(f"Frozen risk inputs {i}/{len(book)}",flush=True)
    result,failed=replay(days,book,fut,growth,modes=modes)
    base,base_option,base_held=result["baseline"]
    np.testing.assert_allclose(base.hedged_pnl,pinned.hedged_pnl,rtol=0.,atol=2e-7)
    np.testing.assert_allclose(base_option.option_execution_pnl,book.option_execution_pnl,rtol=0.,atol=2e-7)
    summary_out=dict(failed=failed,strategies={},execution_stresses={})
    maturity=(book.index[-1]-book.index).days
    for mode,(run,opt,positions) in result.items():
        same=(base_option.models==0)&(opt.models==0)
        val=summary(base.hedged_pnl,run,opt,maturity,same)
        summary_out["strategies"][mode]=val
        run.join(opt,rsuffix="_option").to_csv(OUT/f"daily_{mode}.csv")
        pd.DataFrame([(date,k,q) for date,cur in zip(run.index,positions) for k,q in cur.items()],
                     columns=["date","ticker","quantity"]).to_csv(OUT/f"held_{mode}.csv",index=False)
    def save():
        (OUT/"incremental.json").write_text(json.dumps(summary_out,indent=2,default=lambda v:v.item()),encoding="utf-8")
    save()
    compare_old(days)
    shock_stability(days,result)
    flow=[]
    for i,day in enumerate(days):
        row={"date":day.date}
        for slot in ("put","call","may_put","may_call"):
            row[slot]=0.
            row[slot+"_support"]=False
            if i==0:
                continue
            old=book.iloc[i-1]
            ticker=old[f"held_{slot}_ticker"]
            if pd.notna(ticker) and liquid(day,ticker) and liquid(days[i-1],ticker):
                today_mark,today_src=day.mark(ticker)
                prev_mark,prev_src=days[i-1].mark(ticker)
                if today_src==prev_src=="settlement":
                    row[slot]=market.lot*(today_mark-prev_mark)
                    row[slot+"_support"]=True
        flow.append(row)
    pd.DataFrame(flow).to_csv(OUT/"observed_vanilla_unit_pnl.csv",index=False)
    if args.execution_stress:
        for label,widen,blackout in (("wide2x",2.,0),("blackout1in5",1.,5),("combined",2.,5)):
            replayed,errors=replay(days,book,fut,growth,widen,blackout,modes)
            b=replayed["baseline"][0].hedged_pnl
            summary_out["execution_stresses"][label]=dict(failed=errors,
                paired={mode:compare(b,r.hedged_pnl) for mode,(r,_,_) in replayed.items()},
                blocked={mode:int(o.blocked.gt(0).sum()) for mode,(_,o,_) in replayed.items()})
            save()
    print("Completed incremental experiments",flush=True)


if __name__=="__main__":
    main()

