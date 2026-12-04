"""Replay executable vega alternatives without changing the pinned collar path."""
import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd

from experiments.futures_overlay.archive import AUDIT, TrainingMarket, black_76, rebalance_future
from experiments.futures_overlay.run import bootstrap, compare, held, ledger, scores, splits
from .coordinates import black_vega_delta
from .policies import risk_targets, scale_to_budget
from .risk import Risk, calibration

OUT=AUDIT.parent/"vega_overlay"
MODES=("baseline","bucket_zero","bucket_delta","market_quote","level_skew")
SHOCKS=(
    ("level_up",(0,0),.05,0.,0),("level_down",(0,0),-.05,0.,0),
    ("skew_up",(0,0),0.,.20,0),("skew_down",(0,0),0.,-.20,0),
    ("parallel_up",(10,10),0.,0.,0),("parallel_down",(-10,-10),0.,0.,0),
    ("spread_widen",(5,-5),0.,0.,0),("spread_narrow",(-5,5),0.,0.,0),
    ("selloff",(-10,-8),.05,-.2,0),("selloff_90",(-10,-8),.05,-.2,90),
    ("selloff_180",(-10,-8),.05,-.2,180),
)

def keep(values):
    return {k:int(v) for k,v in values.items() if v}


def sum_held(row):
    pos={}
    for ticker,qty in held(row):
        pos[ticker]=pos.get(ticker,0)+qty
    return keep(pos)


class Day:
    def __init__(self,market,date,row,*,quote_coordinates=True):
        self.market=market
        self.date=date
        self.row=row
        self.baseline=sum_held(row)
        self.raw=market.market_days.get(date,market.raw.iloc[:0]).set_index("option_ticker")
        self.risk=Risk(market.collar(date),calibration(market,date),market.contracts)
        self.nodes, self.nodes_by_leg, _=self.risk.exposures()
        self.rows=self.risk.row_risk(self.nodes)
        self.calibrated=self.rows.set_index("option_ticker")
        self.metadata={}
        self.marked={}
        self.opts={}
        self.option_delta={}
        self.collar_delta=None
        self.eligible=set(self.rows.loc[self.rows.expiration.gt(date+pd.Timedelta(days=5)), "option_ticker"])
        self.empty=tuple(not bool((self.rows.actual_underlying_ticker==c).any()) for c in market.contracts)
        if quote_coordinates:
            self.fixed,self.fixed_quote=self.risk.coordinate_delta(self.empty)
        if not len(self.risk.state.mask):
            self.eligible.clear()
        if date==market.dates[-1]:
            self.eligible.clear()

    def meta(self,ticker):
        if ticker not in self.metadata:
            h=self.market.option_rows[ticker]
            self.metadata[ticker]=h.loc[h.date.le(self.date)].iloc[-1]
        return self.metadata[ticker]

    def option(self,ticker):
        if ticker not in self.opts:
            try:
                # The archived reader can carry previous proxy weights. This
                # replay starts again from inception for every liquidity stress.
                self.market.weights.clear()
                self.opts[ticker]=self.market.option(self.date,ticker,1)
            except ValueError:
                # The actual settlement still supports the ledger when Greeks fail.
                self.opts[ticker]=None
        return self.opts[ticker]

    def mark(self,ticker):
        if ticker not in self.marked:
            if self.meta(ticker).expiration<=self.date:
                raise ValueError(f"{self.date.date()} {ticker} held at expiry. Replay requires explicit exercise and delivery.")
            real=self.raw.loc[ticker,"settlement_price"] if ticker in self.raw.index else np.nan
            if np.isfinite(real) and real>=0:
                self.marked[ticker]=(float(real),"settlement")
            else:
                mark,*_=self.market.mark(self.date,ticker)
                self.marked[ticker]=(float(mark.settlement_price),"model")
        return self.marked[ticker]

    def target(self,mode,positions,missing=False):
        if mode=="baseline":
            return self.baseline,0
        if not len(self.risk.state.mask) or self.date==self.market.dates[-1]:
            return {},0
        eligible=set() if missing else self.eligible
        result={}
        fallback=0
        for c in self.market.contracts:
            base={k:v for k,v in self.baseline.items() if self.meta(k).actual_underlying_ticker==c}
            if not self.risk.state.mask.any() and c==self.market.contracts[0]:
                continue
            if self.risk.state.mask.all() and c==self.market.contracts[1]:
                continue
            target,bad=risk_targets(self.rows,eligible,positions,c,
                                     "bucket" if mode.startswith("bucket") else mode,self.market.lot)
            fallback+=max(bad,int(target is None))
            if target is None:
                result.update(base)
            else:
                result.update(scale_to_budget(target,sum(abs(v) for v in base.values())))
        for k,v in self.baseline.items():
            if self.meta(k).actual_underlying_ticker not in self.market.contracts:
                result[k]=v
        return keep(result),fallback

    def execute(self,positions,wanted,widen=1.,missing=False,limit_replacements=True):
        result=positions.copy()
        expense=0.
        blocked=set()
        held_contract={k:self.meta(k).actual_underlying_ticker for k in positions.keys()|wanted.keys()}
        budget={}
        for k,pos in self.baseline.items():
            c=self.meta(k).actual_underlying_ticker
            budget[c]=budget.get(c,0)+abs(pos)

        def order(k,new):
            nonlocal expense
            old=result.get(k,0)
            if old==new:
                return True
            if missing or k not in self.raw.index:
                blocked.add(k)
                return False
            mark,_=self.mark(k)
            r=self.raw.loc[k]
            mid=(r.option_ask+r.option_bid)/2
            if widen==1.:
                sell,buy=r.option_bid,r.option_ask
            else:
                half=widen*(r.option_ask-r.option_bid)/2
                sell=np.maximum(0.,mid-half)
                buy=mid+half
            actual,cost=rebalance_future(old,new,sell,buy,mark,self.market.lot)
            result[k]=actual
            expense+=cost
            if actual!=new:
                blocked.add(k)
            return actual==new

        tickers=sorted(held_contract)
        if not limit_replacements:
            for k in tickers:
                order(k,wanted.get(k,0))
            return keep(result),expense,len(blocked)

        locked=set()
        for k in tickers:
            old,new=result.get(k,0),wanted.get(k,0)
            if (old*new<=0 or abs(new)<abs(old)) and old:
                end=new if old*new>0 else 0
                if not order(k,end):
                    locked.add(held_contract[k])
        for k in tickers:
            old,new=result.get(k,0),wanted.get(k,0)
            if old==new or not new:
                continue
            c=held_contract[k]
            if c in locked:
                blocked.add(k)
                continue
            used=sum(abs(value) for ticker,value in result.items() if held_contract[ticker]==c)
            room=max(0,budget.get(c,0)-used)
            end=int(np.sign(new)*min(abs(new),abs(old)+room))
            order(k,end)
            if end!=new:
                blocked.add(k)
        return keep(result),expense,len(blocked)

    def future_delta(self,positions,coord):
        opts={k:self.option(k) for k in positions}
        if any(o is None for o in opts.values()):
            return np.full(2,np.nan)
        if coord=="quote":
            pieces=[]
            for k,o in opts.items():
                _,d=black_vega_delta(o.forward,o.strike,o.time,o.iv,o.kind=="Call")
                pieces.append(positions[k]*self.market.lot*d*o.weights)
            return self.fixed+sum(pieces)
        state=self.risk.state
        axes=np.diag(state.forwards*.0001)
        widths=2*axes.sum(axis=1)
        if self.collar_delta is None:
            self.collar_delta=np.array([(state.value(h)-state.value(-h))/w for h,w in zip(axes,widths)])
        delta=self.collar_delta.copy()
        for k,o in opts.items():
            if k not in self.option_delta:
                def bumped(h):
                    return o.shocked_value(h,True,0.,0.,0)
                self.option_delta[k]=np.array([(bumped(h)-bumped(-h))/w for h,w in zip(axes,widths)])
            delta+=positions[k]*self.option_delta[k]
        return delta

    def residual(self,positions):
        # Exposure by actual underlying, expiry and strike. Each calibration node
        # is split by its row count. Off-surface holdings stay in separate buckets.
        q=self.rows
        market=self.market
        code=["actual_underlying_ticker","expiration","strike"]
        residual=q.groupby(code).vega_allocated.sum().to_dict()
        allocated=q.groupby(["actual_underlying_ticker","strike"]).vega_allocated.sum()
        for c,nodes in zip(market.contracts,self.nodes):
            for strike,value in nodes.items():
                missing=value-allocated.get((c,strike),0.)
                if abs(missing)>1e-8:
                    residual[(c,pd.NaT,strike)]=missing
        for k,lots in positions.items():
            o=self.option(k)
            if o is None:
                continue
            w=self.meta(k)
            vega,_=black_vega_delta(o.forward,o.strike,o.time,o.iv,o.kind=="Call")
            bucket=(w.actual_underlying_ticker,w.expiration,w.strike)
            residual[bucket]=residual.get(bucket,0.)+lots*market.lot*vega
        level={}
        for (u,e,k),v in residual.items():
            reference=self.risk.state.forwards[self.market.contracts.index(u)] if u in self.market.contracts else np.nan
            prior=level.get((u,e),np.zeros(2))
            level[(u,e)] = prior+np.array([v,v*np.log(k/reference) if np.isfinite(reference) else 0.])
        return residual,level

    def stress(self,positions,futures,mode):
        vals=[]
        opts={k:self.option(k) for k in positions}
        if any(o is None for o in opts.values()):
            return vals
        for scenario,move,level,skew,days in SHOCKS:
            shift=np.array(move)
            state=self.risk
            pnl=state.tilt([level]*2,[skew]*2,days,shift)-state.tilt([0,0],[0,0],days)
            for k,o in opts.items():
                if o.forward+o.weights@shift<=0:
                    raise ValueError("Invalid option stress shock")
                col=o.strike/o.forward
                vol=max(.005,o.iv+level+skew*np.log(col))
                t=o.time+days/365
                p0=black_76(o.forward,o.strike,t,o.iv,o.kind)
                p1=black_76(o.forward+o.weights@shift,o.strike,t,vol,o.kind)
                pnl+=positions[k]*self.market.lot*(p1-p0)
            pnl+=self.market.lot*float(futures@shift)
            vals.append(dict(date=self.date,mode=mode,scenario=scenario,pnl=pnl))
        return vals


def metrics(reference,run,options,pnl_class,days,lot):
    y=run.hedged_pnl
    old=reference.hedged_pnl
    info=scores(y)
    info.update(paired=compare(old,y), bootstrap=bootstrap(old,y),
        quarter=splits(old,y,y.index.to_period("Q")),
        maturity=splits(old,y,pd.cut(days,[-1,90,180,270,500])),
        common_mark_split=splits(old,y,pnl_class),
        own_mark_split=splits(old,y,np.where(options.model_marks.gt(0),"one_or_more_model","observed_only")),
        cost=float(-run.futures_execution.sum()-options.option_execution_pnl.sum()),
        options_cost=float(-options.option_execution_pnl.sum()),
        options_turnover=int(options.turnover.sum()),peak_options=int(options.peak_lots.max()),
        futures_turnover=run[["turnover_front","turnover_second"]].sum().astype(int).tolist(),
        peak_futures=run[["front","second"]].abs().max().astype(int).tolist(),
        max_reconciliation=float(run.accounting_error.abs().max()), 
        blocked=int(options.blocked.gt(0).sum()),fallback=int(options.fallback.gt(0).sum()),
        unsupported_delta=int(options.delta_front.isna().sum()),
        bucket_rms_usd_per_point=float(np.sqrt(np.mean(options.bucket_norm**2))/100),
        level_rms_usd_per_point=float(np.sqrt(np.mean(options.level_norm**2))/100),
        skew_rms_usd_per_unit=float(np.sqrt(np.mean(options.skew_norm**2))),
        model_days=int(options.model_marks.gt(0).sum()),
        walk_forward={str(d.date()):compare(old.iloc[i:i+45],y.iloc[i:i+45])
                      for i,d in enumerate(y.index) if i>=60 and (i-60)%45==0},
        largest_squared_days=(y*y).nlargest(5).div((y*y).sum()).rename(index=str).to_dict())
    for k in (1,5,10):
        ix=np.union1d(np.argsort(abs(old.to_numpy()))[-k:],np.argsort(abs(y.to_numpy()))[-k:])
        info.setdefault("exclude_worst",{})[str(k)]=compare(np.delete(old,ix),np.delete(y,ix))
    actual_delta=options[["delta_front","delta_second"]].to_numpy()+lot*run[["front","second"]].to_numpy()
    dimensions=np.any(np.isfinite(actual_delta),axis=0)
    info["post_delta_rms_bbl"]=[float(np.sqrt(np.nanmean(actual_delta[:,i]**2))) if dimensions[i] else None
                               for i in range(2)]
    return info


def replay(days,book,fut,growth,widen=1.,blackout=0,modes=MODES):
    state={mode:({}, {}, [], [], []) for mode in modes}
    failures={}
    for i,day in enumerate(days):
        if i and i%50==0:
            print(f"Replay {i}/{len(days)} widen={widen} blackout={blackout}",flush=True)
        for mode,(positions,last,records,target_f,details) in state.items():
            if mode in failures:
                continue
            miss=bool(blackout and 0<i<len(days)-1 and i%blackout==0)
            try:
                intended,fallback=day.target(mode,positions,miss)
                marks={k:day.mark(k) for k in positions.keys()|intended.keys()}
                mtm=sum(v*day.market.lot*(marks[k][0]-last[k]) for k,v in positions.items())
                actual,execution,blocked=day.execute(positions,intended,widen,miss,limit_replacements=mode!='baseline')
            except ValueError as e:
                if mode=="baseline":
                    raise
                failures[mode]=str(e)
                continue
            for k,q in actual.items():
                last[k]=marks[k][0]
            options_turn=sum(abs(positions.get(k,0)-actual.get(k,0)) for k in positions.keys()|actual.keys())
            delta=day.future_delta(actual,"quote" if mode=="market_quote" else "sm")
            futures=np.array([0,int(day.row.position_may)])
            if mode in ("bucket_delta","market_quote") and np.isfinite(delta).all():
                futures=np.rint(-delta/day.market.lot).astype(int)
            if i==len(days)-1:
                if actual:
                    failures[mode]=f"Liquidation incomplete on {day.date.date()}"
                    continue
                futures[:]=0
            target_f.append(futures)
            node,level=day.residual(actual)
            amounts=np.asarray(list(level.values())).reshape(-1,2)
            records.append(dict(date=day.date, options_pnl=mtm,option_execution_pnl=execution,
                                delta_front=delta[0],delta_second=delta[1],turnover=options_turn,
                                peak_lots=max(map(abs,actual.values()),default=0),blocked=blocked,
                                fallback=fallback,model_marks=sum(marks[k][1]=="model" for k in positions.keys()|actual.keys()),
                                bucket_norm=np.linalg.norm(list(node.values())),
                                level_norm=np.linalg.norm(amounts[:,0]),skew_norm=np.linalg.norm(amounts[:,1])))
            details.append((actual,futures))
            state[mode]=(actual,last,records,target_f,details)
    results,detail={},{}
    for mode,(_,_,records,futures,opts) in state.items():
        if mode in failures:
            continue
        option=pd.DataFrame(records).set_index("date")
        frozen=book.copy()
        frozen[["options_pnl","option_execution_pnl"]]=option[["options_pnl","option_execution_pnl"]]
        results[mode]=ledger(frozen,np.asarray(futures),fut,growth,days[0].market.lot,spread=widen,blackout=blackout)
        detail[mode]=(option,opts)
    return results,detail,failures


def basis_values(days):
    previous={}
    result=[]
    for day in days:
        today={}
        for (c,e),group in day.rows.groupby(["actual_underlying_ticker","expiration"]):
            if group.strike.nunique()<3:
                continue
            for row in group.itertuples():
                peers=group.loc[group.option_ticker.ne(row.option_ticker)].groupby("strike").iv.mean()
                if len(peers)<2 or row.strike<peers.index.min() or row.strike>peers.index.max():
                    continue
                peer=float(np.interp(row.strike,peers.index,peers.values))
                current=(row.iv,peer)
                key=c,e,row.option_ticker
                if key in previous:
                    difference=np.asarray(current)-previous[key]
                    result.append((day.date,c,e,row.option_ticker,*difference))
                today[key]=current
        previous=today
    return pd.DataFrame(result,columns=["date","contract","expiration","ticker","own_change","peer_change"])


def main():
    global OUT
    parser=argparse.ArgumentParser()
    parser.add_argument("--execution-stress",action="store_true")
    parser.add_argument("--output-dir",type=Path,default=OUT)
    parser.add_argument("--mode",choices=MODES,action="append",help="Repeat to select more than one candidate.")
    args=parser.parse_args()
    OUT=args.output_dir.resolve()
    modes=tuple(dict.fromkeys(["baseline",*args.mode])) if args.mode else MODES
    OUT.mkdir(exist_ok=True,parents=True)
    market=TrainingMarket()
    tape=AUDIT/"c23884c_18_2"/"replay.csv"
    book=pd.read_csv(tape,index_col="date",parse_dates=True)
    assert book.index.equals(market.dates) and len(book)==297 and market.dates[-1]<pd.Timestamp("2021-04-06")
    book["collar_value_usd"]=book.collar_value_per_barrel*market.barrels
    raw=market.spot[["bid","ask","settlement"]].unstack().reindex(book.index)
    fut=np.stack([raw[k].reindex(columns=market.contracts).to_numpy() for k in ("bid","ask","settlement")],axis=1)
    growth=market.kw["sofr"].cash_growth.to_numpy()
    days=[]
    checks=[]
    leg_rows=[]
    for i,(date,row) in enumerate(book.iterrows()):
        day=Day(market,date,row)
        if i%50==0:
            print(f"Smile Jacobians {i}/{len(book)}",flush=True)
        if i%7==0:
            parallel,err,s_err=day.risk.audit(day.nodes)
        else:
            parallel,err,s_err=[sum(n.values()) for n in day.nodes],np.nan,np.nan
        for detail in day.nodes_by_leg:
            leg_rows.append(dict(date=date,**detail))
        np.testing.assert_allclose(day.risk.price(),row.collar_value_usd,atol=1e-6,rtol=0.)
        candidates=day.rows.loc[day.rows.vega.gt(.01)].sort_values("quote_sensitivity",key=lambda x:x.abs(),ascending=False)
        numerical,relative=np.nan,np.nan
        if not candidates.empty and candidates.quote_sensitivity.iloc[0]!=0:
            top=candidates.iloc[0]
            numerical=day.risk.verify_quote(top)
            if np.isfinite(numerical):
                relative=abs(numerical)/max(1.,abs(top.quote_sensitivity))
        chain=[]
        for j,c in enumerate(market.contracts):
            group=day.rows.loc[day.rows.actual_underlying_ticker.eq(c)]
            chain.append(day.fixed[j]-(group.quote_sensitivity*group.delta).sum())
        checks.append(dict(date=date,vega_front=parallel[0],vega_second=parallel[1],parallel_error=err,skew_error=s_err,
                           quote_error=numerical,quote_relative=relative,delta_quote_front=day.fixed_quote[0],delta_quote_second=day.fixed_quote[1],
                           fixed_strike_front=day.fixed[0],fixed_strike_second=day.fixed[1],
                           quote_chain_front=chain[0],quote_chain_second=chain[1],
                           legacy_vega_front=row.vega_april_per_barrel*market.barrels,
                           legacy_vega_second=row.vega_may_per_barrel*market.barrels))
        days.append(day)
    checked=pd.DataFrame(checks)
    checked.to_csv(OUT/"jacobians_daily.csv",index=False)
    pd.DataFrame(leg_rows).to_csv(OUT/"effective_nodes.csv",index=False)
    basis=basis_values(days)
    basis.to_csv(OUT/"observed_basis.csv",index=False)
    results,detail,failures=replay(days,book,fut,growth,modes=modes)
    base=results["baseline"]
    pinned=pd.read_csv(AUDIT.parent/"futures_overlay"/"benchmark_daily.csv",index_col="date",parse_dates=True)
    np.testing.assert_allclose(base.hedged_pnl,pinned.hedged_pnl,atol=2e-7,rtol=0.)
    baseline_details=detail["baseline"][0]
    np.testing.assert_allclose(baseline_details.options_pnl,book.options_pnl,atol=2e-7,rtol=0.)
    np.testing.assert_allclose(baseline_details.option_execution_pnl,book.option_execution_pnl,atol=2e-7,rtol=0.)
    summary=dict(failed=failures,strategies={},execution_stresses={})
    stresses=[]
    days_left=(market.dates[-1]-book.index).days
    for mode,r in results.items():
        d,positions=detail[mode]
        common=np.where(d.model_marks.gt(0)|baseline_details.model_marks.gt(0),"some_model_on_either","both_observed")
        summary["strategies"][mode]=metrics(base,r,d,common,days_left,market.lot)
        r.join(d,rsuffix="_options").to_csv(OUT/f"daily_{mode}.csv")
        tick_records=[]
        for i,(pos,_) in enumerate(positions):
            for ticker,quantity in pos.items():
                source=days[i].mark(ticker)[1]
                tick_records.append((days[i].date,ticker,quantity,source))
        pd.DataFrame(tick_records,columns=["date","ticker","quantity","mark_source"]).to_csv(OUT/f"held_{mode}.csv",index=False)
        for i in (0,25,50,75,100,125,150,175,200,225,250,275):
            positions_today=positions[i][0]
            futures_today=r[["front","second"]].iloc[i].to_numpy()
            stresses.extend(days[i].stress(positions_today,futures_today,mode))
    pd.DataFrame(stresses).to_csv(OUT/"synthetic_stress.csv",index=False)
    for c,group in basis.groupby("contract"):
        x,y=group.peer_change.to_numpy(),group.own_change.to_numpy()
        summary.setdefault("observed_basis",{})[c]=dict(n=len(group),own_rms=float(np.mean(y*y)**.5),
            basis_rms=float(np.mean((y-x)**2)**.5),beta=float(x@y/(x@x)),correlation=float(np.corrcoef(x,y)[0,1]))
    def save():
        (OUT/"summary.json").write_text(json.dumps(summary,indent=2,default=lambda v:v.item()),encoding="utf-8")
    save()
    if args.execution_stress:
        for name,w,blackout in (("wide2x",2.,0),("option_and_future_blackout1in5",1.,5),("combined",2.,5)):
            attempts,logs,errors=replay(days,book,fut,growth,w,blackout,modes)
            b=attempts["baseline"]
            summary["execution_stresses"][name]=dict(failed=errors,
                paired={mode:compare(b.hedged_pnl,r.hedged_pnl) for mode,r in attempts.items()},
                blocked={mode:int(o.blocked.gt(0).sum()) for mode,(o,_) in logs.items()})
            save()
    print("Completed vega replay",flush=True)


if __name__=="__main__":
    main()






