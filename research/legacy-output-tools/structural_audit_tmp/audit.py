import json
from pathlib import Path
from dataclasses import replace
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import lsq_linear
from main import load_market
from config import TRAIN
from backtest.backtesting import prepare_day,evaluate_option
from backtest.pnl_attribution import collar_snapshot,option_snapshot
from backtest.option_marks import mark_option
from preprocessing.market_inputs import SmileResolver
from preprocessing.options import filter_option_quotes
from models.black76 import black_76
from sensitivities.collar_leg_sensitivities import collar_leg_sensitivities

out=Path("output/structural_audit_tmp")
root=Path("output/pnl_diagnostics/put_call")
f=pd.read_csv(root/"daily_backtest.csv",parse_dates=["date"]).set_index("date")
selection=pd.read_csv("output/option_selection/legacy/daily_backtest.csv",parse_dates=["date"]).set_index("date")
for col in selection.filter(regex="^residual_vega_.*_leg$"): f[col]=selection[col]
detail=pd.read_csv(root/"attribution_options.csv",parse_dates=["date","expiration"])
matrix=pd.read_csv(root/"attribution_second_moments.csv",index_col=0)
valid=f.hedged_pnl.notna()
pnl=f.loc[valid,"hedged_pnl"]
mse=pnl.pow(2).mean()
def ms(x):return float(np.mean(np.asarray(x)**2))
def rms(x):return ms(x)**.5
def met(x):
    x=pd.Series(x).dropna()
    return dict(n=len(x),mean_abs=x.abs().mean(),rms=rms(x),max_abs=x.abs().max())
data={}
def log(name,x):
    data[name]=x
    print(name,json.dumps(x,default=str),flush=True)

log("archive",dict(sessions=len(f),valid=len(pnl),mse=mse,sum_pnl_sq=float(pnl.pow(2).sum()),
  omit_issue_mse=ms(pnl.iloc[1:]),opening=pnl.iloc[0],opening_frac=pnl.iloc[0]**2/pnl.pow(2).sum(),
  opening_cost_a=f.execution_pnl.iloc[0],opening_cost_o=f.option_execution_pnl.iloc[0],
  cash_final=f.cash.iloc[-1],V_final=f.portfolio_value.iloc[-1],payoff_bbl=f.collar_value_per_barrel.iloc[-1],
  unpriced=f.loc[~valid].index.strftime("%Y-%m-%d").tolist(),positions=f.filter(regex="^held_.*quantity|^position_").iloc[-1].to_dict(),
  no_execution_mse=ms((f.hedged_pnl-f.execution_pnl-f.option_execution_pnl)[valid]),
  no_funding_mse=ms((f.hedged_pnl-f.interest_pnl)[valid]),
  costs_futures=f.execution_pnl.sum(),costs_options=f.option_execution_pnl.sum(),funding=f.interest_pnl.sum()))
log("second_moments",{k:dict(diagonal=float(matrix.loc[k,k]),row=float(matrix.loc[k].sum()),share=float(matrix.loc[k].sum()/mse)) for k in matrix.index})
log("cross",sorted([(a,b,float(2*matrix.loc[a,b])) for i,a in enumerate(matrix.index) for b in matrix.index[i+1:]],
   key=lambda x:abs(x[2]),reverse=True)[:11])
log("support",f.filter(regex="^smile_.*_source$|^.*_status$|^held_.*mark_source$|valuation_issue").apply(lambda x:x.value_counts().to_dict()).to_dict())
log("residual", {col:met(f[col]/(100 if "vega" in col else 1))
   for col in ["residual_delta_april","residual_delta_may","residual_vega_put_leg","residual_vega_call_leg","residual_vega_may_leg",
               "risk_pre_delta_april","risk_post_delta_april","risk_pre_delta_may","risk_post_delta_may"]})
legs=("put","call","may")
option_types={"put":"Put","call":"Call"}
for leg in legs:
    held=f[f"held_{leg}_quantity"].ne(0)
    residual=f[f"residual_vega_{leg}_leg"]/100
    stale=f[f"{leg}_stale_sessions"].gt(0)
    log("liquidity_"+leg,dict(status_counts=f.loc[held,f"{leg}_status"].value_counts().to_dict(),
      active=int(held.sum()),stale=int(stale.sum()),stale_resid=met(residual[held&stale]),
      quoted_resid=met(residual[held&~stale]),rejected=f[f"{leg}_execution_rejected"].value_counts().to_dict(),
      mark_old=detail.loc[detail.leg.eq(leg),"current_mark_source"].value_counts().to_dict(),
      held_names=f.loc[held,f"held_{leg}_ticker"].value_counts().head(8).to_dict()))
print("Loading training",flush=True)
market,kwargs=load_market(TRAIN)
dates,settings,spot,smiles,quotes=market
raw=kwargs["market_quotes"]
contracts=settings["contracts"]
B,L=kwargs["barrels"],kwargs["lot_size"]
resolver=SmileResolver(spot,smiles,sessions=kwargs["smile_sessions"],quotes=raw,contracts=contracts)
front=spot.settlement.unstack().reindex(index=dates,columns=contracts)
increments=front.diff().fillna(0.)
future_pnl=pd.DataFrame({leg:f[f"position_{leg}"].shift(fill_value=0)*L*increments[c] for leg,c in zip(("april","may"),contracts)})
detail["real_pnl"]=detail.lots_t_minus_1*L*(detail.current_mark-detail.previous_mark)
option_pnl=detail.pivot_table(index="date",columns="leg",values="real_pnl",aggfunc="sum").reindex(dates,fill_value=0).fillna(0)
for k,series in (("future_error",future_pnl.sum(axis=1)-f.futures_pnl),("option_error",option_pnl.sum(axis=1)-f.options_pnl),
    ("cash_error",f.cash.diff().fillna(f.cash.iloc[0])-f[["futures_pnl","options_pnl","execution_pnl","option_execution_pnl","interest_pnl"]].sum(axis=1)),
    ("interest_error",f.interest_pnl-f.cash.shift(fill_value=0)*(kwargs["sofr"].cash_growth-1))):
    log(k,float(series.abs().max()))
observed=settings["schedule"]
fix=[spot.at[(r.date,r.future_ticker),"settlement"] for r in observed.itertuples()]
log("contract",dict(settings={k:str(v) for k,v in settings.items() if k!="schedule"},fixing_counts=observed.future_ticker.value_counts().to_dict(),
    average=np.mean(fix),first=observed.iloc[0].date,roll=observed.loc[observed.future_ticker.eq(contracts[1]),"date"].iloc[0],
    first_mm=f.collar_value_per_barrel.iloc[0],final=observed.date.iloc[-1],
    sofr_interest=f.interest_pnl.sum(),covered_delta_futures_terms=future_pnl.abs().sum().to_dict()))

groups={d:rows for d,rows in quotes.groupby("date",sort=False)}
tape={d:rows for d,rows in raw.groupby("date",sort=False)}
lookup=raw.drop_duplicates("option_ticker").set_index("option_ticker",drop=False)
derived={}
states={}
for t in dates:
    _, s, _ = prepare_day(t,settings,spot,None,kwargs["sofr"],kwargs["payment_date"])
    s.update(smile_resolver=resolver,smile_decisions={})
    if bool(f.at[t,"collar_valuation_unsupported"]):continue
    derived[t]=collar_leg_sensitivities(t,s,spot,smiles)
    states[t]=collar_snapshot(t,s,spot,True)
log("mm_path_max_error",max(abs(states[t].value(settings)-f.at[t,"collar_value_per_barrel"]) for t in states))
empty=quotes.iloc[:0]
marks={}
def read_mark(t, ticker):
    key=(t,ticker)
    if key not in marks:
        row=lookup.loc[ticker]
        try:
            mark,greek=mark_option(t,row,groups.get(t,empty),tape.get(t,empty),spot)
            g=evaluate_option(t,greek,spot,quotes) if greek is not None else (np.nan,np.nan)
        except (ValueError, KeyError, IndexError):
            return None
        marks[key]=(mark,greek,g)
    return marks[key]

X=pd.concat([future_pnl.add_prefix("future_"),option_pnl.add_prefix("option_")],axis=1).loc[valid]
payout=f.loc[valid,"collar_pnl"]
costs=f.loc[valid,["execution_pnl","option_execution_pnl","interest_pnl"]].sum(axis=1)
assert np.allclose(payout+X.sum(axis=1)+costs,pnl,atol=1e-6,rtol=0.)
def project(y,xx,cap=None):
    a=xx.to_numpy(dtype=float)
    b=y.to_numpy(dtype=float)
    scale=np.sqrt(np.mean(a*a,axis=0))
    keep=scale>0
    z=a[:,keep]/scale[keep]
    if cap is None:beta=np.linalg.lstsq(z,-b,rcond=None)[0]/scale[keep]
    else:
        bound=cap*scale[keep]
        beta=lsq_linear(z,-b,bounds=(-bound,bound),tol=1e-12).x/scale[keep]
    return dict(n=len(b),mse=ms(b+a[:,keep]@beta),reference_mse=ms(b),corrections=dict(zip(xx.columns[keep],beta)),
                rank=int(np.linalg.matrix_rank(z)),singular_values=np.linalg.svd(z,compute_uv=False).tolist())
log("oracle_scaling_actual",project(pnl,X))
log("oracle_scaling_cap25",project(pnl,X,.25))
log("oracle_future_only_with_reference_costs",project(payout+costs,X[["future_april","future_may"]]))
log("oracle_same_position_profiles_no_costs",project(payout+X.sum(axis=1),X))
log("oracle_future_gross_move_columns",project(pnl,increments.loc[valid]*L))

neutral=pd.DataFrame(0.,index=dates,columns=legs)
basis=[]
sticky_shift=pd.Series(0.,index=dates)
for r in detail.itertuples(index=False):
    i=dates.get_loc(r.date)
    t0,t=dates[i-1],r.date
    y0,y1=read_mark(t0,r.ticker),read_mark(t,r.ticker)
    if y0 is None or y0[1] is None or r.underlying not in contracts:
        neutral.loc[r.date,r.leg]=np.nan
        continue
    f0,f1=front.loc[[t0,t],r.underlying]
    neutral.at[r.date,r.leg]+=r.real_pnl-r.lots_t_minus_1*L*y0[2][0]*(f1-f0)
    if t0 not in states or t not in states or y1 is None or y1[1] is None:continue
    ci=contracts.index(r.underlying)
    curr=states[t].smiles[ci];old=states[t0].smiles[ci]
    if curr is None or old is None:continue
    k=float(y0[0].strike)
    dmove=np.interp(k/f1,old.moneyness,old.iv)-np.interp(k/f0,old.moneyness,old.iv)
    # Reallocate the old smile transport between futures and shape, keeping endpoint P&L fixed.
    start=option_snapshot(t0,y0[0],y0[1],groups.get(t0,empty),spot)
    horizon=start.time(t)
    if np.isfinite(start.iv) and start.iv+dmove>0:
        sticky_shift.loc[t]+=L*r.lots_t_minus_1*(start.price(f1,horizon,start.iv+dmove)-start.price(f1,horizon,start.iv))
    if r.leg not in ("put","call"):continue
    m0=derived[t0][r.leg].get("moneyness");m1=derived[t][r.leg].get("moneyness")
    if not m0 or not m1:continue
    iv0,iv1=float(y0[1].mark_iv),float(y1[1].mark_iv)
    c0=np.interp(m0,old.moneyness,old.iv);c1=np.interp(m1,curr.moneyness,curr.iv)
    cmove=np.interp(m1,old.moneyness,old.iv)-c0
    basis.append(dict(date=t,leg=r.leg,source0=y0[0].mark_source,source1=y1[0].mark_source,
          iv0=iv0,ivc0=c0,dhedge=iv1-iv0,dcollar=c1-c0,dhedge_transport=iv1-iv0-dmove,dcollar_transport=c1-c0-cmove,
          moneyness_gap=np.log(k/(m0*f0)),rel_f=np.log(f1/f0),days=(r.expiration-t0).days,
          extrapolated=not(old.moneyness.min()<=m0<=old.moneyness.max() and curr.moneyness.min()<=m1<=curr.moneyness.max()),
          lower_k_roll=not np.isclose(old.moneyness.min()*f0,curr.moneyness.min()*f1),
          upper_k_roll=not np.isclose(old.moneyness.max()*f0,curr.moneyness.max()*f1)))
basis=pd.DataFrame(basis)
basis.to_csv(out/"iv_basis.csv",index=False)
for leg,b in basis.groupby("leg"):
    for label,q in [("all",b),("observed_only",b[b.source0.eq("settlement")&b.source1.eq("settlement")])]:
        if len(q)<3:continue
        output=dict(n=len(q),mean_abs_gap_IV=np.mean(abs(q.ivc0-q.iv0)),extrapolated=int(q.extrapolated.sum()),
                    mean_abs_log_moneyness_gap=q.moneyness_gap.abs().mean())
        for model,x,y in (("local",q.dhedge,q.dcollar),("net_transport",q.dhedge_transport,q.dcollar_transport)):
            fit=stats.linregress(x,y)
            output[model]=dict(beta=fit.slope,r2=fit.rvalue**2,rms_unit_beta=rms(y-x),
               rms_regression=rms(y-fit.intercept-fit.slope*x),rms_collar=rms(y))
        x=np.column_stack([np.ones(len(q)),q.dhedge]);y=q.dcollar.to_numpy()
        beta=np.linalg.lstsq(x,y,rcond=None)[0]
        u=x*(y-x@beta)[:,None];cov=u.T@u
        for lag in range(1,min(6,len(q))):
            c=u[lag:].T@u[:-lag];cov+=(1-lag/6)*(c+c.T)
        inv=np.linalg.inv(x.T@x)
        output["beta_HAC95"]=(beta[1]-1.96*np.sqrt((inv@cov@inv)[1,1]),beta[1]+1.96*np.sqrt((inv@cov@inv)[1,1]))
        vals=[stats.linregress(q.dhedge.iloc[i-60:i],q.dcollar.iloc[i-60:i]).slope for i in range(60,len(q)+1)]
        if vals:output["rolling_beta_quantiles"]=np.quantile(vals,[.1,.5,.9]).tolist()
        log("iv_"+leg+"_"+label,output)
    sample=b.set_index("date").join(f.hedged_pnl).dropna()
    log("conditional_"+leg,{m:{str(k):(len(x),ms(x.hedged_pnl)) for k,x in sample.groupby(m)}
                            for m in ("lower_k_roll","upper_k_roll","extrapolated")})
log("sticky_share",dict(reallocated=(sticky_shift.loc[valid]*pnl).mean()/mse,
     shape_revised_share=((f.loc[valid,"pnl_attr_smile_shape"]-sticky_shift.loc[valid])*pnl).mean()/mse))
Z=neutral.loc[valid]
mask=Z.notna().all(axis=1)
log("oracle_neutral_combined_constant",project(pnl[mask],Z[mask]))
log("oracle_neutral_combined_cap25",project(pnl[mask],Z[mask],.25))
log("oracle_neutral_by_quarter_hindsight",{str(k):project(pnl[mask].loc[g.index],g) for k,g in Z[mask].groupby(Z[mask].index.to_period("Q")) if (g.pow(2).sum()>0).any()})
neutral.to_csv(out/"delta_neutral_hedge_pnl.csv")

checks={"collar_delta":[],"collar_vega":[],"option_delta":[],"option_vega":[]}
for t,state in states.items():
    p=state.pricer(settings);fw=np.array(state.forwards)
    for i,leg in enumerate(("april","may")):
        d=fw[i]*1e-5;u,w=fw.copy(),fw.copy();u[i]+=d;w[i]-=d
        checks["collar_delta"].append((p(*u)-p(*w))/(2*d)-f.at[t,f"delta_{leg}"])
        if state.smiles[i] is None:continue
        values=[]
        for h in (1e-5,-1e-5):
            surfaces=list(state.smiles);surfaces[i]=replace(surfaces[i],iv=surfaces[i].iv+h)
            values.append(replace(state,smiles=tuple(surfaces)).value(settings))
        checks["collar_vega"].append((values[0]-values[1])/(2e-5)-f.at[t,f"vega_{leg}_per_barrel"])
for (t,ticker),(m,q,(d,v)) in marks.items():
    if q is None or m.actual_underlying_ticker not in contracts:continue
    future=front.at[t,m.actual_underlying_ticker]
    strike,T,iv=m.strike,(m.expiration-t).days/365,q.mark_iv
    h=1e-5*future;p=lambda F,sigma:black_76(F,strike,T,sigma,m.option_type)
    checks["option_delta"].append((p(future+h,iv)-p(future-h,iv))/(2*h)-d)
    if iv>1e-5:checks["option_vega"].append((p(future,iv+1e-5)-p(future,iv-1e-5))/(2e-5)-v)
log("bump_checks",{k:met(x) for k,x in checks.items()})

# Front smile three coordinates, fixed-moneyness grid supported by observed quotes.
rows=[]
grid=np.array([-.15,0.,.15])
def E(k):return np.array([1.,k/.15,(k/.15)**2])
for t,state in states.items():
    smile=state.smiles[0]
    if smile is None:continue
    k=np.log(smile.moneyness)
    nodes=np.interp(grid,k,smile.iv)
    if k.min()>grid.min() or k.max()<grid.max(): nodes[:]=np.nan
    cx=np.zeros(3);hvec=[];qty=[];quoted=[]
    for leg in ("put","call"):
        l=derived[t][leg];m=l.get("moneyness")
        if m:cx+=B*l["vegas"][0]*E(np.log(m))
        q=f.at[t,f"held_{leg}_quantity"]
        if not q:continue
        reading=read_mark(t,f.at[t,f"held_{leg}_ticker"])
        if reading is None or reading[1] is None:continue
        mark,gr,g=reading
        hvec.append(L*g[1]*E(np.log(mark.strike/state.forwards[0])))
        qty.append(q)
        quoted.append(mark.quote_date==t and np.isfinite(mark[["option_bid","option_ask"]].to_numpy(dtype=float)).all())
    H=np.array(hvec).reshape(-1,3).T
    residual=cx+H@np.array(qty)
    rows.append(dict(date=t,nodes=nodes,collar=cx,H=H,q=np.array(qty),residual=residual,quoted=all(quoted)))
R=pd.DataFrame(rows).set_index("date")
daily_grid=pd.DataFrame(list(R.nodes),index=R.index).reindex(dates)
changes=daily_grid.diff().dropna()
factors=pd.DataFrame(dict(level=changes[1],skew=(changes[2]-changes[0])/2,curvature=(changes[2]+changes[0])/2-changes[1]))
cov=factors.cov().to_numpy();eig,vec=np.linalg.eigh(cov)
S=np.sqrt(np.clip(eig,0,None))[:,None]*vec.T
exposures=np.array(list(R.residual))/100
log("shape_april_exposures",dict(shock_days=len(factors),shock_stdev=factors.std().to_dict(),
  rms_exposure_per_vol_point=np.sqrt(np.mean(exposures**2,axis=0)).tolist(),
  mean_abs_exposure_per_vol_point=np.mean(abs(exposures),axis=0).tolist()))
fits=[]
for t,r in R.iterrows():
    if len(r.q)!=2:continue
    z=S@r.collar;W=S@r.H;bound=.25*np.abs(r.q)
    joint=np.linalg.lstsq(W,-z,rcond=None)[0]
    local=lsq_linear(W,-S@r.residual,bounds=(-bound,bound),tol=1e-10).x
    fits.append((t,r.quoted,np.linalg.cond(W),np.linalg.norm(S@r.residual),np.linalg.norm(z+W@joint),
                 np.linalg.norm(S@r.residual+W@local),*(joint/r.q)))
D=pd.DataFrame(fits,columns=["date","both_quotes","condition","baseline","joint_unbounded","joint_25pct","put_ratio","call_ratio"])
D.to_csv(out/"shape_joint_diagnostic.csv",index=False)
for label,sample in [("all",D),("quoted",D[D.both_quotes])]:
    log("shape_joint_"+label,dict(n=len(sample),rms={k:rms(sample[k]) for k in ("baseline","joint_unbounded","joint_25pct")},
      condition=sample.condition.quantile([.1,.5,.9]).to_dict(),put_ratio=sample.put_ratio.quantile([.1,.5,.9]).to_dict(),
      call_ratio=sample.call_ratio.quantile([.1,.5,.9]).to_dict()))
 
trad=filter_option_quotes(raw)
trad=trad.loc[trad.actual_underlying_ticker.eq(contracts[0]) & ((trad.expiration-trad.date).dt.days>=30)]
for leg,kind in option_types.items():
    eligible=f[f"target_{leg}_strike"].dropna().rename("target").reset_index()
    ch=trad[trad.option_type.eq(kind)].merge(eligible,on="date")
    groups=ch.groupby("date").strike.nunique().reindex(eligible.date,fill_value=0)
    narrow=ch[ch.strike.div(ch.target).between(.95,1.05)].groupby("date").strike.nunique().reindex(eligible.date,fill_value=0)
    log("universe_"+leg,dict(days=len(narrow),zero=int(narrow.eq(0).sum()),one=int(narrow.eq(1).sum()),
            two_plus=int(narrow.ge(2).sum()),wider_two_plus=int(groups.ge(2).sum())))
(out/"audit.json").write_text(json.dumps(data,default=str,indent=2))
print("Done",flush=True)
