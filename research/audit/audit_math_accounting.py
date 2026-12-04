
"""Independent computations. Run in the extracted audit directory."""
import json
import os
from dataclasses import replace
from math import exp, expm1, fsum, log, log1p, sqrt
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import ndtr

from experiments.benchmark_robustness import submission
from config import TRAIN
from main import load_market
from pricing.make_collar_pricer_mm import make_collar_pricer_mm
from sensitivities.price_deltas_vegas import price_deltas_vegas

ROOT = Path(os.environ["HEDGE_AUDIT_INPUT"])
XLS = ROOT / "COJ21_COZ22_historical_series.xlsx"
PARQUET = ROOT / "unpivoted_bid_offer_train_clean.parquet"
SOFR = Path("data/SOFR.csv")
CFG = replace(TRAIN, excel=XLS, parquet=PARQUET, sofr=SOFR)

def black(f, k, sd, kind):
    if min(f,k,sd) <= 0:
        return max(0., f-k if kind == "Call" else k-f)
    d = log(f/k)/sd
    if kind == "Call":
        return f*ndtr(d+sd/2)-k*ndtr(d-sd/2)
    return k*ndtr(-d+sd/2)-f*ndtr(-d-sd/2)

def iv(row, days=None):
    f,k,v,n = row.underlying_settlement,row.strike,row.settlement_price,row.option_type
    t = sqrt((row.time_to_expiry_days if days is None else days)/365)
    return brentq(lambda sd: black(f,k,sd,n)-v, 0., 32.) / t

def pchip(x, curve):
    k,y = np.array(curve["K"]), np.array(curve["IV"])
    if x <= k[0] or len(k)==1:
        return y[0]
    if x >= k[-1]:
        return y[-1]
    h = np.diff(k)
    m = np.diff(y)/h
    slopes = np.zeros(len(k))
    if len(k)==2:
        slopes[:] = m[0]
    else:
        for i in range(1,len(k)-1):
            if m[i-1]*m[i]>0:
                a,b=2*h[i]+h[i-1],h[i]+2*h[i-1]
                slopes[i] = (a+b)/(a/m[i-1]+b/m[i])
        for i,j,s in ((0,1,1),(-1,-2,-1)):
            d=((2*h[i]+h[j])*m[i]-h[i]*m[j])/(h[i]+h[j])
            if d*m[i] <= 0:
                d=0.
            elif m[i]*m[j]<0 and abs(d)>3*abs(m[i]):
                d=3*m[i]
            slopes[0 if s==1 else -1] = d
    i=int(np.searchsorted(k,x)-1)
    u=(x-k[i])/h[i]
    return ((2*u**3-3*u**2+1)*y[i]+(-2*u**3+3*u**2)*y[i+1]+
            (u**3-2*u**2+u)*h[i]*slopes[i]+(u**3-u**2)*h[i]*slopes[i+1])

def state(name, observed, times, legs, forwards, curves, rho, strikes, df=1.):
    return dict(name=name, observed=np.array(observed), times=np.array(times), legs=np.array(legs,dtype=int),
                forwards=np.array(forwards), curves=curves, rho=rho, strikes=strikes, df=df)

def from_tape(day,kp, schedule, spot, smiles, tape):
    passed = schedule[schedule.date.le(day)]
    pending = schedule[schedule.date.gt(day)]
    contracts=("COJ21","COK21")
    known=[spot[(r.date,r.future_ticker)] for r in passed.itertuples()]
    refs = [spot[(day,c)] for c in contracts]
    legs = [contracts.index(c) for c in pending.future_ticker]
    curves=[]
    for i,c in enumerate(contracts):
        if i not in legs:
            curves.append({"K":[1.],"IV":[0.]})
            continue
        key = max(d for d in smiles[c] if d <= day)
        points = smiles[c][key]
        curves.append({"K":np.array(points["K"])*refs[i]/spot[(key,c)],"IV":points["IV"]})
    return state(str(day.date()), known, (pd.DatetimeIndex(pending.date)-day).days/365,
                 legs, refs, curves, tape.at[day,"rho"], (kp,78.),tape.at[day,"discount_factor"])

def option(s, kind, i, forwards, ivshift=(0.,0.), brownian=None):
    past,times,legs=s["observed"],s["times"],s["legs"]
    N=len(past)+len(times)
    k=s["strikes"][i]
    if not len(times):
        return s["df"]*black(float(past.mean()),k,0.,kind)
    k=(N*k-past.sum())/len(times)
    f=forwards[legs]
    vol=np.array([pchip(ref*k/f.mean(),curve)+bump for ref,curve,bump
                  in zip(s["forwards"],s["curves"],ivshift)])[legs] if k>0 else np.zeros(len(legs))
    covlog=np.minimum.outer(times,times)*np.outer(vol,vol)*np.where(
        legs[:,None]==legs,1.,s["rho"])
    weight=s["df"]*len(times)/N
    if brownian is None:
        # Sum raw cross moments, independently from the production covariance formula.
        E2=np.sum(np.outer(f,f)*np.exp(covlog))/len(times)**2
        std2=log(E2/(f.mean()**2))
        if abs(std2) < 1e-8:
            cov = fsum(float(f[i]*f[j])*expm1(float(covlog[i,j]))
                       for i in range(len(f)) for j in range(len(f))) / len(f)**2
            std2=log1p(max(0.,cov)/f.mean()**2)
        return weight*black(f.mean(),k,sqrt(max(std2,0.)),kind)
    eta=-.5*vol**2*times+brownian*vol
    avg=(np.exp(eta)@f)/len(times)
    geometric=np.exp((np.log(f)+eta).mean(axis=-1))
    geom_var=float(covlog.mean())
    geom_forward=exp(float((np.log(f)-.5*vol**2*times).mean())+.5*geom_var)
    scalar=1 if kind=="Call" else -1
    payoff=np.maximum(scalar*(avg-k),0.)
    geom=np.maximum(scalar*(geometric-k),0.)
    # Geometric option of remaining average as an exact control variate.
    return weight*(payoff-geom+black(geom_forward,k,sqrt(max(geom_var,0.)),kind))

def price(s,forwards,ivshift=(0.,0.),brownian=None):
    return option(s,"Put",0,forwards,ivshift,brownian)-option(s,"Call",1,forwards,ivshift,brownian)

def base(s, vshift=(0.,0.)):
    f,curves=s["forwards"],s["curves"]
    settings=dict(Kp=s["strikes"][0], Kc=s["strikes"][1], DF=s["df"], correlation=s["rho"])
    m=[(f[i],{"K":curves[i]["K"],"IV":np.array(curves[i]["IV"])+vshift[i]}) for i in range(2)]
    return make_collar_pricer_mm(s["observed"],s["legs"]==0,np.diff(s["times"],prepend=0.),*m,settings)

def mc_checks(states):
    checks={}
    for n,s in enumerate(states):
        paths=100_000
        # The path generator uses independent time increments and two Brownian factors.
        rng=np.random.default_rng(36277+n)
        z=rng.standard_normal((paths,len(s["times"]),2))
        rho=s["rho"]
        z[:,:,1]=rho*z[:,:,0]+sqrt(1-rho*rho)*z[:,:,1]
        w=np.take_along_axis(np.cumsum(z*np.sqrt(np.diff(s["times"],prepend=0.))[None,:,None],axis=1),
                             s["legs"][None,:,None],axis=2).squeeze(axis=2)
        f=s["forwards"]
        pricer=base(s)
        val=price(s,f)
        np.testing.assert_allclose(pricer(*f),val,atol=2e-8,rtol=0.)
        rows={}
        def compare(label, oracle, implemented, mc_pair):
            vals=.5*(mc_pair(w)+mc_pair(-w))
            stat=float(vals.mean())
            se=float(vals.std(ddof=1)/sqrt(paths))
            np.testing.assert_allclose(oracle,implemented,atol=1e-6,rtol=1e-6)
            rows[label]=[float(implemented),stat,se,float(implemented-stat)]
        compare("price",val,pricer(*f),lambda b:price(s,f,brownian=b))
        for i in range(2):
            h=f[i]*1e-4
            side=np.eye(2)[i]*h
            oracle=(price(s,f+side)-price(s,f-side))/(2*h)
            implemented=(pricer(*(f+side))-pricer(*(f-side)))/(2*h)
            compare(f"delta_{i}",oracle,implemented,
                    lambda b:(price(s,f+side,brownian=b)-price(s,f-side,brownian=b))/(2*h))
            bump=np.eye(2)[i]*1e-4
            compare(f"vega_{i}",(price(s,f,bump)-val)/1e-4,(base(s,bump)(*f)-pricer(*f))/1e-4,
                    lambda b:(price(s,f,bump,b)-price(s,f,brownian=b))/1e-4)
            rows[f"bump_stability_{i}"]=[]
            for ratio in (.1,10.):
                side=np.eye(2)[i]*h*ratio
                other=(pricer(*(f+side))-pricer(*(f-side)))/(2*h*ratio)
                bshift=bump*ratio
                other_vega=(base(s,bshift)(*f)-pricer(*f))/(1e-4*ratio)
                rows[f"bump_stability_{i}"].append([ratio,float(other-implemented),
                        float(other_vega-rows[f"vega_{i}"][0])])
        checks[s["name"]]=rows
        print("MC",s["name"],rows["price"],flush=True)
    return checks

def independent_cash(tape, euro_opts, xls):
    quotes=pd.read_parquet(PARQUET)
    quotes=quotes.loc[quotes.date.le(tape.index[-1])]
    raw=quotes.set_index(["date","option_ticker"])
    metadata=quotes.drop_duplicates("option_ticker",keep="first").set_index("option_ticker")
    front=pd.read_excel(XLS,sheet_name="COJ21").set_index("date").loc[:tape.index[-1]]
    second = (quotes[quotes.actual_underlying_ticker.eq("COK21")].groupby("date")
              [["underlying_settlement","underlying_bid","underlying_ask"]].first())
    held_names=("put","call","may_put","may_call")
    previous,prev_marks={},{}
    old_q,old_f=0,0.
    bank=0.
    prior_day=tape.index[0]
    P=[]
    used_model=0
    spot={**{(d,"COJ21"):r.settlement for d,r in front.iterrows()},
          **{(d,"COK21"):r.underlying_settlement for d,r in second.iterrows()}}
    rates=(pd.read_csv(SOFR,parse_dates=["observation_date"],na_values=".")
           .dropna().set_index("observation_date")["SOFR"].sort_index()/100)
    for day, line in tape.iterrows():
        held={line[f"held_{s}_ticker"]:line[f"held_{s}_quantity"] for s in held_names
              if pd.notna(line[f"held_{s}_ticker"])}
        marks={}
        option_vm,option_exec=0.,0.
        for ticker in held.keys()|previous.keys():
            q=held.get(ticker,0)
            q0=previous.get(ticker,0)
            market=raw.loc[(day,ticker)] if (day,ticker) in raw.index else None
            if market is not None and np.isfinite(market.settlement_price) and market.settlement_price>=0:
                mark=market.settlement_price
            else:
                used_model+=1
                info=metadata.loc[ticker]
                peers=euro_opts[day]
                peers=peers.loc[(peers.actual_underlying_ticker == info.actual_underlying_ticker)&
                                (peers.expiration == info.expiration)&(peers.option_ticker != ticker)]
                days=(info.expiration-day).days
                nodes=[]
                for peer in peers.itertuples():
                    try:
                        v=iv(peer,days)
                    except ValueError:
                        continue
                    if v>0:
                        nodes.append((peer.strike,v))
                ivs=pd.DataFrame(nodes,columns=["K","IV"]).groupby("K").IV.mean().sort_index()
                f=spot.get((day,info.actual_underlying_ticker),peers.iloc[0].underlying_settlement)
                mark=black(f,info.strike,sqrt(days/365)*np.interp(info.strike,ivs.index,ivs),info.option_type)
            marks[ticker]=mark
            if q0:
                option_vm+=q0*(mark-prev_marks[ticker])*1000
            if q!=q0:
                side=market.option_ask if q>q0 else market.option_bid
                option_exec+=(q-q0)*1000*(mark-side)
        f=second.loc[day]
        q=int(line.second)
        future_vm=old_q*(f.underlying_settlement-old_f)*1000
        future_exec=0 if q==old_q else ((q-old_q)*1000*(f.underlying_settlement-
                    (f.underlying_ask if q>old_q else f.underlying_bid)))
        growth=1.
        left=prior_day
        while left<day:
            rate_day=rates.index[rates.index<=left][-1]
            following=rates.index[rates.index>rate_day][0]
            right=min(day,following)
            growth*=(1+rates[rate_day]*(right-rate_day).days/360)/(1+rates[rate_day]*(left-rate_day).days/360)
            left=right
        interest=bank*(growth-1.)
        bank+=option_vm+option_exec+future_vm+future_exec+interest
        P.append([option_vm,option_exec,future_vm,future_exec,interest,bank])
        prior_day,previous,prev_marks=day,held,marks
        old_q,old_f=q,f.underlying_settlement
    cols=["options_pnl","option_execution_pnl","futures_pnl","execution_pnl","interest_pnl","cash"]
    frame=pd.DataFrame(P,columns=cols,index=tape.index)
    error=(frame-tape[cols]).abs().max()
    np.testing.assert_allclose(frame,tape[cols],atol=1e-4,rtol=0.)
    return error.to_dict(),used_model,spot,frame

if __name__=="__main__":
    warnings.filterwarnings("ignore",category=RuntimeWarning)
    tape=pd.read_csv("replay_normal/submission_daily.csv",index_col="date",parse_dates=True,low_memory=False)
    from unittest.mock import patch
    with patch("main.fixing_schedule",submission.annex_b):
        args,kw=load_market(CFG)
    settings,smiles=args[1],args[3]
    euro={d: rows for d,rows in kw["calibration_quotes"].groupby("date")}
    errors,used,spot,reconciled=independent_cash(tape,euro,XLS)
    states=[from_tape(day,settings["Kp"],settings["schedule"],spot,smiles,tape)
            for day in pd.to_datetime(["2020-01-06","2020-04-21","2021-02-19","2021-02-25"])]
    flat=lambda iv: {"K":[1.],"IV":[iv]}
    strong=lambda f: {"K":[.65*f,.90*f,1.05*f,1.40*f],"IV":[.98,.59,.35,.30]}
    times=np.linspace(450/365,480/365,21)
    legs=[0]*19+[1]*2
    states.extend([
        state("long_skew",[],times,legs,[71.,87.],[strong(71.),strong(87.)],.999999,(65.,78.),.96),
        state("long_negative_high_iv",[],times,legs,[65.,93.],[flat(1.05),flat(.98)],-.999999,(65.,78.),.96),
        state("balanced_near_singular",[],[1e-4,1e-4],[0,1],[78.,78.],[flat(.20),flat(.20)],-.999999,(78.,80.)),
        state("almost_deterministic",[78.]*19,[1/365],[1],[78.,78.],[flat(1e-9),flat(1e-9)],.9999,(78.,81.)),
        state("residual_strike_negative",[500.]*18,[1/365,2/365],[0,1],[72.,76.],[flat(.4),flat(.2)],-.85,(60.,78.)),
    ])
    cutoff=tape.index[-1]
    final=price_deltas_vegas(cutoff,"mm",dict(settings,DF=1.),args[2],{})
    fixing=np.mean([spot[(r.date,r.future_ticker)] for r in settings["schedule"].itertuples()])
    assert final==(max(settings["Kp"]-fixing,0)-max(fixing-78.,0),0.,0.,0.,0.)
    reconstructed=reconciled.cash.diff().fillna(reconciled.cash.iloc[0])+tape.collar_value_usd.diff().fillna(
        tape.collar_value_usd.iloc[0])
    mse=float(np.dot(reconstructed.to_numpy(),reconstructed.to_numpy())/len(tape))
    out=dict(ledger_errors=errors,independent_mse=mse,max_pnl_error=float(abs(reconstructed-tape.hedged_pnl).max()),
             model_marks=used,model_days=int(tape.model_option_marks.gt(0).sum()),first_pnl=float(tape.hedged_pnl.iloc[0]),
             inception_squared_share=float(tape.hedged_pnl.iloc[0]**2/(len(tape)*mse)),
             mse_ex_first=float(tape.hedged_pnl.iloc[1:].pow(2).mean()), realized_fixing=float(fixing),
             terminal=final, mc=mc_checks(states))
    Path("audit_math_accounting.json").write_text(json.dumps(out,indent=2,allow_nan=False),encoding="utf-8")

