"""Reconcile the same booked P&L in IV and tradable-price coordinates."""
import json

import numpy as np
import pandas as pd

from experiments.futures_overlay.archive import AUDIT, TrainingMarket, black_76
from experiments.futures_overlay.run import held
from experiments.incremental_hedging.interpolation import frozen_inputs
from experiments.vega_overlay.risk import Risk, calibration
from scipy.special import ndtr
from .submission import OUT


def black_calls(f,k,t,iv):
    w=iv*np.sqrt(t)
    a=np.log(f/k)/w+w/2
    return f*ndtr(a)-k*ndtr(a-w)


def quote_transfer(previous,current,forwards,contracts):
    old=previous.set_index("option_ticker")
    new=current.set_index("option_ticker")
    matched=old.join(new[["settlement_price","expiration","actual_underlying_ticker","strike"]],rsuffix="_new",how="inner")
    matched=matched.loc[matched.expiration.eq(matched.expiration_new)&matched.strike.eq(matched.strike_new)
                      &matched.actual_underlying_ticker.eq(matched.actual_underlying_ticker_new)
                      &matched.vega.gt(.01)&matched.quote_sensitivity.ne(0)]
    matched=matched.copy()
    if matched.empty:
        return 0.,0.,0.,0
    f=matched.underlying_settlement.to_numpy()
    k=matched.strike.to_numpy()
    t=matched.time_to_expiry_days.to_numpy()/365
    a=matched.iv.to_numpy()
    move=matched.actual_underlying_ticker.map(dict(zip(contracts,forwards))).to_numpy()
    x=black_calls(f+move,k,t,a)-black_calls(f,k,t,a)-np.where(matched.option_type.eq("Put"),move,0.)
    g=matched.quote_sensitivity.to_numpy()
    change=matched.settlement_price_new-matched.settlement_price
    mass=matched.vega_allocated.abs().sum()
    return float(g@x),float(g@change),float(mass),len(matched)


def actual_option_components(market,date,previous_book):
    observed,modeled,fpart,ivpart,timepart,positions=0.,0.,0.,0.,0.,0
    for ticker,option,previous_source in previous_book:
        mark,_,forward,time,iv=market.mark(date,ticker)
        p=lambda f,t,s:black_76(f,option.strike,t,s,option.kind)
        a=p(option.forward,option.time,option.iv)
        b=p(option.forward,time,option.iv)
        c=p(forward,time,option.iv)
        d=p(forward,time,iv)
        scale=option.lots*option.lot_size
        mg=scale*(mark.settlement_price-option.mark)
        timepart+=scale*(b-a)
        fpart+=scale*(c-b)
        ivpart+=scale*(d-c)
        if previous_source==mark.mark_source=="settlement":
            observed+=mg
        else:
            modeled+=mg
            positions+=1
    return dict(observed=observed,modeled=modeled,option_futures=fpart,option_iv=ivpart,option_theta=timepart,model_positions=positions)


def surface_moves(previous,current,prior_book,market,date):
    """IV changes at yesterday's fixed moneyness, same expiry and within both observed grids."""
    facts=[]
    for underlying in market.contracts:
        older=previous.loc[previous.actual_underlying_ticker.eq(underlying)]
        newer=current.loc[current.actual_underlying_ticker.eq(underlying)]
        expiries=older.expiration.unique()
        if len(expiries)!=1 or len(newer.expiration.unique())!=1 or newer.expiration.iloc[0]!=expiries[0]:
            continue
        F0=float(older.underlying_settlement.median())
        F1=float(newer.underlying_settlement.median())
        c0=older.groupby("strike").iv.mean()
        c1=newer.groupby("strike").iv.mean()
        k0=c0.index.to_numpy()/F0
        k1=c1.index.to_numpy()/F1
        slots=("target_put_strike","target_call_strike") if underlying==market.contracts[0] else ("target_may_put_strike","target_may_call_strike")
        get=[1.,*(prior_book[s]/F0 for s in slots)]
        for label,s in zip(("atm","put","call"),get):
            if not np.isfinite(s) or s<max(k0.min(),k1.min()) or s>min(k0.max(),k1.max()):
                continue
            value=float(np.interp(s,k1,c1)-np.interp(s,k0,c0))
            facts.append(dict(date=date,underlying=underlying,component=label,move_price=np.log(F1/F0),move_iv=value))
    return facts


def second_moments(parts):
    matrix=parts.T@parts/len(parts)
    return matrix


def cross(a,b):
    return float(2*np.mean(np.asarray(a)*np.asarray(b)))


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    m=TrainingMarket()
    native,base,fut,_,_=frozen_inputs(m)
    original=pd.read_csv(AUDIT.parent/"futures_overlay"/"attribution_sticky_moneyness_0.00.csv",index_col="date",parse_dates=True)
    np.testing.assert_allclose(original.sum(axis=1),base.hedged_pnl,rtol=0.,atol=2e-7)
    actual=[]
    traded=[]
    surface=[]
    previous_book=[]
    previous_quote=None
    for i,(date,row) in enumerate(native.iterrows()):
        if i%75==0:
            print(f"Attribution coordinates {i}/{len(native)}",flush=True)
        s=m.collar(date)
        cal=calibration(m,date)
        risk=Risk(s,cal,m.contracts)
        now=risk.row_risk(risk.exposures()[0])
        z=actual_option_components(m,date,previous_book)
        assert np.isclose(z["observed"]+z["modeled"],row.options_pnl,rtol=0.,atol=2e-7)
        F=base.loc[date,["futures_pnl_front","futures_pnl_second"]].sum()
        o=original.loc[date]
        C_F=o.curve_level+o.calendar_spread+o.option_future_basis-F-z["option_futures"]
        C_IV=o.collar_iv_level+o.collar_iv_shape
        cost=base.at[date,"futures_execution"]+row.option_execution_pnl
        ledger=dict(date=date,collar=float(row.collar_pnl),futures=float(F),observed_options=z["observed"],
                    modeled_options=z["modeled"],execution=cost,funding=float(base.at[date,"funding"]))
        traded.append(ledger)
        if previous_quote is None:
            move,price_part,mass,n=0.,0.,0.,0
            coverage=np.nan
        else:
            move,price_part,mass,n=quote_transfer(previous_quote,now,fut[i,2]-fut[i-1,2],m.contracts)
            exposure=previous_quote.vega_allocated.abs().sum()
            coverage=mass/exposure if exposure else np.nan
            surface.extend(surface_moves(previous_quote,now,native.iloc[i-1],m,date))
        actual.append(dict(date=date,**z,collar_futures=C_F,collar_iv=C_IV,actual_futures=F,
                           collar_other=row.collar_pnl-C_F-C_IV,matched_transport=move,
                           collar_quote=price_part,collar_quote_residual=C_IV+move-price_part,
                           matched_rows=n,vega_coverage=coverage))
        previous_quote=now
        previous_book=[]
        for ticker,qty in held(row):
            m.weights.clear()
            option=m.option(date,ticker,qty)
            mark,*_=m.mark(date,ticker)
            previous_book.append((ticker,option,mark.mark_source))
    a=pd.DataFrame(actual).set_index("date")
    p=pd.DataFrame(traded).set_index("date")
    first_order=pd.DataFrame(index=a.index)
    first_order["futures_fixed_matched_quotes"]=a.collar_futures-a.matched_transport+a.actual_futures
    first_order["collar_observed_quote_move"]=a.collar_quote
    first_order["collar_quote_residual"]=a.collar_quote_residual
    first_order["collar_other"]=a.collar_other
    for k in ("observed_options","modeled_options","execution","funding"):
        first_order[k]=p[k]
    errors={"instrument_space":float((p.sum(axis=1)-base.hedged_pnl).abs().max()),
            "quote_coordinate_space":float((first_order.sum(axis=1)-base.hedged_pnl).abs().max())}
    assert max(errors.values())<2e-7
    a.to_csv(OUT/"coordinate_inputs.csv")
    p.to_csv(OUT/"instrument_pnl.csv")
    first_order.to_csv(OUT/"quote_coordinate_pnl.csv")
    for title,table in (("instrument",p),("quote",first_order)):
        second_moments(table).to_csv(OUT/f"second_moments_{title}.csv")
    original_F=a.collar_futures+a.option_futures+a.actual_futures
    original_iv=a.collar_iv+a.option_iv
    condensed={
        "cross_iv_futures":cross(original_F,original_iv),
        "cross_collarF_collarIV":cross(a.collar_futures,a.collar_iv),
        "cross_optionF_optionIV":cross(a.option_futures,a.option_iv),
        "cross_actualF_option_book":cross(p.futures,p.observed_options+p.modeled_options),
        "cross_collar_option_book":cross(p.collar,p.observed_options+p.modeled_options),
        "cross_collar_observed_options":cross(p.collar,p.observed_options),
        "cross_collar_modeled_options":cross(p.collar,p.modeled_options),
        "cross_quote_F_and_observed_prices":cross(first_order.futures_fixed_matched_quotes,
                                                 first_order.collar_observed_quote_move+p.observed_options),
    }
    condensed["mixed_coordinate_terms"]=dict(collarF_optionIV=cross(a.collar_futures,a.option_iv),
        optionF_collarIV=cross(a.option_futures,a.collar_iv),actualF_combinedIV=cross(a.actual_futures,original_iv))
    split={}
    mask=a.model_positions.eq(0)&a.index.to_series().gt(a.index[0])
    for name,idx in (("all",np.ones(len(a),bool)),("observed_option_book",mask),("with_model_option_marks",a.model_positions.gt(0))):
        split[name]=dict(n=int(np.sum(idx)),mse=float(np.mean(base.hedged_pnl[idx]**2)),
                         cross_iv_futures=cross(original_F[idx],original_iv[idx]),
                         cross_actualF_option_book=cross(p.futures[idx],(p.observed_options+p.modeled_options)[idx]),
                         cross_collar_option_book=cross(p.collar[idx],(p.observed_options+p.modeled_options)[idx]),
                         observed_quote_coverage=float(a.vega_coverage[idx].mean()))
    ivmoves=pd.DataFrame(surface)
    ivmoves.to_csv(OUT/"observed_smile_moves.csv",index=False)
    correlations={}
    for (u,c),g in ivmoves.groupby(["underlying","component"]):
        correlations[f"{u}_{c}"]={"n":len(g),"corr":float(g.move_price.corr(g.move_iv)),
            "quarters":{str(k):{"n":len(v),"corr":float(v.move_price.corr(v.move_iv))}
                         for k,v in g.groupby(g.date.dt.to_period("Q")) if len(v)>2}}
    result=dict(reconciliation=errors,cross=condensed,split=split,empirical_surface_correlation=correlations,
                average_matched_vega=float(a.vega_coverage.mean()),no_matched_days=int(a.matched_rows.eq(0).sum()))
    (OUT/"coordinates.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result["cross"]),flush=True)


if __name__=="__main__":
    main()

