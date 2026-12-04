"""Ex-post attribution, with no projection weights available to trading."""
from dataclasses import replace
from types import SimpleNamespace
import json

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

from experiments.futures_overlay.archive import AUDIT, ROOT, TRAIN
from preprocessing.market_data import load_market_data
from preprocessing.sofr import prepare_sofr
from experiments.futures_overlay.run import scores
from .interpolation import OUT, frozen_inputs


GROUPS={
    "futures_curve":["curve_level","calendar_spread","option_future_basis"],
    "iv_level":["collar_iv_level","option_iv"],
    "iv_shape":["collar_iv_shape"],
    "execution_funding":["options_execution","futures_execution","funding"],
    "model_market":["mark_basis_observed","mark_basis_model"],
    "carry_and_fixings":["issuance","time","fixings","correlation","discount"],
}


def project(y,x):
    norms=np.sqrt(np.mean(x*x,axis=0))
    keep=norms>1e-10
    scaled=x[:,keep]/norms[keep]
    coefficients,_,rank,sing=np.linalg.lstsq(scaled,-y,rcond=None)
    real=np.zeros(len(norms))
    real[keep]=coefficients/norms[keep]
    res=y+x@real
    org=np.mean(y*y)
    return dict(baseline_mse=float(org),mse=float(np.mean(res*res)),relief=float(1-np.mean(res*res)/org),
                rank=int(rank),condition=float(sing[0]/sing[-1]) if len(sing) and sing[-1]>0 else None,
                quantity=real.tolist())


def main():
    cfg=replace(TRAIN,excel=ROOT.parent/"COJ21_COZ22_historical_series.xlsx",
                parquet=ROOT.parent/"unpivoted_bid_offer_train_clean.parquet",sofr=ROOT/"data"/"SOFR.csv")
    market=load_market_data(cfg)
    dates=pd.read_csv(AUDIT/"c23884c_18_2"/"replay.csv",usecols=["date"],parse_dates=["date"]).date
    dates=pd.DatetimeIndex(dates)
    assert dates.max()<pd.Timestamp("2021-04-06")
    m=SimpleNamespace(dates=dates,spot=market.spot,contracts=cfg.contracts,lot=cfg.lot_size,calibration=market.calibration_quotes,
                      kw={"sofr":prepare_sofr(cfg.sofr,dates)})
    native,base,fut,growth,_=frozen_inputs(m)
    arc=AUDIT.parent/"futures_overlay"
    parts=pd.read_csv(arc/"attribution_sticky_moneyness_0.00.csv",index_col="date",parse_dates=True)
    daily=pd.read_csv(arc/"daily_delta.csv",index_col="date",parse_dates=True)
    assert parts.index.equals(base.index) and daily.index.equals(base.index)
    np.testing.assert_allclose(parts.sum(axis=1),base.hedged_pnl,rtol=0.,atol=2e-7)
    a=parts.rename(columns={k:g for g,source in GROUPS.items() for k in source})
    a=a.T.groupby(level=0).sum().T
    mom=a.T@a/len(a)
    mom.to_csv(OUT/"pnl_second_moments_grouped.csv")
    (parts.T@parts/len(parts)).to_csv(OUT/"pnl_second_moments_full.csv")
    p=a.futures_curve
    v=a.iv_level+a.iv_shape
    key_output={}
    front=fut[:,2,0]
    changes=np.diff(fut[:,2],axis=0,prepend=fut[:1,2])*m.lot
    native_front=native.position_april.shift(fill_value=0).to_numpy()*changes[:,0]
    realized20=pd.Series(np.log(front),index=base.index).diff().rolling(20).std().shift(1)*np.sqrt(252)
    regimes=pd.cut(realized20,[-np.inf,.25,.50,np.inf]).astype("string").fillna("unclassified")
    # Use lagged moneyness because the previous close chose the held book.
    for title,key in (("quarter",base.index.to_period("Q")),
                      ("maturity",np.where(daily.maturity_days.shift()>270,"over_270","at_most_270")),
                      ("volatility",regimes),
                      ("moneyness",daily.call_bucket.shift().fillna("unclassified"))):
        segment=pd.DataFrame({"p":p,"v":v,"y":base.hedged_pnl,"regime":key})
        key_output[title]={str(k):dict(n=len(g),cross=float(2*np.mean(g.p*g.v)),
            p_rms=float(np.mean(g.p*g.p)**.5),iv_rms=float(np.mean(g.v*g.v)**.5),total_mse=float(np.mean(g.y*g.y)),
            unconditional_correlation=float(g.p.corr(g.v)) if len(g)>2 and g.p.std()>0 and g.v.std()>0 else None)
            for k,g in segment.groupby("regime",observed=True)}
    f=a[["futures_curve"]].to_numpy()
    f=f-f.mean(axis=0)
    vol=v.to_numpy()-v.mean()
    level=f@np.linalg.lstsq(f,vol,rcond=None)[0]
    orth=vol-level
    stress={}
    for force in (1.,.5,0.,-1.):
        # Match the original IV variance while weakening or inverting the
        # component explained by futures. No fitted values enter positions.
        offset=max(0.,np.mean(vol**2)-force**2*np.mean(level**2))
        u=force*level+orth*np.sqrt(offset/np.mean(orth**2))+v.mean()
        ys=base.hedged_pnl-v+u
        stress[str(force)]=dict(mse=float(np.mean(ys*ys)),iv_variance=float(np.var(u)),
                                futures_iv_corr=float(np.corrcoef(p,u)[0,1]))
    y=base.hedged_pnl.to_numpy()
    sample=pd.read_csv(OUT/"observed_vanilla_unit_pnl.csv",index_col="date",parse_dates=True)
    assert sample.index.equals(base.index)
    slots=["put","call","may_put","may_call"]
    obs=sample[slots].to_numpy()
    matrix=np.column_stack([changes,obs])
    native_pnl=native.hedged_pnl.to_numpy()
    front_with_execution=native_pnl-y
    front_summary=dict(pure_front_second_moment=float(np.mean(native_front**2)),
        two_cross_with_base=float(2*np.mean(native_front*y)),
        two_cross_with_base_iv=float(2*np.mean(native_front*v)),
        two_cross_with_base_futures=float(2*np.mean(native_front*p)),
        exact_native_minus_base_mse=float(np.mean(native_pnl*native_pnl-y*y)),
        residual_cost_and_funding_mse_delta=float(np.mean(native_pnl**2-(y+native_front)**2)),
        native_front_rms=float(np.sqrt(np.mean(native_front**2))),
        execution_funding_change_rms=float(np.sqrt(np.mean((front_with_execution-native_front)**2))))
    projections=dict(columns=["front","second",*slots],futures=project(y,changes),joint=project(y,matrix),
                     observed_support={k:int(sample[k+"_support"].sum()) for k in slots},
                     quarters={str(q):project(y[idx],matrix[idx]) for q in base.index.to_period("Q").unique()
                               if (idx:=base.index.to_period("Q")==q).sum()>10},
                     mature_long=project(y[daily.maturity_days>LATE],matrix[daily.maturity_days>LATE]))
    kept=np.ones(len(y),bool)
    kept[np.argsort(abs(y))[-10:]]=False
    projections["exclude_worst_baseline_10"]=project(y[kept],matrix[kept])
    for name,ix in (("all",np.ones(len(y),bool)),("early",daily.maturity_days.to_numpy()>LATE),
                    ("late",daily.maturity_days.to_numpy()<=LATE),("exclude_top10",kept)):
        for cap in (1,2):
            used=np.any(matrix[ix]!=0,axis=0)
            design=matrix[ix][:,used]
            fit=lsq_linear(design,-y[ix],bounds=(-cap,cap)).x
            loss=float(np.mean((y[ix]+design@fit)**2)); ref=float(np.mean(y[ix]**2))
            projections.setdefault("bounded",{})[f"{name}_{cap}"]=dict(mse=loss,mse_old=ref,relief=1-loss/ref,coeff=fit.tolist())
    qfixed=matrix@np.array(projections["joint"]["quantity"])
    for k in (1,5,10):
        top=np.union1d(np.argsort(abs(y))[-k:],np.argsort(abs(y+qfixed))[-k:])
        use=np.setdiff1d(np.arange(len(y)),top)
        projections[f"symmetric_top{k}"]=dict(refit=project(y[use],matrix[use]),
                                                fixed_mse=float(np.mean((y[use]+qfixed[use])**2)),
                                                baseline_mse=float(np.mean(y[use]**2)))
    option=m.calibration.loc[m.calibration.date.isin(base.index)&m.calibration.actual_underlying_ticker.isin(m.contracts)]
    parity=(option.pivot_table(index=["date","actual_underlying_ticker","expiration","strike","underlying_settlement"],
                              columns="option_type",values="settlement_price").dropna().reset_index())
    if not parity.empty:
        error=parity.Call-parity.Put-parity.underlying_settlement+parity.strike
        raw_parity=dict(pairs=len(parity),rms_usd_per_bbl=float(np.sqrt(np.mean(error**2))),
                        p95_abs_usd_per_bbl=float(error.abs().quantile(.95)))
    else:
        raw_parity={"pairs":0}
    out=dict(raw_calibration_parity=raw_parity,segments=key_output,corr_stress=stress,front_effect=front_summary,projection=projections,
             contribution={k:float(np.mean(a[k]*base.hedged_pnl)) for k in a})
    (OUT/"pnl_diagnostics.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
    print({k:projections[k] for k in ("futures","joint","exclude_worst_baseline_10","observed_support")},flush=True)


LATE=270


if __name__=="__main__":
    main()


