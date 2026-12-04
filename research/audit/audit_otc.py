
import json
from pathlib import Path
import numpy as np
import pandas as pd
from audit_math_accounting import (PARQUET, XLS, from_tape, iv, price)

tape=pd.read_csv("replay_normal/submission_daily.csv",index_col="date",parse_dates=True,low_memory=False)
dates=tape.index
q=pd.read_parquet(PARQUET)
q=q.loc[q.date.le(dates[-1]) & q.actual_underlying_ticker.isin(["COJ21","COK21"])].copy()
april=pd.read_excel(XLS,sheet_name="COJ21").set_index("date").settlement.loc[:dates[-1]]
may=q.loc[q.actual_underlying_ticker.eq("COK21")].groupby("date").underlying_settlement.first()
spot={**{(d,"COJ21"):f for d,f in april.items()},**{(d,"COK21"):f for d,f in may.items()}}
cal=pd.concat([april,may],axis=1).sort_index()
settlements=np.log(cal).diff().dropna()
valid=(q.time_to_expiry_days.gt(0) & q.option_bid.ge(0) & q.option_bid.le(q.option_ask) &
       np.isfinite(q.option_ask) & q.underlying_settlement.gt(0) & q.strike.gt(0))
mid=(q.option_bid+q.option_ask)/2
valid &= mid.ge(.05) & q.option_ask.sub(q.option_bid).le(.50*mid)
is_call=q.option_type.eq("Call")
intr=np.where(is_call,np.maximum(0.,q.underlying_settlement-q.strike),
                     np.maximum(0.,q.strike-q.underlying_settlement))
valid &= q.settlement_price.gt(intr+1e-10) & q.settlement_price.lt(np.where(is_call,q.underlying_settlement,q.strike))
curves={x:{} for x in ("COJ21","COK21")}
for (d,t),group in q.loc[valid].groupby(["date","actual_underlying_ticker"]):
    pts=pd.DataFrame([(r.strike,iv(r)) for r in group.itertuples()],columns=["K","IV"])
    grouped=pts.groupby("K").IV.mean().sort_index()
    curves[t][d]={"K":grouped.index.values,"IV":grouped.values}
fixing=pd.bdate_range("2021-02-01","2021-02-26")
schedule=pd.DataFrame({"date":fixing,"future_ticker":np.where(fixing<=pd.Timestamp("2021-02-24"),"COJ21","COK21")})
kp=json.loads(Path("replay_normal/submission.json").read_text())["Kp"]
mark={}
errors={}
for day in dates:
    sample=settlements.loc[:day].tail(60)
    rho=.8 if len(sample)<20 else float(np.corrcoef(sample.to_numpy().T)[0,1])
    np.testing.assert_allclose(rho,tape.at[day,"rho"],atol=2e-14)
    s=from_tape(day,kp,schedule,spot,curves,tape)
    s["rho"]=rho
    oracle=price(s,s["forwards"])
    np.testing.assert_allclose(oracle,tape.at[day,"collar_value_per_barrel"],atol=7e-10,rtol=0.)
    mark[day]=oracle
    if day in pd.to_datetime(["2020-01-06","2020-04-21","2021-02-19","2021-02-25"]):
        for i,col in enumerate(("front","second")):
            f=s["forwards"]
            side=np.eye(2)[i]*f[i]*1e-4
            delta=(price(s,f+side)-price(s,f-side))/(2*side[i])
            vega=(price(s,f,np.eye(2)[i]*1e-4)-oracle)/1e-4
            np.testing.assert_allclose([delta,vega],[tape.at[day,"delta_"+col],tape.at[day,"vega_"+col]],
                                       atol=1e-6,rtol=1e-6)
            errors[str(day.date())+col]=[abs(delta-tape.at[day,"delta_"+col]),abs(vega-tape.at[day,"vega_"+col])]
err=float(abs(pd.Series(mark)-tape.collar_value_per_barrel).max())
Path("audit_otc.json").write_text(json.dumps(dict(sessions=len(mark),max_price_per_bbl_error=err,errors=errors),indent=2))
print(err)

