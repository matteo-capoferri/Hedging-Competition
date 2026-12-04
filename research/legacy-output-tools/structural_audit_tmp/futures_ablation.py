import pandas as pd,numpy as np
from pathlib import Path
from preprocessing.sofr import prepare_sofr
from config import TRAIN
p=Path("output/pnl_diagnostics/put_call")
f=pd.read_csv(p/"daily_backtest.csv",parse_dates=["date"]).set_index("date")
r=pd.read_excel(TRAIN.excel,sheet_name=TRAIN.contracts[0],parse_dates=["date"]).set_index("date").loc[f.index,["bid","ask","settlement"]]
r2=pd.read_parquet(TRAIN.parquet,columns=["date","actual_underlying_ticker","underlying_bid","underlying_ask","underlying_settlement"])
r2=r2.loc[r2.date.isin(f.index)&r2.actual_underlying_ticker.eq(TRAIN.contracts[1])].drop(columns="actual_underlying_ticker")
r2.columns=["date","bid","ask","settlement"]
# Match market_data.settlement_for's quote uniqueness rule.
def unique(series):
    a=series.dropna().unique()
    return a[0] if len(a)==1 else np.nan
r2=r2.groupby("date").agg(unique).loc[f.index]
L=TRAIN.lot_size
parts={}
for label,day_quotes in (("april",r),("may",r2)):
    q=f[f"position_{label}"]
    dq=q.diff().fillna(q.iloc[0])
    execution=np.where(dq>0,day_quotes.ask,day_quotes.bid)
    pnl=q.shift(fill_value=0)*L*day_quotes.settlement.diff().fillna(0.)
    cost=(dq*L*(day_quotes.settlement-execution)).where(dq.ne(0),0)
    parts[label]=(pnl,cost)
assert np.allclose(parts["april"][0]+parts["may"][0],f.futures_pnl,rtol=0,atol=1e-7)
assert np.allclose(parts["april"][1]+parts["may"][1],f.execution_pnl,rtol=0,atol=1e-7)
growth=prepare_sofr(TRAIN.sofr,f.index).cash_growth
valid=f.hedged_pnl.notna()
results={}
for name, keep in {"legacy":("april","may"),"no_april":("may",),"no_may":("april",),"no_futures":()}.items():
    cash=0.;moves=[]
    executed=f.option_execution_pnl.copy()
    booked=f.options_pnl.copy()
    for leg in keep:
        executed+=parts[leg][1]
        booked+=parts[leg][0]
    for t in f.index:
        old=cash
        cash=cash*growth.loc[t]+executed.loc[t]+booked.loc[t]
        moves.append(cash-old)
    h=f.collar_pnl+pd.Series(moves,index=f.index)
    if name=="legacy":assert np.allclose(h[valid],f.loc[valid,"hedged_pnl"],rtol=0,atol=1e-7)
    results[name]=h
    print(name,"mse",h[valid].pow(2).mean(),"first_day",h.iloc[0],"last_cash",cash,
       "costs",-executed.sum(),"quarters",h[valid].groupby(h[valid].index.to_period("Q")).apply(lambda x:x.pow(2).mean()).to_dict())
a=parts["april"][0][valid]
y=f.loc[valid,"hedged_pnl"]
print('Apr second moments',{"E_hedged_apr":(a*y).mean(),"E_Apr_sq":a.pow(2).mean(),"corr":a.corr(y),
      "E_both_future_cross":(a*parts["may"][0][valid]).mean()})
print('no_A_subsets',pd.DataFrame(results).groupby(f.call_stale_sessions.gt(0)).agg(lambda x:x.dropna().pow(2).mean()).to_dict())
pd.DataFrame(results).to_csv("output/structural_audit_tmp/futures_ablation.csv")
