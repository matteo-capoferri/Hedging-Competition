"""Read-only replay of one archived Git tree using the local training data."""
from dataclasses import replace
from pathlib import Path
import json
import sys
import time

root=Path(__file__).resolve().parents[2]
version=sys.argv[1]
folder=Path(__file__).resolve().parent
tree=folder/version
sys.path.insert(0,str(tree))
import numpy as np
from pandas import Timestamp
from config import TRAIN
from main import load_market
from backtest.run_backtest_leg_hedging import run_backtest_leg_hedging
config=replace(TRAIN, excel=root.parent/'COJ21_COZ22_historical_series.xlsx',
               parquet=root.parent/'unpivoted_bid_offer_train_clean.parquet',
               sofr=root/'data'/'SOFR.csv')
start=time.perf_counter()
args,kwargs=load_market(config)
print(version, 'market loaded', flush=True)
if len(sys.argv)>2 and sys.argv[2]=='aligned':
    from preprocessing.build_calendar import build_calendar
    from models.estimate_rho import estimate_rho
    from pricing.calculate_collar_strike_mm import calculate_collar_strike_mm
    dates,settings,spot,smiles,quotes=args
    schedule=settings['schedule'].copy()
    schedule.loc[schedule.date.isin([Timestamp('2021-02-25'),Timestamp('2021-02-26')]),'future_ticker']=config.contracts[1]
    _,future,time_steps=build_calendar(dates[0],config.contracts,schedule)
    strike=calculate_collar_strike_mm(*(spot.at[(dates[0],c),'settlement'] for c in config.contracts),
            smiles,dates[0],config.contracts,future,time_steps,config.call_strike,
            correlation=estimate_rho(dates[0],spot,config.contracts))
    args=(dates,dict(settings,schedule=schedule,Kp=strike),spot,smiles,quotes)
    version += '_18_2'
if len(sys.argv)>2 and sys.argv[2]=='thresholds':
    import importlib
    days,band=int(sys.argv[3]),float(sys.argv[4])
    for name in ('backtest.backtesting','backtest.run_backtest_leg_hedging'):
        module=importlib.import_module(name)
        module.OPTION_MIN_DAYS=days
        module.OPTION_STRIKE_BAND=band
    version += f'_d{days}_b{band}'
r=run_backtest_leg_hedging(*args,**kwargs)
out=folder/version
out.mkdir(exist_ok=True)
r.to_csv(out/'replay.csv')
y=r.hedged_pnl.dropna()
t={key:str(v) for key,v in args[1].items() if key!='schedule'}
t.update(version=version,fixing_counts=args[1]['schedule'].future_ticker.value_counts().to_dict(),
         n_dates=len(r),n_priced=len(y),mse=float(y.pow(2).mean()),rmse=float(y.pow(2).mean()**.5),
         bias=float(y.mean()),variance=float(y.var(ddof=0)),elapsed=time.perf_counter()-start,
         initial_collar=float(r.collar_value_per_barrel.iloc[0]),initial_total=float(y.iloc[0]),
         final_collar=float(r.collar_value_per_barrel.iloc[-1]), final_total=float(r.portfolio_value.iloc[-1]),
         max_reconciliation=float(r.accounting_error.abs().max()), final_positions=r.filter(regex='^position_|^held_.*quantity').iloc[-1].to_dict(),
         futures_cost=-float(r.execution_pnl.sum()), options_cost=-float(r.option_execution_pnl.sum()),
         funding=float(r.interest_pnl.sum()))
(out/'replay.json').write_text(json.dumps(t,indent=2,default=str))
print(json.dumps(t,default=str),flush=True)

