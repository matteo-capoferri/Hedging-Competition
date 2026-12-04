
"""Independent market tapes: physical prefixes, future mutations and a synthetic reserved period."""
import json
import os
import sys
import warnings
from dataclasses import replace
from math import erf, log, sqrt
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from pandas.tseries.holiday import GoodFriday, USFederalHolidayCalendar

from experiments.benchmark_robustness import submission
from config import TEST, TRAIN
from main import load_market

ROOT=Path(os.environ["HEDGE_AUDIT_INPUT"])
XLS=ROOT/"COJ21_COZ22_historical_series.xlsx"
PARQ=ROOT/"unpivoted_bid_offer_train_clean.parquet"
SOFR=Path("data/SOFR.csv")
CFG=replace(TRAIN,excel=XLS,parquet=PARQ,sofr=SOFR)

def prefix():
    scores=json.loads(Path("audit_prefix.json").read_text()) if Path("audit_prefix.json").is_file() else {}
    tape=pd.read_csv("replay_normal/submission_daily.csv",index_col="date",parse_dates=True,low_memory=False)
    contract=TRAIN.contracts[0]
    all_quotes=pd.read_parquet(PARQ)
    futures=pd.read_excel(XLS,sheet_name=contract)
    rates=pd.read_csv(SOFR,parse_dates=["observation_date"],na_values=".")
    with patch("main.fixing_schedule",submission.annex_b):
        full, _=load_market(CFG)
    work=Path("audit_prefix_inputs")
    work.mkdir(exist_ok=True)
    for name in ("2020-03-16","2020-07-07","2021-02-19","mutated"):
        if name in scores:
            continue
        stop=pd.Timestamp("2020-06-30" if name=="mutated" else name)
        x,p,s=[work/(name+extension) for extension in (".xlsx",".parquet",".csv")]
        if name=="mutated":
            quotes=all_quotes.copy()
            front=futures.copy()
            sofr=rates.copy()
            for field in ("option_bid","option_ask","underlying_bid","underlying_ask"):
                quotes.loc[quotes.date.gt(stop),field]*=1.02
            front.loc[front.date.gt(stop),["bid","ask"]]*=1.02
            sofr.loc[sofr.observation_date.gt(stop),"SOFR"]+=.20
            through=None
        else:
            quotes=all_quotes[all_quotes.date.le(stop)]
            front=futures[futures.date.le(stop)]
            sofr=rates[rates.observation_date.lt(stop)]
            through=stop
        front.to_excel(x,sheet_name=contract,index=False)
        quotes.to_parquet(p,index=False)
        sofr.to_csv(s,index=False)
        config=replace(CFG,excel=x,parquet=p,sofr=s)
        with patch("main.fixing_schedule",submission.annex_b):
            inputs,_=load_market(config,through=through)
        assert inputs[1]["Kp"]==full[1]["Kp"]
        pd.testing.assert_frame_equal(inputs[2].loc[:stop],full[2].loc[:stop])
        for ticker in TRAIN.contracts:
            assert {d:c for d,c in inputs[3][ticker].items() if d<=stop}=={
                    d:c for d,c in full[3][ticker].items() if d<=stop}
        strikes,_,new=submission.native_replay(config,"normal",through=through)
        ref=tape.loc[:stop]
        cols=[col for col in ref if col.startswith(("held_","target_","selected_","delta_","vega_"))]
        cols+=["front","second","rho","discount_factor","portfolio_value","hedged_pnl","cash"]
        pd.testing.assert_frame_equal(ref[cols],new.loc[:stop,cols],check_dtype=False,
                                      rtol=0.,atol=2e-6)
        scores[name]=dict(sessions=len(ref),Kp=strikes["Kp"],
                          max_pnl_error=float(abs(ref.hedged_pnl-new.loc[:stop,"hedged_pnl"]).max()))
        print(name,scores[name],flush=True)
        Path("audit_prefix.json").write_text(json.dumps(scores,indent=2),encoding="utf-8")

def black(f,k,t,v,kind):
    cdf=lambda x:(1.+erf(x/sqrt(2.)))/2.
    sd=sqrt(t)*v
    d1=log(f/k)/sd+.5*sd
    d2=d1-sd
    return (f*cdf(d1)-k*cdf(d2) if kind=="Call" else k*cdf(-d2)-f*cdf(-d1))

def synthetic():
    synthetic=Path("audit_synthetic_inputs")
    synthetic.mkdir(exist_ok=True)
    x,p,s=[synthetic/name for name in ("front.xlsx","quotes.parquet","overnight.csv")]
    dates=pd.bdate_range("2021-04-06","2022-10-31").difference(pd.to_datetime(["2022-04-15"]))
    expiry=pd.to_datetime(["2022-10-26","2022-11-25"])
    rng=np.random.default_rng(8143)
    f=68.+np.cumsum(rng.normal(.016,.40,len(dates)))
    b=.5+.4*np.sin(np.arange(len(dates))/17)
    spots, quotes=[],[]
    for i,day in enumerate(dates):
        for j,ticker in enumerate(("COZ22","COF23")):
            forward=round(f[i]+j*b[i],2)
            bid,ask=forward-.03,forward+.03
            if j==0:
                spots.append((day,forward,bid,ask))
            days=(expiry[j]-day).days
            for k in range(36,111,3):
                for kind in ("Put","Call"):
                    vol=.26+.03*np.sin(i/50)-.20*log(k/forward)
                    val=(black(forward,k,days/365,vol,kind) if days>0
                         else max(0.,(1 if kind=="Call" else -1)*(forward-k)))
                    quotes.append((day,f"{ticker}-{k}-{kind}",expiry[j],ticker,k,kind,
                        val,forward,days,max(0.,val-.035),val+.035,bid,ask))
    cols=["date","option_ticker","expiration","actual_underlying_ticker","strike","option_type",
          "settlement_price","underlying_settlement","time_to_expiry_days","option_bid","option_ask",
          "underlying_bid","underlying_ask"]
    raw=pd.DataFrame(quotes,columns=cols).sample(frac=1.,random_state=515)
    # A bad duplicate strictly after October is irrelevant to this instrument and score.
    after=raw.iloc[[0,0]].assign(date=pd.Timestamp("2022-12-22"))
    pd.concat([raw,after]).to_parquet(p,index=False)
    pd.DataFrame(spots,columns=["date","settlement","bid","ask"]).iloc[::-1].to_excel(x,sheet_name="COZ22",index=False)
    sr=pd.bdate_range("2021-03-25","2022-10-28").difference(
       USFederalHolidayCalendar().holidays("2021-03-25","2022-10-28").union(
       GoodFriday.dates("2021-03-25","2022-10-28")).difference(
       pd.to_datetime(["2021-06-18","2021-12-31"])))
    pd.DataFrame(dict(observation_date=sr,SOFR=1.3+.2*np.sin(np.arange(len(sr))/17.))).to_csv(s,index=False)
    config=replace(TEST,excel=x,parquet=p,sofr=s)
    terms,_,tape=submission.native_replay(config,"normal")
    assert tape.index.equals(dates)
    assert terms["schedule"].future_ticker.value_counts().to_dict()=={"COZ22":19,"COF23":2}
    assert terms["schedule"].iloc[-3].date==pd.Timestamp("2022-10-27")
    assert tape.iloc[-1].open_options==0 and tape.iloc[-1].futures_positions=="{}"
    assert abs(tape.iloc[0].collar_value_usd)<.01
    print(dict(n=len(tape), first=str(tape.index[0]), last=str(tape.index[-1]), Kp=terms["Kp"],
               mse=tape.hedged_pnl.pow(2).mean(),residual=tape.iloc[-1].futures_positions),flush=True)

if __name__=="__main__":
    warnings.filterwarnings("ignore",message=r".*: using filtered quote.*",category=RuntimeWarning)
    {"prefix":prefix,"synthetic":synthetic}[sys.argv[1]]()


