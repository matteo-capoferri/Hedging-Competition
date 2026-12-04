"""Hindsight bounds for front contracts, with prior bid/ask eligibility."""
from dataclasses import replace
import json

import numpy as np
import pandas as pd

from experiments.futures_overlay.archive import AUDIT
from preprocessing.market_data import load_market_data
from .submission import OUT, futures_tape, train_config


def main():
    config=train_config()
    base=pd.read_csv(AUDIT.parent/"futures_overlay"/"benchmark_daily.csv",index_col="date",parse_dates=True)
    tape=futures_tape(load_market_data(config).spot,base.index,config.contracts)
    move=np.diff(tape[:,2,0],prepend=tape[0,2,0])*config.lot_size
    liquid=np.r_[False,np.isfinite(tape[:-1,:2,0]).all(axis=1)]
    move=np.where(liquid,move,0.)
    y=base.hedged_pnl.to_numpy()
    days=(base.index[-1]-base.index).days
    result={}
    for name,mask in (("all",np.ones(len(y),bool)),("over_270",days>270),("at_most_270",days<=270)):
        yy,xx=y[mask],move[mask]
        original=np.mean(yy*yy)
        fit={}
        for cap in (1,2,4,8):
            grid=np.arange(-cap,cap+1)
            surface=(yy[:,None]+xx[:,None]*grid)**2
            oracle=float(surface.min(axis=1).mean())
            best=int(np.argmin(surface.mean(axis=0)))
            fit[str(cap)]=dict(constant_lots=int(grid[best]),constant_mse=float(surface[:,best].mean()),
                               clairvoyant_daily_mse=oracle,constant_relief=float(1-surface[:,best].mean()/original),
                               clairvoyant_daily_relief=float(1-oracle/original))
        result[name]=dict(n=int(mask.sum()),mse=float(original),eligible=int(liquid[mask].sum()),bounds=fit)
    (OUT/"front_hindsight.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()

