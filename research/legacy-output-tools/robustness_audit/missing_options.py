from pathlib import Path
import json
import numpy as np
from paired import TRAIN, idx, replay, qfrom, match, paired, liquidity
from main import load_market
from backtest.run_backtest_leg_hedging import run_backtest_leg_hedging
args,kw=load_market(TRAIN)
raw=kw['market_quotes'].copy()
restricted=idx[5:-1:5]
both=raw.date.isin(restricted)
# Remove executions only; leave settlements and the separately built calibration universe intact.
raw.loc[both,['option_bid','option_ask']]=np.nan
kw['market_quotes']=raw
book=run_backtest_leg_hedging(*args,**kw)
book.to_csv(Path(__file__).with_name("missing_option_quotes_daily.csv"))
q=qfrom(book).copy()
a=replay(book,q); match(book,a)
q[:,0]=0
b=replay(book,q)
k=book.hedged_pnl.notna().to_numpy()
r={'masked_sessions':len(restricted),'supported':int(k.sum()),
   'paired':paired(a['pnl'][k],b['pnl'][k]),
   'legacy':liquidity(book,a,'native'),'no_april':liquidity(book,b,'counterfactual'),
   'locked_report':book.filter(regex='stale_sessions|held_exposure_unavailable').gt(0).sum().to_dict()}
Path(__file__).with_name('missing_option_quotes.json').write_text(json.dumps(r,indent=2,default=lambda v:v.item()))
print(json.dumps(r,indent=2,default=lambda v:v.item()))


