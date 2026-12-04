"""Diagnostic Black curvature changes on switched option positions."""
from pathlib import Path
import numpy as np,pandas as pd
from experiments.vega_overlay.coordinates import vanilla_iv

def main():
    p=Path('output/incremental_hedging')
    frames=[pd.read_csv(p/f'held_{mode}.csv',parse_dates=['date']) for mode in ('baseline','profile')]
    a,b=[f.pivot_table(index=['date','ticker'],values='quantity',aggfunc='sum').quantity for f in frames]
    delta=b.subtract(a,fill_value=0)
    delta=delta[delta!=0].rename('delta_lots').reset_index()
    q=pd.read_parquet('../unpivoted_bid_offer_train_clean.parquet',columns=['date','option_ticker','actual_underlying_ticker','settlement_price','strike','underlying_settlement','time_to_expiry_days','option_type'],
                      filters=[('date','<=',pd.Timestamp('2021-02-26')),('option_ticker','in',delta.ticker.unique().tolist())])
    q=q.merge(delta,left_on=['date','option_ticker'],right_on=['date','ticker'],how='right',validate='one_to_one')
    g=q.dropna(subset=['settlement_price'])
    f,k,t,v,call=(g.underlying_settlement.to_numpy(),g.strike.to_numpy(),g.time_to_expiry_days.to_numpy()/365,g.settlement_price.to_numpy(),g.option_type.eq('Call').to_numpy())
    sig=vanilla_iv(f,k,t,v,call)
    w=sig*np.sqrt(t)
    d1=np.log(f/k)/w+w/2
    g=g.assign(gamma_change_usd=g.delta_lots*1000*np.exp(-d1*d1/2)/(f*w*np.sqrt(2*np.pi)))
    out=g.groupby(['date','actual_underlying_ticker']).gamma_change_usd.sum()
    out.to_csv(p/'profile_frozen_iv_gamma_change.csv')
    print(out.to_string())
    

if __name__ == '__main__':
    main()
