"""Synthetic shock and central finite-difference diagnostics on actual training positions."""
from dataclasses import replace
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
from config import TRAIN
from main import load_market
from backtest.backtesting import prepare_day
from backtest.option_marks import mark_option
from backtest.pnl_attribution import collar_snapshot,option_snapshot
from preprocessing.market_inputs import SmileResolver
from sensitivities.collar_leg_sensitivities import collar_leg_sensitivities

base=root/'output/pnl_diagnostics/put_call/daily_backtest.csv'
f=pd.read_csv(base,index_col='date',parse_dates=True)
market,kwargs=load_market(TRAIN)
dates,settings,spot,smiles,quotes=market
raw=kwargs['market_quotes']
contracts=settings['contracts']
barrels,lot=kwargs['barrels'],kwargs['lot_size']
resolver=SmileResolver(spot,smiles,sessions=kwargs['smile_sessions'],quotes=raw,contracts=contracts)
groups={d:rows for d,rows in quotes.groupby('date',sort=False)}
tape={d:rows for d,rows in raw.groupby('date',sort=False)}
lookup=raw.drop_duplicates('option_ticker').set_index('option_ticker',drop=False)
knots={0,42,68,124,186,244,275,288}
checks=[]
greek=[]
effective=list(dates)
for i,t in enumerate(effective):
    if i not in knots or bool(f.at[t,'collar_valuation_unsupported']):
        continue
    _, local, _=prepare_day(t,settings,spot,None,kwargs['sofr'],kwargs['payment_date'])
    local.update(smile_resolver=resolver,smile_decisions={})
    collar_leg_sensitivities(t,local,spot,smiles)
    start=collar_snapshot(t,local,spot,True)
    options=[]
    unsupported=[]
    for leg in ('put','call','may'):
        n=f.at[t,f'held_{leg}_quantity']
        ticker=f.at[t,f'held_{leg}_ticker']
        if not n:
            continue
        try:
            mark,gs=mark_option(t,lookup.loc[ticker],groups.get(t,quotes.iloc[:0]),tape.get(t,raw.iloc[:0]),spot)
            o=option_snapshot(t,mark,gs,groups.get(t,quotes.iloc[:0]),spot)
            if o.time(t)>0 and not (0<o.iv<np.inf and 0<o.forward<np.inf and o.underlying in contracts):
                raise ValueError('unsupported option coordinates')
            if o.time(t)>0:
                options.append((n,o,contracts.index(o.underlying)))
        except (ValueError,KeyError,IndexError):
            unsupported.append(ticker)
    if unsupported:
        raise ValueError((str(t),unsupported))
    oldq=np.array(f.loc[t,['position_april','position_may']],dtype=int)
    newq=oldq.copy(); newq[0]=0
    def shape(x):
        return np.clip(np.asarray(x)/.15,-1,1)
    def value(dF=(0,0),level=0.,skew=0.,curv=0.,rho=0.,extend=0,term=0., sticky=False):
        forwards=tuple(np.array(start.forwards)+dF)
        assert min(forwards)>0
        surfaces=[]
        for c,s in enumerate(start.smiles):
            alpha=level+(1 if c==0 else -1)*term
            if s is None:
                surfaces.append(None)
            else:
                x=shape(np.log(s.moneyness))
                implied=s.iv+alpha+skew*x+curv*x*x
                surfaces.append(replace(s,iv=np.maximum(.005,implied)))
        state=replace(start,forwards=forwards,smiles=tuple(surfaces),rho=np.clip(start.rho+rho,-.999,.999),
                      fixing_dates=start.fixing_dates+pd.Timedelta(days=extend))
        price=barrels*state.value(settings)
        for lots,o,c in options:
            x=shape(np.log(o.strike/forwards[c]))
            iv=o.iv+level+(1 if c==0 else -1)*term+skew*x+curv*x*x
            if sticky and start.smiles[c] is not None:
                s=start.smiles[c]
                iv+=np.interp(o.strike/forwards[c],s.moneyness,s.iv)-np.interp(o.strike/start.forwards[c],s.moneyness,s.iv)
            price+=lots*lot*o.price(forwards[c],o.time(t)+extend/365,max(.005,iv))
        return price
    reference=barrels*start.value(settings)
    assert abs(reference-barrels*f.at[t,'collar_value_per_barrel'])<1e-6
    shocks={'parallel_up':dict(dF=(10,10)), 'parallel_down':dict(dF=(-10,-10)),
            'calendar_widen':dict(dF=(5,-5)), 'calendar_narrow':dict(dF=(-5,5)),
            'vol_up':dict(level=.05), 'vol_down':dict(level=-.05),
            'skew_widen':dict(skew=.03),'skew_reverse':dict(skew=-.03),
            'curvature_up':dict(curv=.02),'rho_down':dict(rho=-.15),
            'rho_up':dict(rho=.15),'term_vol':dict(term=.03),
            'selloff_vol_skew':dict(dF=(-10,-8),level=.05,skew=-.03,rho=-.15),
            'selloff_extended_90':dict(dF=(-10,-8),level=.05,skew=-.03,rho=-.15,extend=90),
            'selloff_extended_180':dict(dF=(-10,-8),level=.05,skew=-.03,rho=-.15,extend=180)}
    for label,shock in shocks.items():
        shock_dF=shock.get('dF',(0,0))
        for mode in ('sticky_strike','sticky_moneyness'):
            k=mode=='sticky_moneyness'
            unhedged=value(**shock,sticky=k)-value(extend=shock.get('extend',0),sticky=k)
            checks.append(dict(date=t,scenario=label,convention=mode,options_held=len(options),legacy=unhedged+lot*oldq@shock_dF,
                               no_april=unhedged+lot*newq@shock_dF,initial_fixing_days=(start.fixing_dates[-1]-t).days if len(start.fixing_dates) else 0))
    h=.0005
    k=.05
    center=value()
    row={'date':t,'positions':len(options)}
    for name in ('level','term','skew','curv','rho'):
        plus=value(**{name:h}); minus=value(**{name:-h})
        row[name+'_usd_per_point']=(plus-minus)/(2*h)*.01
        if name=='level':
            row['volga_usd_per_point2']=(plus-2*center+minus)/h**2*.01**2
    for c,lab in enumerate(('front','second')):
        up=np.zeros(2); up[c]=k
        for sign,mode in ((False,'ss'),(True,'sm')):
            vanna=(value(dF=up,level=h,sticky=sign)-value(dF=-up,level=h,sticky=sign)
                   -value(dF=up,level=-h,sticky=sign)+value(dF=-up,level=-h,sticky=sign))/(4*k*h)*.01
            row['vanna_'+lab+'_'+mode]=vanna
    greek.append(row)
folder=Path(__file__).resolve().parent
sc=pd.DataFrame(checks)
sc.to_csv(folder/'synthetic_scenarios.csv',index=False)
pd.DataFrame(greek).to_csv(folder/'synthetic_greeks.csv',index=False)
print(sc.groupby(['scenario','convention'])[['legacy','no_april']].agg(lambda s:np.mean(s*s)**.5).round(0).to_string())

