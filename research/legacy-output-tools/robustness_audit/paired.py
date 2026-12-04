"""Training-only, paired ledger and attribution diagnostics."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
root = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
from config import TRAIN
from preprocessing.sofr import prepare_sofr

here = Path(__file__).resolve().parent
detail = root/'output/pnl_diagnostics/put_call'
prior = root/'output/structural_audit_tmp'
def read(p):
    return pd.read_csv(p,index_col=0,parse_dates=True).rename_axis('date')
book = read(detail/'daily_backtest.csv')
idx = book.index
lot = TRAIN.lot_size
growth = prepare_sofr(TRAIN.sofr,idx).cash_growth
legs = ['april','may']
aq = pd.read_excel(TRAIN.excel,sheet_name=TRAIN.contracts[0],parse_dates=['date']).set_index('date').loc[idx,['bid','ask','settlement']]
bq = pd.read_parquet(TRAIN.parquet,columns=['date','actual_underlying_ticker','underlying_bid','underlying_ask','underlying_settlement'],filters=[('date','<=',pd.Timestamp(idx.max()))])
bq = bq[bq.date.isin(idx)&bq.actual_underlying_ticker.eq(TRAIN.contracts[1])].drop(columns='actual_underlying_ticker')
bq.columns=['date','bid','ask','settlement']
def unique(s):
    v=s.dropna().unique()
    return v[0] if len(v)==1 else np.nan
quotes = [aq,bq.groupby('date').agg(unique).loc[idx]]
settle=np.column_stack([q.settlement for q in quotes])
bid=np.column_stack([q.bid for q in quotes])
ask=np.column_stack([q.ask for q in quotes])
df=np.diff(settle,axis=0,prepend=settle[[0]])
valid=book.hedged_pnl.notna().to_numpy()
assert len(idx)==297 and valid.sum()==295 and idx.max()<pd.Timestamp('2021-04-06')

def qfrom(f):
    return f[['position_april','position_may']].to_numpy(dtype=int)

def replay(f,target,spread=1.,missing_every=0,option_cost_multiplier=1.,return_blocked=False):
    desired=np.asarray(target,dtype=int)
    q=np.zeros_like(desired)
    blocked=np.zeros(len(q),dtype=bool)
    chg=np.zeros_like(desired)
    position=np.zeros(2,dtype=int)
    for i, nxt in enumerate(desired):
        delta=nxt-position
        ok=np.isfinite(np.where(delta>0,ask[i],bid[i]))
        if i and i<len(q)-1 and missing_every and i%missing_every==0:
            ok[:]=False
        blocked[i]=((delta!=0)&~ok).any()
        chg[i]=np.where(ok,delta,0)
        q[i]=position=position+chg[i]
    futures=np.vstack(([0,0],q[:-1]))*df*lot
    costs=np.where(chg!=0,chg*lot*np.where(chg>0,settle-ask,settle-bid)*spread,0.)
    booked=f.options_pnl.to_numpy()+futures.sum(axis=1)
    fees=f.option_execution_pnl.to_numpy()*option_cost_multiplier+costs.sum(axis=1)
    cash=0.
    funding=[]; close=[]
    for g,p,c in zip(growth,booked,fees):
        interest=cash*(g-1)
        funding.append(interest)
        cash+=interest+p+c
        close.append(cash)
    funding=np.array(funding)
    pnl=f.collar_pnl.to_numpy()+booked+fees+funding
    return {'pnl':pnl,'futures':futures,'costs':costs,'funding':funding,'close':np.array(close),'q':q,'turn':abs(chg),'blocked':blocked,'execution':fees}

def stats(s):
    s=np.asarray(s); mse=float(np.mean(s*s))
    return dict(n=len(s),mse=mse,rmse=mse**.5,bias=float(np.mean(s)),variance=float(np.var(s)),cumulative=float(s.sum()))
def paired(a,b):
    a,b=np.asarray(a),np.asarray(b)
    result={'old':stats(a),'new':stats(b),'wins':int((b*b<a*a).sum()),'ties':int((b*b==a*a).sum()),'savings':float(np.mean(a*a-b*b))}
    result['improvement']=result['savings']/result['old']['mse'] if result['old']['mse'] else np.nan
    return result
def splits(a,b,key):
    frame=pd.DataFrame({'a':a,'b':b,'g':np.array(key)}).dropna(subset=['a','b','g'])
    return {str(k):paired(group.a,group.b) for k,group in frame.groupby('g',sort=False)}
def run_paired(a,b):
    result=paired(a,b)
    for k in (1,5,10,20):
        aa=np.argsort(np.abs(a))[-k:]; bb=np.argsort(np.abs(b))[-k:]
        keep=np.setdiff1d(np.arange(len(a)),np.union1d(aa,bb))
        result.setdefault('symmetric_exclusion',{})[k]=paired(a[keep],b[keep])
        result.setdefault('worst_score_shares',{})[k]=[float(np.sum(a[aa]**2)/np.sum(a*a)),float(np.sum(b[bb]**2)/np.sum(b*b))]
    savings=a*a-b*b
    r=np.random.default_rng(20261203)
    for block in (5,10,20):
        starts=r.integers(0,len(a)-block+1,(6000,int(np.ceil(len(a)/block))))
        ii=(starts[...,None]+np.arange(block)).reshape(6000,-1)[:,:len(a)]
        sims=savings[ii].mean(1)
        result.setdefault('moving_block',{})[block]={'p025':float(np.quantile(sims,.025)),'p975':float(np.quantile(sims,.975)),'fraction_positive':float((sims>0).mean())}
    result['largest_savings']=[str(i.date()) for i in idx[np.argsort(savings)[-5:][::-1]]] if len(a)==len(idx) else []
    return result
def liquidity(f,j,label):
    cost=-float(j['execution'].sum())
    optionq=f.filter(regex=r'^held_.*quantity$')
    chg=optionq.diff().fillna(optionq.iloc[0]).abs()
    option_turn=f.options_turnover_lots.sum() if 'options_turnover_lots' in f else np.nan
    ticker_cols=f.filter(regex=r'^held_.*ticker$').columns
    from_switch=0
    for tcol in ticker_cols:
        qcol=tcol.replace('_ticker','_quantity'); ticker=f[tcol].fillna('')
        switch=ticker.ne(ticker.shift(fill_value=''))
        s=optionq[qcol]
        from_switch+=np.where(switch,s.abs()+s.shift(fill_value=0).abs(),s.diff().fillna(s.iloc[0]).abs()).sum()
    return {'execution_cost':cost,'options_cost':-float(f.option_execution_pnl.sum()),'futures_cost':-float(j['costs'].sum()),'funding':float(j['funding'].sum()),
            'futures_turnover':j['turn'].sum(axis=0).tolist(),'option_turnover':int(from_switch if np.isnan(option_turn) else option_turn),
            'peak_futures':np.abs(j['q']).max(axis=0).tolist(),'peak_options':int(optionq.abs().max().max()),'blocked_sessions':int(j['blocked'].sum()),'final_cash':j['close'][-1],
            'initial_pnl':j['pnl'][0],'final_q':j['q'][-1].tolist(),'fallback_or_model_option_days':int(f.model_option_marks.gt(0).sum())}
def match(f,j):
    for name,value in [('hedged_pnl',j['pnl']),('futures_pnl',j['futures'].sum(axis=1)),('execution_pnl',j['costs'].sum(axis=1)),('cash',j['close'])]:
        mask=f[name].notna()
        assert np.allclose(f.loc[mask,name],value[mask],atol=2e-7,rtol=0), (name,np.nanmax(np.abs(f[name]-value)))

legacy=qfrom(book)
overlay=read(prior/'sticky_delta_overlay.csv').reindex(idx).fillna(0)
sticky=legacy.copy()
exposure=book.residual_delta_april.fillna(0).to_numpy()
sticky[:,0]=np.rint(legacy[:,0]-(exposure+overlay.COJ21.to_numpy())/lot).astype(int)
sticky[-1,:]=0
no_ap=legacy.copy()
no_ap[:,0]=0
old,j,ks=[replay(book,t) for t in (legacy,no_ap,sticky)]
match(book,old)
assert np.allclose(j['pnl'][valid],read(prior/'futures_ablation.csv').no_april.to_numpy()[valid],atol=2e-7,rtol=0)
a,b=old['pnl'],j['pnl']
targets={'legacy':legacy,'no_april':no_ap,'sticky_april':sticky}
executions={'legacy':old,'no_april':j,'sticky_april':ks}
out={'ledger':{name:liquidity(book,k,name) for name,k in executions.items()},'no_april':run_paired(a[valid],b[valid]),'sticky_april':run_paired(a[valid],ks['pnl'][valid])}
p=pd.DataFrame({name:k['pnl'] for name,k in executions.items()},index=idx)
p['valid']=valid
p.to_csv(here/'paired_daily.csv')

valid_idx=idx[valid]
lag_maturity=(TRAIN.front_expiry-idx).days
lag_moneyness=np.log(book.front_future_settlement/book.target_call_strike).shift()
lag_spread=pd.Series((ask[:,0]-bid[:,0]),index=idx).shift()
keys={'month':idx.to_period('M'),'quarter':idx.to_period('Q'),'volatility':book.volatility_regime,
      'maturity':pd.cut(pd.Series(lag_maturity,index=idx).shift(),[-1,90,180,270,500]),
      'call_moneyness':pd.cut(lag_moneyness,[-np.inf,-.15,-.05,.05,.15,np.inf]),
      'front_spread':pd.cut(lag_spread,[-1.,.02,.04,np.inf]),
      'stale_call':book.call_stale_sessions.shift().gt(0)}
for name,k in keys.items():
    out['no_april'][name]=splits(a[valid],b[valid],np.asarray(k)[valid])
out['no_april']['frozen_walk_forward']={}
for begin in range(60,len(idx),45):
    use=valid & (np.arange(len(idx))>=begin) & (np.arange(len(idx))<begin+45)
    out['no_april']['frozen_walk_forward'][str(idx[begin].date())+'--'+str(idx[min(begin+44,len(idx)-1)].date())]=paired(a[use],b[use])
out['quote_stress']={}
for label,spread,miss,opt in [('wide2x',2,0,2),('wide3x',3,0,3),('gap1in5',1,5,1),('wide2x_gap1in5',2,5,2),('gap1in3',1,3,1)]:
    variants=[replay(book,t,spread,miss,opt) for t in (legacy,no_ap)]
    out['quote_stress'][label]=paired(*[z['pnl'][valid] for z in variants])
    out['quote_stress'][label]['ledgers']=[liquidity(book,z,'') for z in variants]

for tree in ('de30255','c23884c','c23884c_18_2','520ca3f','7451004','2e19f45'):
    native=read(here/tree/'replay.csv').loc[idx]
    actual=replay(native,qfrom(native))
    match(native,actual)
    out.setdefault('native_costs_turnover',{})[tree]=liquidity(native,actual,tree)
    if tree=='de30255':
        prev=actual['pnl']; full_no_a=qfrom(native); full_no_a[:,0]=0
        out['full_297_no_april']=run_paired(prev,replay(native,full_no_a)['pnl'])
        out['full_297_no_april']['stress_ledger']=liquidity(native,replay(native,full_no_a),'full')
    else:
        out.setdefault('git_paired',{})[tree]=run_paired(prev,actual['pnl'])
        out['git_paired'][tree]['quarter']=splits(prev,actual['pnl'],idx.to_period('Q'))

control_early=read(here/'7451004/replay.csv').loc[idx]
control_late=read(here/'c23884c_18_2/replay.csv').loc[idx]
assert control_early.collar_value_per_barrel.equals(control_late.collar_value_per_barrel)
control_a,control_b=control_early.hedged_pnl.to_numpy(),control_late.hedged_pnl.to_numpy()
out['strict_control_archived']=run_paired(control_a,control_b)
for name,key in keys.items():
    out['strict_control_archived'][name]=splits(control_a,control_b,key)
out['strict_control_archived']['frozen_walk_forward']={}
for begin in range(60,len(idx),45):
    use=(np.arange(len(idx))>=begin) & (np.arange(len(idx))<begin+45)
    out['strict_control_archived']['frozen_walk_forward'][str(idx[begin].date())]=paired(control_a[use],control_b[use])

components=book.filter(regex=r'^pnl_attr_').copy()
components.columns=components.columns.str.removeprefix('pnl_attr_')
if 'unexplained' not in components: raise RuntimeError('attribution missing')
def attrib(target):
    x=components.copy()
    for i,leg in enumerate(legs):
        x['future_'+leg]+=target['futures'][:,i]-old['futures'][:,i]
    x['futures_execution']+=target['costs'].sum(axis=1)-old['costs'].sum(axis=1)
    x['funding']+=target['funding']-old['funding']
    return x
def matrix(name,x,y):
    x=x.loc[valid]
    z=x.to_numpy()
    errors=np.max(np.abs(z.sum(axis=1)-y[valid]))
    assert errors<1e-6
    m=z.T@z/len(z)
    pd.DataFrame(m,index=x.columns,columns=x.columns).to_csv(here/('second_moments_'+name+'.csv'))
    net=pd.DataFrame({'standalone':m.diagonal(),'net':m.sum(axis=1),'share':m.sum(axis=1)/np.mean(y[valid]**2)},index=x.columns)
    products=pd.DataFrame(m,index=x.columns,columns=x.columns).where(np.triu(np.ones_like(m,dtype=bool),k=1)).stack()
    return {'max_reconciliation':float(errors),'factor':net.to_dict('index'),
            'largest_compensations':{str(k):float(2*v) for k,v in products.nsmallest(8).items()},
            'largest_reinforcements':{str(k):float(2*v) for k,v in products.nlargest(8).items()}}
out['attribution']={n:matrix(n,attrib(z),z['pnl']) for n,z in executions.items()}
statsrisk={}
for name,z in executions.items():
    for field in ('delta_april','delta_may','vega_april','vega_may','gamma_april','gamma_may','cross_gamma'):
        for timing in ('pre','post'):
            series=book['risk_'+timing+'_'+field].copy()
            if field.startswith('delta'):
                i=legs.index(field.split('_')[-1])
                shift=z['q'][:,i]-old['q'][:,i]
                series+=(np.r_[0,shift[:-1]] if timing=='pre' else shift)*lot
            if field.startswith('vega'): series=series/100
            s=series.dropna().to_numpy()
            statsrisk.setdefault(name,{})[timing+'_'+field]={'n':len(s),'rms':np.mean(s*s)**.5,'abs_med':float(np.median(abs(s))),'abs_p95':float(np.quantile(abs(s),.95))}
    dh=(book.risk_post_delta_april+(z['q'][:,0]-old['q'][:,0])*lot).shift()*df[:,0]+(book.risk_post_delta_may+(z['q'][:,1]-old['q'][:,1])*lot).shift()*df[:,1]
    gp=book.lagged_gamma_pnl_approx_usd.copy()
    out.setdefault('taylor_futures_rms',{})[name]={'delta':float(np.sqrt(np.nanmean(dh[valid]**2))), 'gamma_including_cross':float(np.sqrt(np.nanmean(gp[valid]**2)))}
out['risk']=statsrisk
op=pd.read_csv(detail/'attribution_options.csv',parse_dates=['date'])
op['flow']=op.lots_t_minus_1*lot*(op.current_mark-op.previous_mark)
of=op.groupby(['date','leg']).flow.sum().unstack().reindex(idx).fillna(0.)
out['held_ops']={'flow_max_recon':float(np.max(np.abs(of.sum(axis=1)-book.options_pnl))),
                 'sources':op.current_mark_source.value_counts().to_dict(),
                 'expiry':int((op.expiration==op.date.astype(str)).sum()),
                 'stale_mark_rows':int(op.current_quote_stale.fillna(False).sum()),
                 'status':book.attribution_status.value_counts().to_dict(),
                 'smile_a':book.smile_april_source.value_counts().to_dict(),
                 'smile_b':book.smile_may_source.value_counts().to_dict()}
features=pd.DataFrame({'front_future_1_lot':lot*df[:,0],'second_future_1_lot':lot*df[:,1],
                       'front_original_dynamic':old['futures'][:,0],'second_dynamic':old['futures'][:,1]},index=idx).join(of.add_prefix('option_'))
# Static ex-post multipliers of actual instrument flows. No intercept and no signal.
v=features.loc[valid]
y=b[valid]
def fit(names):
    x=v[names].to_numpy()
    norms=np.linalg.norm(x,axis=0)
    beta,_,rank,sing=np.linalg.lstsq(x/norms,-y,rcond=None)
    beta=beta/norms
    return {'rank':int(rank),'condition':float(sing[0]/sing[-1]),'beta':dict(zip(names,beta)),
            'residual':stats(y+x@beta),'in_sample_reduction':float(1-np.mean((y+x@beta)**2)/np.mean(y*y))}
out['hindsight']={'individual':{c:fit([c]) for c in v},'joint':fit(list(v)),
                  'incremental_future_lots':fit(['front_future_1_lot','second_future_1_lot'])}
lots=np.rint(list(out['hindsight']['incremental_future_lots']['beta'].values())).astype(int)
for frac in (0.25,1.):
    constrained=no_ap.copy()
    constrained[:-1]+=np.rint(lots*frac).astype(int)
    z=replay(book,constrained)
    out['hindsight'][f'integer_causal_book_ex_post_fit_{frac}']={'added_lots':np.rint(lots*frac).astype(int).tolist(),
        'pnl':run_paired(y,z['pnl'][valid]),'quarter':splits(y,z['pnl'][valid],idx[valid].to_period('Q')),'ledger':liquidity(book,z,'')}
# Hold quantities fixed, measure dependence of improvement on the residual amount of April overlay.
out['ablation_path']={}
for weight in (0.,.25,.5,.75,1.):
    target=legacy.copy(); target[:,0]=np.rint(weight*target[:,0]).astype(int)
    z=replay(book,target)
    out['ablation_path'][str(weight)]=stats(z['pnl'][valid])
out['april_overlay_mechanism']={'standalone':float(np.mean(old['futures'][valid,0]**2)),
        'cross_twice':float(2*np.mean(old['futures'][valid,0]*b[valid])),
        'execution_funding_difference_rms':float(np.sqrt(np.mean(((a-b)[valid]-old['futures'][valid,0])**2))),
        'corr_futures_changes':float(np.corrcoef(df[1:].T)[0,1])}
(here/'metrics.json').write_text(json.dumps(out,indent=2,default=lambda x: x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')
print(json.dumps({k:out[k] for k in ['april_overlay_mechanism','ledger','held_ops']},indent=2,default=str))



