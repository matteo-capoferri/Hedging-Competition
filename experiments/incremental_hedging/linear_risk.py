"""Measure the linear-selected book under the common PCHIP risk convention."""
from pathlib import Path
import numpy as np,pandas as pd,json
from experiments.futures_overlay.archive import TrainingMarket
from experiments.vega_overlay.run import Day
from experiments.incremental_hedging.interpolation import OUT,frozen_inputs
from experiments.incremental_hedging.run import types,gamma

def main():
    m=TrainingMarket()
    p,b,*_=frozen_inputs(m)
    linear=pd.read_csv(OUT/'linear_held_tape.csv',index_col='date',parse_dates=True)
    f=pd.read_csv(OUT/'linear_hedge_pchip_mark.csv',index_col='date',parse_dates=True)
    result=[]
    for i,(date,row) in enumerate(linear.iterrows()):
        day=Day(m,date,row,quote_coordinates=False)
        D=day.future_delta(day.baseline,"sm")
        v,_=day.residual(day.baseline)
        g=gamma(day,day.baseline)
        delta=D+f.loc[date,['front','second']].to_numpy(dtype=float)*m.lot
        result.append(dict(date=date,delta_front=delta[0],delta_second=delta[1],bucket_norm=np.linalg.norm(list(v.values()))/100.,
                           gamma_front=g[0],gamma_second=g[1],gamma_cross=g[2],**types(day,day.baseline)))
    x=pd.DataFrame(result).set_index('date')
    x.to_csv(OUT/'linear_risk_common_mark.csv')
    out={k:float(np.sqrt(np.mean(x[k]**2))) for k in ('delta_front','delta_second','bucket_norm','gamma_front','gamma_second','gamma_cross')}
    out['different_holding_days']=int((linear.filter(regex='^held_.*_(ticker|quantity)$').fillna('') != p.filter(regex='^held_.*_(ticker|quantity)$').fillna('')).any(axis=1).sum())
    (OUT/'linear_risk_common_mark.json').write_text(json.dumps(out,indent=2))
    print(out)
    

if __name__ == '__main__':
    main()
