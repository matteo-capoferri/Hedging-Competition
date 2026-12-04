from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.optimize import brentq

p=Path("output/benchmark_robustness")
x=pd.read_csv(p/"instrument_pnl.csv",index_col="date")
q=pd.read_csv(p/"quote_coordinate_pnl.csv",index_col="date")
z=pd.read_csv(p/"coordinate_inputs.csv",index_col="date")
a=pd.read_csv("output/futures_overlay/attribution_sticky_moneyness_0.00.csv",index_col="date")
out={}
for name,mask in (("all",np.ones(len(x),bool)),("fully_observed",(z.model_positions.eq(0)&z.index.to_series().gt(z.index[0])).to_numpy()),
                  ("model_present",z.model_positions.gt(0).to_numpy())):
    parts=x.loc[mask]
    qq=q.loc[mask]
    oo=parts.observed_options+parts.modeled_options
    out[name]=dict(collar_second=float(np.mean(parts.collar**2)),options_second=float(np.mean(oo**2)),
        collar_plus_options_second=float(np.mean((parts.collar+oo)**2)),
        collar_options_corr=float(parts.collar.corr(oo)),
        collar_options_futures_second=float(np.mean((parts.collar+oo+parts.futures)**2)),
        quote_block_second=float(np.mean((qq.futures_fixed_matched_quotes+qq.collar_observed_quote_move+qq.observed_options)**2)),
        quote_residual_second=float(np.mean(qq.collar_quote_residual**2)),
        cross_quote_F_observed=float(2*np.mean(qq.futures_fixed_matched_quotes*(qq.collar_observed_quote_move+qq.observed_options))))
def b76(f,v):
    w=v*np.sqrt(.6); z=np.log(f/50.)/w+w/2
    return f*ndtr(z)-50*ndtr(z-w)
old=b76(50.,.3)
middle=b76(51.,.3)
inv=brentq(lambda v:b76(51.,v)-old,.001,4.)
out["fixed_quote_demo"]=dict(F0=50.,F1=51.,iv0=.3,iv1=inv,mark=old,reallocated_delta=middle-old,
    reallocated_iv=b76(51.,inv)-middle)
old_stress=json.loads(Path("output/incremental_hedging/pnl_diagnostics.json").read_text())["corr_stress"]
out["statistical_attribution_stress"]=old_stress
(p/"contrast_summary.json").write_text(json.dumps(out,indent=2))
for k,v in out.items():
 print(k,v)

