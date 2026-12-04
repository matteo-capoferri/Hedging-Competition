from pathlib import Path
import json
import numpy as np
import pandas as pd
from experiments.futures_overlay.run import bootstrap,compare

p=Path("output/benchmark_robustness")
base=pd.read_csv(p/"submission_daily.csv")
ans={}
for file in sorted(p.glob("daily_cap*.csv")):
    f=pd.read_csv(file)
    name=file.stem.removeprefix("daily_")
    assert f.date.equals(base.date)
    cfg=dict()
    groups={"over_270":f.calendar_days.gt(270),"at_most_270":f.calendar_days.le(270),
            "stale":f.stale,"fresh":~f.stale,"unrebalanceable":f.unrebalanceable,
            "extreme":f.extreme}
    for k,index in groups.items():
        f0=base.hedged_pnl[index]
        f1=f.hedged_pnl[index]
        if len(f0)<20:
            continue
        cfg[k]=dict(paired=compare(f0,f1),bootstrap=bootstrap(f0,f1),
                    active_fraction=float(f.front[index].ne(0).mean()),
                    positive_lots_days=int(f.front[index].gt(0).sum()))
    zz=np.union1d(np.argsort(base.hedged_pnl.abs())[-10:],np.argsort(f.hedged_pnl.abs())[-10:])
    keep=np.setdiff1d(np.arange(len(f)),zz)
    cfg["trimmed"]=compare(base.hedged_pnl.iloc[keep],f.hedged_pnl.iloc[keep])
    ans[name]=cfg
(p/"segments.json").write_text(json.dumps(ans,indent=2))
for k,v in ans.items():
 print(k, 'early',v['over_270'],'stale',v['stale']['active_fraction'])

