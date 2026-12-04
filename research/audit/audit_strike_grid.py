
import json
from pathlib import Path
import numpy as np
import pandas as pd
from unittest.mock import patch
from audit_math_accounting import (CFG,from_tape,load_market,option,state,submission)
tape=pd.read_csv("replay_normal/submission_daily.csv",index_col="date",parse_dates=True,low_memory=False)
d=tape.index[0]
with patch("main.fixing_schedule",submission.annex_b):
    args,kw=load_market(CFG)
settings=args[1]
s=from_tape(d,settings["Kp"],settings["schedule"],args[2].settlement.to_dict(),args[3],tape)
forward=s["forwards"][s["legs"]].mean()
strikes=np.sort(np.r_[np.linspace(.1,forward,401),settings["Kp"]])
call=option(s,"Call",1,s["forwards"])
values=[option(dict(s,strikes=(k,78.)),"Put",0,s["forwards"])-call for k in strikes]
root=values[list(strikes).index(settings["Kp"])]
print("strike monotonic training bounds",float(np.min(np.diff(values))),"grid",len(strikes),"residual",root)
assert float(np.min(np.diff(values))) >= -1e-10
assert abs(root)<1e-12
data=dict(min_increment=float(np.min(np.diff(values))),grid=len(strikes),root_residual=float(root))
Path("audit_strike_grid.json").write_text(json.dumps(data,indent=2))

