"""Verify the linear and PCHIP bucket Greeks against their own pricers."""
from functools import partial
from importlib import import_module
import json
from unittest.mock import patch

import numpy as np
from experiments.futures_overlay.archive import TrainingMarket
from experiments.vega_overlay import risk
from .interpolation import OUT, frozen_inputs, load_working_linear


def main():
    m=TrainingMarket()
    tape,*_=frozen_inputs(m)
    mod=import_module("pricing.make_collar_pricer_mm")
    linear=load_working_linear()
    a=risk.smile_weights
    summary={}
    for name in ("pchip","linear"):
        interp=linear if name=="linear" else mod.select_vols
        weights=partial(a,interpolation="linear") if name=="linear" else a
        checks=[]
        with patch.object(mod,"select_vols",interp),patch.object(risk,"select_vols",interp),patch.object(risk,"smile_weights",weights):
            for i in (*range(0,297,23),279,292,294,296):
                day=m.dates[i]
                state=m.collar(day)
                item=risk.Risk(state,risk.calibration(m,day),m.contracts)
                buckets,*_=item.exposures()
                level,error,skew=item.audit(buckets)
                checks.append(dict(date=str(day.date()),parallel_error=error,skew_error=skew,parallel=level))
        summary[name]=dict(checks=checks,max_parallel_error=max(r["parallel_error"] for r in checks),
                          max_skew_error=max(r["skew_error"] for r in checks))
    (OUT/"greek_checks.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print({k:(v["max_parallel_error"],v["max_skew_error"]) for k,v in summary.items()},flush=True)


if __name__=="__main__":
    main()

