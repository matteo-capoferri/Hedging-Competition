"""Factorial replay of linear versus PCHIP on the identical frozen collar."""
from hashlib import sha256
from importlib import import_module, util
import json
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments.futures_overlay.archive import AUDIT, ROOT, TrainingMarket
from experiments.futures_overlay.run import bootstrap, compare, ledger, scores, splits
from backtest.run_backtest_leg_hedging import run_backtest_leg_hedging


OUT=AUDIT.parent/"incremental_hedging"


def frozen_inputs(market):
    folder=AUDIT/"c23884c_18_2"
    source=folder/"replay.csv"
    pinned=AUDIT.parent/"futures_overlay"
    manifest=json.loads((pinned/"manifest_futures.json").read_text())
    reference=pinned/"benchmark_daily.csv"
    checks={reference:manifest["files"]["output/futures_overlay/benchmark_daily.csv"],
            source:"bf9c0404038aa0c49810ee568b849e65f89bc35872a3b86fbe64d01bfc4fec87"}
    for path,expected in checks.items():
        if sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError(f"Reference input does not match the retained benchmark: {path}")
    base=pd.read_csv(source,index_col="date",parse_dates=True)
    ref=pd.read_csv(reference,index_col="date",parse_dates=True)
    assert base.index.equals(market.dates) and len(base)==297
    raw=market.spot[["bid","ask","settlement"]].unstack().reindex(base.index)
    fut=np.stack([raw[k].reindex(columns=market.contracts).to_numpy() for k in ("bid","ask","settlement")],axis=1)
    return base,ref,fut,market.kw["sofr"].cash_growth.to_numpy(),{str(k.relative_to(ROOT)):v for k,v in checks.items()}


def load_working_linear():
    spec=util.spec_from_file_location("working_linear_select_vols",ROOT/"pricing"/"select_vols.py")
    mod=util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.select_vols


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    m=TrainingMarket()
    pchip,ref,fut,growth,hashes=frozen_inputs(m)
    module=import_module("pricing.make_collar_pricer_mm")
    # Change only smile interpolation inside this run. Preserve Kp, Kc and the
    # archived rules for selection, execution, marks and market data fallbacks.
    with patch.object(module,"select_vols",load_working_linear()):
        linear=run_backtest_leg_hedging(m.dates,m.settings,m.spot,m.smiles,m.trading,**m.kw)
    assert linear.index.equals(pchip.index)
    variants={}
    results={}
    for h,held in (("pchip",pchip),("linear",linear)):
        for v,marked in (("pchip",pchip),("linear",linear)):
            name=f"{h}_hedge_{v}_mark"
            book=held.copy()
            book["collar_value_usd"]=marked.collar_value_per_barrel*m.barrels
            book["collar_pnl"]=marked.collar_pnl
            qty=held[["position_april","position_may"]].to_numpy(dtype=int,copy=True)
            qty[:,0]=0
            result=ledger(book,qty,fut,growth,m.lot)
            results[name]=result.hedged_pnl
            val=scores(result.hedged_pnl)
            val.update(paired=compare(ref.hedged_pnl,result.hedged_pnl),
                       maturity=splits(ref.hedged_pnl,result.hedged_pnl,pd.cut((m.dates[-1]-m.dates).days,[-1,90,180,270,500])),
                       costs=float(-result.futures_execution.sum()-book.option_execution_pnl.sum()),
                       options_turnover=int(sum((np.where(held[f"held_{slot}_ticker"].fillna("").eq(
                            held[f"held_{slot}_ticker"].fillna("").shift(fill_value="")),
                            held[f"held_{slot}_quantity"].diff().fillna(held[f"held_{slot}_quantity"]).abs(),
                            held[f"held_{slot}_quantity"].abs()+held[f"held_{slot}_quantity"].shift(fill_value=0).abs())).sum()
                            for slot in ("put","call","may_put","may_call"))),
                       futures_turnover=[int(result.turnover_front.sum()),int(result.turnover_second.sum())],
                       peak_futures=result[["front","second"]].abs().max().astype(int).tolist(),
                       peak_options=int(held.filter(regex=r"^held_.*_quantity$").abs().max().max()),
                       max_reconciliation=float(result.accounting_error.abs().max()),
                       bootstrap=bootstrap(ref.hedged_pnl,result.hedged_pnl))
            variants[name]=val
            result.to_csv(OUT/f"{name}.csv")
    np.testing.assert_allclose(results["pchip_hedge_pchip_mark"],ref.hedged_pnl,rtol=0.,atol=2e-7)
    marks=linear.collar_value_per_barrel-pchip.collar_value_per_barrel
    sensitivities=pd.DataFrame(index=pchip.index)
    for k in ("collar_value_per_barrel","delta_april","delta_may","vega_april_per_barrel","vega_may_per_barrel"):
        for tag,arr in (("pchip",pchip),("linear",linear)):
            sensitivities[f"{tag}_{k}"]=arr[k]
    sensitivities.to_csv(OUT/"interpolation_sensitivities.csv")
    benchmark=dict(input_sha256=hashes,Kp=m.settings["Kp"],Kc=m.settings["Kc"],lot=m.lot,barrels=m.barrels,
                   roll=m.settings["schedule"].future_ticker.value_counts().to_dict(),score="mean daily squared P&L USD^2",
                   first=str(m.dates[0].date()),last=str(m.dates[-1].date()),reference=variants["pchip_hedge_pchip_mark"])
    (OUT/"benchmark.json").write_text(json.dumps(benchmark,indent=2))
    (OUT/"interpolation.json").write_text(json.dumps(dict(variants=variants,mark_rms_usd=float(np.sqrt((marks**2).mean())*m.barrels),
                    inception_linear_minus_pchip_usd=float(marks.iloc[0]*m.barrels),max_mark_diff_usd=float(marks.abs().max()*m.barrels)),indent=2))
    linear.to_csv(OUT/"linear_held_tape.csv")
    print({k:round(v["mse"]/1e6,4) for k,v in variants.items()},flush=True)


if __name__=="__main__":
    main()

