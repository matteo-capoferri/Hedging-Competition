"""Reproduce the pinned PCHIP strategy from raw inputs, with the front at zero."""
import argparse
from dataclasses import replace
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
from unittest.mock import patch
import warnings

import numpy as np
import pandas as pd

from experiments.futures_overlay.archive import AUDIT, ROOT, SOURCE_COMMIT, TRAIN
from experiments.futures_overlay.run import ledger, scores
from backtest.run_backtest_leg_hedging import run_backtest_leg_hedging
from config import TEST, add_data_args, selected_config
from preprocessing.build_calendar import ice_sessions
from preprocessing.sofr import prepare_sofr
from .lifecycle import cash_index_table
from .operational import run_pchip

OUT=AUDIT.parent/"benchmark_robustness"


def annex_b(config):
    month=pd.Period(config.averaging_month,freq="M")
    days=ice_sessions(month.start_time,month.end_time)
    preceding=days[days<config.front_expiry]
    if config.front_expiry not in days or len(preceding)<2:
        raise ValueError("The front expiry must be in the fixing schedule, after two fixing dates")
    return pd.DataFrame(dict(date=days,future_ticker=np.where(days<=preceding[-2],*config.contracts)))


def train_config():
    return replace(TRAIN,excel=ROOT.parent/"COJ21_COZ22_historical_series.xlsx",
                   parquet=ROOT.parent/"unpivoted_bid_offer_train_clean.parquet",sofr=ROOT/"data"/"SOFR.csv")


def futures_tape(spot,dates,contracts):
    rows=spot[["bid","ask","settlement"]].unstack().reindex(dates)
    return np.stack([rows[k].reindex(columns=contracts).to_numpy() for k in ("bid","ask","settlement")],axis=1)


def native_replay(config, operational_mode=None, final_futures=None):
    runner=import_module("main")
    with patch.object(runner,"fixing_schedule",annex_b):
        args,kw=runner.load_market(config)
    if operational_mode is not None:
        cash_days = pd.date_range(args[0][0], args[0][-1])
        cash_index = prepare_sofr(config.sofr, cash_days).cash_growth.cumprod()
        result = run_pchip(*args, **kw, mode=operational_mode, final_futures=final_futures,
                          event_cash_index=cash_index, last_trade_dates={config.contracts[0]: config.front_expiry})
        return args[1], result, result
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message=r".*: using filtered quote.*",category=RuntimeWarning)
        book=run_backtest_leg_hedging(*args,**kw)
    book["collar_value_usd"]=book.collar_value_per_barrel*config.notional
    fut=futures_tape(args[2],book.index,config.contracts)
    growth=kw["sofr"].cash_growth.to_numpy()
    native=book[["position_april","position_may"]].to_numpy(dtype=int,copy=True)
    full=ledger(book,native,fut,growth,config.lot_size)
    np.testing.assert_allclose(full.hedged_pnl,book.hedged_pnl,rtol=0.,atol=2e-7)
    native[:,0]=0
    return args[1],book,ledger(book,native,fut,growth,config.lot_size)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    add_data_args(parser)
    parser.add_argument("--output-dir",type=Path,default=OUT)
    parser.add_argument("--mode", choices=("normal", "emergency", "cap2"), default="normal")
    parser.add_argument("--final-future-settlements", type=Path,
                        help="Official ICE CSV: ticker,last_trade_date,publication_date,cash_index")
    parser.add_argument("--verify-benchmark", action="store_true", help="Require exact training replay")
    args=parser.parse_args()
    config=selected_config(args)
    if args.config=="train":
        standard=train_config()
        config=replace(config,excel=standard.excel if args.excel is None and args.data_dir is None else config.excel,
                       parquet=standard.parquet if args.parquet is None and args.data_dir is None else config.parquet,
                       sofr=standard.sofr if args.sofr is None else config.sofr)
    else:
        if args.parquet is None or args.sofr is None:
            parser.error("Provide the reserved Parquet, Excel and SOFR files explicitly for test")
        if args.excel is None and args.data_dir is None:
            parser.error("Provide --excel or --data-dir for test")
        if Path(config.parquet).resolve()==train_config().parquet.resolve():
            parser.error("Test requires a separate Parquet file")
    try:
        settings,book,result=native_replay(config, args.mode, cash_index_table(args.final_future_settlements))
    except ValueError as exc:
        parser.error(str(exc))
    report=dict(configuration=args.config,mode=args.mode,commit=SOURCE_COMMIT,Kp=settings["Kp"],Kc=settings["Kc"],
                roll=settings["schedule"].future_ticker.value_counts().to_dict(),
                first=str(book.index[0].date()),last=str(book.index[-1].date()),
                notional=config.notional,lot=config.lot_size,
                costs=float(-result.execution_pnl.sum()-book.option_execution_pnl.sum()),
                expiry_sessions=int(result.clearing_events.ne("[]").sum()),
                terminal_positions=result.futures_positions.iloc[-1],
                terminal_open_options=int(result.open_options.iloc[-1]),
                fully_closed=bool(result.futures_positions.iloc[-1]=="{}" and not result.open_options.iloc[-1]),
                max_accounting_error=float(result.accounting_error.abs().max()),**scores(result.hedged_pnl))
    standard_replay = (args.config == "train" and args.mode == "normal" and not args.final_future_settlements
                       and all(f is None for f in (args.parquet, args.sofr, args.excel, args.data_dir)))
    if args.verify_benchmark and (args.config != "train" or args.mode != "normal"):
        parser.error("--verify-benchmark requires --config train --mode normal")
    if standard_replay or args.verify_benchmark:
        frozen=AUDIT.parent/"futures_overlay"/"benchmark_daily.csv"
        if frozen.is_file():
            known="485d71df540815487588cf922be3a0539cb2da32ae8ac9b807b8cff662f0422f"
            if sha256(frozen.read_bytes()).hexdigest()!=known:
                raise ValueError("Archived benchmark SHA-256 differs")
            ref=pd.read_csv(frozen,index_col="date",parse_dates=True)
            assert result.index.equals(ref.index)
            np.testing.assert_allclose(result.hedged_pnl,ref.hedged_pnl,rtol=0.,atol=2e-7)
            np.testing.assert_array_equal(result[["front", "second"]], ref[["front", "second"]])
            report["frozen_max_daily_error"]=float((result.hedged_pnl-ref.hedged_pnl).abs().max())
        np.testing.assert_allclose(report["mse"],443806178.1091356,rtol=0.,atol=.01)
    args.output_dir.mkdir(exist_ok=True,parents=True)
    result.to_csv(args.output_dir/"submission_daily.csv")
    (args.output_dir/"submission.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()

