from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backtest.run_backtest_leg_hedging import run_backtest_leg_hedging
from config import TRAIN, add_data_args, selected_config
from models.estimate_rho import estimate_rho
from models.extract_smile import extract_smile
from plot_smiles import plot_smiles
from preprocessing.build_calendar import build_calendar, fixing_schedule, ice_sessions
from preprocessing.market_data import load_market_data
from preprocessing.sofr import prepare_sofr
from pricing.calculate_collar_strike import calculate_collar_strike
from pricing.calculate_collar_strike_mm import calculate_collar_strike_mm
from reporting.backtest_report import save_backtest_report


def load_market(config, *, compare_mc=False):
    paths = {"--parquet": config.parquet, "--excel": config.excel, "--sofr": config.sofr}
    missing = [flag for flag, path in paths.items() if path is None or not path.is_file()]
    if missing:
        raise ValueError(f"Provide an existing file for {', '.join(missing)}")

    issue, contracts = config.emission_date, config.contracts
    schedule = fixing_schedule(config)
    _, future, steps = build_calendar(issue, contracts, schedule)
    last = schedule.date.iloc[-1]
    market = load_market_data(config)
    spot = market.spot
    dates = ice_sessions(issue, last)
    required = pd.MultiIndex.from_product([dates, contracts])
    prices = spot.settlement.reindex(required)
    invalid = prices.index[~np.isfinite(prices) | (prices <= 0)]
    if len(invalid):
        raise ValueError(f"Missing or invalid futures settlement: {invalid[0]}")
    sofr = prepare_sofr(config.sofr, dates)

    calibration_quotes = market.calibration_quotes.loc[market.calibration_quotes.date <= last]
    trading_quotes = market.trading_quotes.loc[market.trading_quotes.date <= last]
    marking_quotes = market.marking_quotes.loc[market.marking_quotes.date <= last]
    smiles = extract_smile(calibration_quotes.loc[
        calibration_quotes.actual_underlying_ticker.isin(contracts)])
    for ticker in contracts:
        if issue not in smiles.get(ticker, {}):
            raise ValueError(f"Missing initial smile for {ticker} on {issue.date()}")
    inputs = (*(spot.at[(issue, c), "settlement"] for c in contracts),
              smiles, issue, contracts, future, steps, config.call_strike)
    rho = estimate_rho(issue, spot, contracts)
    strike = calculate_collar_strike_mm(*inputs, correlation=rho)
    if compare_mc:
        mc = calculate_collar_strike(*inputs, correlation=rho, n_paths=100_000, seed=42)
        print(f"Kput MC: {mc:.12f} | Kput MM: {strike:.12f}")

    settings = dict(Kp=strike, Kc=config.call_strike, contracts=contracts, schedule=schedule)
    return (dates, settings, spot, smiles, trading_quotes), dict(
        sofr=sofr, payment_date=last, marking_quotes=marking_quotes,
        calibration_quotes=calibration_quotes,
        barrels=config.notional, lot_size=config.lot_size)


def main(data_dir=None, output_dir=Path("output/backtest"), *, config=TRAIN, show=True):
    if data_dir is not None:
        config = config.with_data_dir(data_dir)
    args, kwargs = load_market(config, compare_mc=True)
    backtest = run_backtest_leg_hedging(*args, **kwargs)
    initial_value = config.notional * backtest.collar_value_per_barrel.iloc[0]
    if not abs(initial_value) < 0.01:
        raise ValueError(f"Initial collar value: {initial_value:.6f} USD")
    save_backtest_report(backtest, output_dir)
    print(f"{len(backtest)} sessions through {backtest.index[-1]:%Y-%m-%d}; "
          f"hedged MSE: {backtest.hedged_pnl.pow(2).mean(skipna=False):,.2f} USD²")
    if show:
        smiles = args[3]
        plot_smiles({c: smiles[c][config.emission_date] for c in config.contracts}, config.emission_date)
        plt.show()
    return backtest


def cli(default_output=Path("output/backtest")):
    parser = ArgumentParser()
    add_data_args(parser)
    parser.add_argument("--output-dir", type=Path, default=default_output)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    try:
        main(output_dir=args.output_dir, config=selected_config(args), show=not args.no_show)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    cli()
