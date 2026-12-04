from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backtest.run_backtest_leg_hedging import run_backtest_leg_hedging
from backtest.option_selection import MODES, OptionSelectionPolicy
from config import TRAIN, add_data_args, selected_config
from models.estimate_rho import estimate_rho
from models.extract_smile import extract_smile
from plot_smiles import plot_smiles
from preprocessing.build_calendar import build_calendar, fixing_schedule, ice_sessions
from preprocessing.market_data import load_market_data
from preprocessing.market_inputs import SmilePolicy, SmileResolver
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
    quotes, spot, raw = load_market_data(config)
    dates = ice_sessions(issue, last)
    required = pd.MultiIndex.from_product([dates, contracts])
    prices = spot.settlement.reindex(required)
    invalid = prices.index[~np.isfinite(prices) | (prices <= 0)]
    if len(invalid):
        raise ValueError(f"Missing or invalid futures settlement: {invalid[0]}")
    sofr = prepare_sofr(config.sofr, dates)

    quotes = quotes.loc[quotes.date <= last]
    raw = raw.loc[raw.date <= last]
    smiles = extract_smile(quotes.loc[quotes.actual_underlying_ticker.isin(contracts)], include_expiries=True)
    resolver = SmileResolver(spot, smiles)
    issue_smiles = {}
    for ticker in contracts:
        decision = resolver.resolve(issue, ticker, True)
        if decision.source != "current":
            raise ValueError(f"Missing initial smile for {ticker} on {issue.date()}")
        issue_smiles[ticker] = {issue: decision.smile}
    inputs = (*(spot.at[(issue, c), "settlement"] for c in contracts),
              issue_smiles, issue, contracts, future, steps, config.call_strike)
    rho = estimate_rho(issue, spot, contracts)
    strike = calculate_collar_strike_mm(*inputs, correlation=rho)
    if compare_mc:
        mc = calculate_collar_strike(*inputs, correlation=rho, n_paths=100_000, seed=42)
        print(f"Kput MC: {mc:.12f} | Kput MM: {strike:.12f}")

    settings = dict(Kp=strike, Kc=config.call_strike, contracts=contracts, schedule=schedule)
    return (dates, settings, spot, smiles, quotes), dict(
        sofr=sofr, payment_date=last, market_quotes=raw,
        barrels=config.notional, lot_size=config.lot_size,
        smile_sessions=ice_sessions(min(spot.index.get_level_values(0).min(), issue), last))


def main(data_dir=None, output_dir=Path("output/backtest"), *, config=TRAIN, show=True,
         smile_policy=SmilePolicy(), attribution=False, option_selection=OptionSelectionPolicy()):
    if data_dir is not None:
        config = config.with_data_dir(data_dir)
    args, kwargs = load_market(config, compare_mc=not attribution)
    backtest = run_backtest_leg_hedging(*args, **kwargs, smile_policy=smile_policy, attribution=attribution,
                                        option_selection=option_selection)
    initial_value = config.notional * backtest.collar_value_per_barrel.iloc[0]
    if not abs(initial_value) < 0.01:
        raise ValueError(f"Initial collar value: {initial_value:.6f} USD")
    save_backtest_report(backtest, output_dir)
    mse = backtest.hedged_pnl.pow(2).mean(skipna=False)
    missing_pnl = backtest.hedged_pnl.isna().sum()
    print(f"{len(backtest)} sessions through {backtest.index[-1]:%Y-%m-%d}")
    if missing_pnl:
        print(f"Full-period hedged MSE unavailable: {missing_pnl} unsupported daily P&L observations")
    else:
        print(f"Hedged MSE: {mse:,.2f} USD²")
    if show:
        smiles = args[3]
        resolver = SmileResolver(args[2], smiles)
        plot_smiles({c: resolver.resolve(config.emission_date, c, True).smile
                     for c in config.contracts}, config.emission_date)
        plt.show()
    return backtest


def cli(default_output=Path("output/backtest")):
    parser = ArgumentParser()
    add_data_args(parser)
    parser.add_argument("--output-dir", type=Path, default=default_output)
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--attribution", action="store_true", help="Export MM P&L attribution and portfolio risk")
    parser.add_argument("--option-selection", choices=MODES, default="legacy")
    parser.add_argument("--option-alpha", type=float, default=OptionSelectionPolicy.alpha)
    parser.add_argument("--option-max-lots", type=int, default=OptionSelectionPolicy.max_lots)
    parser.add_argument("--smile-max-carry", type=int, default=SmilePolicy.max_carry_sessions)
    parser.add_argument("--smile-max-adjusted", type=int, default=SmilePolicy.max_adjusted_sessions)
    parser.add_argument("--no-smile-proxy", action="store_true")
    args = parser.parse_args()
    try:
        policy = SmilePolicy(args.smile_max_carry, args.smile_max_adjusted, not args.no_smile_proxy)
        selection = OptionSelectionPolicy(args.option_selection, alpha=args.option_alpha, max_lots=args.option_max_lots)
        main(output_dir=args.output_dir, config=selected_config(args), show=not args.no_show,
             smile_policy=policy, attribution=args.attribution, option_selection=selection)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    cli()
