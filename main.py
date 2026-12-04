
import numpy as np
import pandas as pd

from models.estimate_rho import estimate_rho
from models.extract_smile import extract_smile
from preprocessing.build_calendar import build_calendar, fixing_schedule, ice_sessions
from preprocessing.market_data import load_market_data
from preprocessing.sofr import prepare_sofr
from pricing.calculate_collar_strike import calculate_collar_strike
from pricing.calculate_collar_strike_mm import calculate_collar_strike_mm


def load_market(config, *, compare_mc=False, through=None):
    paths = {"--parquet": config.parquet, "--excel": config.excel, "--sofr": config.sofr}
    missing = [flag for flag, path in paths.items() if path is None or not path.is_file()]
    if missing:
        raise ValueError(f"Provide an existing file for {', '.join(missing)}")

    issue, contracts = config.emission_date, config.contracts
    schedule = fixing_schedule(config)
    _, future, steps = build_calendar(issue, contracts, schedule)
    last = schedule.date.iloc[-1]
    end = last if through is None else min(pd.Timestamp(through), last)
    dates = ice_sessions(issue, end)
    if dates.empty or dates[0] != issue or dates[-1] != end:
        raise ValueError(f"Replay endpoints must be ICE sessions: {issue} to {end}")
    market = load_market_data(config, through=end)
    spot = market.spot
    required = pd.MultiIndex.from_product([dates, contracts])
    prices = spot.settlement.reindex(required)
    needed = prices.index.get_level_values(0) <= config.front_expiry
    needed |= prices.index.get_level_values(1) != contracts[0]
    invalid = prices.index[needed & (~np.isfinite(prices) | (prices <= 0))]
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


def cli(default_output=None):
    """Run the audited normal entry point."""
    from experiments.benchmark_robustness.submission import main

    main()


if __name__ == "__main__":
    cli()
