"""Put/call hedging: python -m backtest.run_backtest_leg_hedging"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from config import OPTION_MIN_DAYS, OPTION_STRIKE_BAND

from backtest.backtesting import prepare_day, select_option, evaluate_option, check_accounting
from backtest.option_marks import mark_option, mark_diagnostics
from backtest.hedge import rebalance_future, rebalance_option, target_futures
from models.estimate_iv_beta import estimate_iv_beta
from models.estimate_delta_beta import estimate_delta_beta
from sensitivities.collar_leg_sensitivities import collar_leg_sensitivities


def run_backtest_leg_hedging(dates, arguments, spot, smiles, quotes, *, sofr=None,
                            payment_date=None, barrels=1_000_000, lot_size=1_000, market_quotes=None,
                            calibration_quotes=None, marking_quotes=None):
    """
    INPUT:
        dates, arguments = ordered trading dates and fixed collar pricing settings.
        spot, smiles = futures history and calibrated smiles.
        quotes = trading quotes for selection and executable bid/ask.
        calibration_quotes = quotes suitable for IVs and volatility beta estimation.
        marking_quotes = unfiltered quotes for marks and closing existing positions.
        sofr, payment_date = optional funding data and collar payment date.
        barrels, lot_size = collar notional and barrels per traded contract.
        market_quotes = legacy alias for marking_quotes.
            Missing settlements are modelled and simulate cash settlement and funding.
    OUTPUT:
        result = daily P&L, costs and holdings for put/call on both futures.

    Both futures use separate put/call hedges on each signed leg vega.
    May retains proxy selection with separate IV betas for each option. Positions need
    OPTION_MIN_DAYS calendar days and a strike within OPTION_STRIKE_BAND of
    the equivalent strike, for opening and retaining. Missing quotes prevent trading, not MTM.
    """
    dates = pd.DatetimeIndex(dates)
    if dates.empty or dates.hasnans or dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError("Dates must be valid, unique and chronological")
    if sofr is not None and (not sofr.index.equals(dates) or payment_date is None or payment_date < dates[-1]):
        raise ValueError("Funding dates and payment date must cover the backtest")
    contracts = arguments["contracts"]
    names = ("put", "call", "may_put", "may_call")
    chosen = dict.fromkeys(names)
    held = dict.fromkeys(names)
    quantity = dict.fromkeys(names, 0)
    futures = dict.fromkeys(contracts, 0)
    last_prices, last_weights = {}, {}
    calibration_quotes = quotes if calibration_quotes is None else calibration_quotes
    if marking_quotes is not None and market_quotes is not None:
        raise ValueError("Provide marking_quotes or the legacy market_quotes, not both")
    if marking_quotes is None:
        marking_quotes = quotes if market_quotes is None else market_quotes
    histories = {ticker: rows.sort_values("date")
                 for ticker, rows in marking_quotes.groupby("option_ticker")}
    cash, previous_value = 0., 0.
    records = []
    for today in dates:
        # 1. Today's market and yesterday's positions.
        daily, settings, growth = prepare_day(today, arguments, spot, quotes, sofr, payment_date)
        daily_calibration = calibration_quotes.loc[calibration_quotes.date == today]
        old_held, old_qty, old_futures = held.copy(), quantity.copy(), futures.copy()
        old_cash = cash
        report = {}

        # 2. Signed put/call Greeks; their sum is the original collar.
        legs = collar_leg_sensitivities(today, settings, spot, smiles)
        value = legs["put"]["value"] + legs["call"]["value"]
        deltas = legs["put"]["deltas"] + legs["call"]["deltas"]
        vegas = legs["put"]["vegas"] + legs["call"]["vegas"]
        target_vegas = {"put": legs["put"]["vegas"][0], "call": legs["call"]["vegas"][0],
                        "may_put": legs["put"]["vegas"][1], "may_call": legs["call"]["vegas"][1]}
        option_betas = dict.fromkeys(names, 1.)

        # 3. April selects each option type near its equivalent strike.
        for name, kind in (("put", "Put"), ("call", "Call")):
            target = legs[name]["strike"]
            previous = chosen[name]
            chosen[name] = None
            report[f"target_{name}_strike"] = target
            if target is None:
                continue
            if (previous is not None and (previous.expiration-today).days >= OPTION_MIN_DAYS
                    and 1 - OPTION_STRIKE_BAND <= previous.strike/target <= 1 + OPTION_STRIKE_BAND):
                current = daily.loc[daily.option_ticker == previous.option_ticker]
                chosen[name] = previous if current.empty else current.iloc[0]
                continue
            candidates = daily.loc[(daily.actual_underlying_ticker == contracts[0])
                & (daily.option_type == kind) & ((daily.expiration-today).dt.days >= OPTION_MIN_DAYS)
                & (daily.strike/target).between(1 - OPTION_STRIKE_BAND, 1 + OPTION_STRIKE_BAND)].copy()
            if not candidates.empty:
                candidates["distance"] = abs(candidates.strike-target)
                candidates["spread"] = candidates.option_ask-candidates.option_bid
                chosen[name] = candidates.sort_values(["distance", "spread", "option_ticker"]).iloc[0]

        # Separate May legs; preserve proxy rules and match each equivalent strike.
        for leg, kind in (("put", "Put"), ("call", "Call")):
            name = "may_" + leg
            target = legs[leg].get("strike_may")
            report[f"target_{name}_strike"] = target
            if target is None:
                chosen[name] = None
                continue
            excluded = []
            while True:
                option = select_option(today, contracts[1], quotes, chosen[name], excluded,
                                       option_type=kind,
                                       target_moneyness=target / spot.at[(today, contracts[1]), "settlement"])
                if option is None:
                    break
                underlying = option.actual_underlying_ticker
                beta, _ = estimate_iv_beta(today, contracts[1], underlying, calibration_quotes)
                weights = estimate_delta_beta(today, underlying, contracts, spot, marking_quotes)
                if beta is not None and weights is not None:
                    option_betas[name] = beta
                    last_weights[underlying] = weights
                    break
                excluded.append(underlying)
            chosen[name] = option

        # Current settlement or explicit same-day model mark; never a frozen price.
        tickers = set(ticker for ticker in held.values() if ticker is not None)
        tickers.update(option.option_ticker for option in chosen.values() if option is not None)
        daily_market = marking_quotes.loc[marking_quotes.date == today]
        marks, greeks, iv_dates = {}, {}, {}
        for ticker in tickers:
            # History supplies contract metadata only; never executable prices.
            metadata = histories[ticker].loc[histories[ticker].date <= today].iloc[-1]
            marks[ticker], greek_quote = mark_option(today, metadata, daily_calibration, daily_market, spot)
            greeks[ticker] = evaluate_option(today, greek_quote, spot, marking_quotes)
            iv_dates[ticker] = marks[ticker]['iv_date']

        # 4. Close a changed ticker first; failed closes keep the old hedge.
        option_cost = 0.
        for name in names:
            option = chosen[name]
            ticker = None if option is None else option.option_ticker
            report[f"selected_{name}_ticker"] = ticker
            report[f"{name}_status"] = "no_candidate" if option is None else "rebalanced"
            if held[name] is not None and held[name] != ticker:
                closing = marks[held[name]]
                if closing.quote_date != today:
                    report[f"{name}_status"] = "missing_closing_quote"
                    continue
                quantity[name], cost = rebalance_future(quantity[name], 0, closing.option_bid,
                    closing.option_ask, closing.settlement_price, lot_size)
                option_cost += cost
                if quantity[name] != 0:
                    report[f"{name}_status"] = "missing_closing_quote"
                    continue
                held[name] = None
            if option is None:
                continue
            if option.date < today:
                report[f"{name}_status"] = "stale_quote"
                continue
            quantity[name], cost = rebalance_option(quantity[name], target_vegas[name], greeks[ticker][1],
                option.option_bid, option.option_ask, marks[ticker].settlement_price,
                beta=option_betas[name], barrels=barrels, lot_size=lot_size,
                tolerance=arguments.get("option_rebalance_tolerance", 0.0))
            option_cost += cost
            held[name] = ticker if quantity[name] else None

        # Futures hedge the delta of the collar plus ALL actual option positions.
        option_deltas = np.zeros(2)
        for name in names:
            ticker = held[name]
            if ticker is None:
                continue
            underlying = marks[ticker].actual_underlying_ticker
            weights = estimate_delta_beta(today, underlying, contracts, spot, marking_quotes)
            if weights is None:
                warnings.warn(f"{underlying}: keeping previous delta weights on {today:%Y-%m-%d}", RuntimeWarning)
                weights = last_weights[underlying]
            last_weights[underlying] = weights
            option_deltas += quantity[name]*lot_size*greeks[ticker][0]*np.array(weights)
        future_cost = 0.
        for index, contract in enumerate(contracts):
            target = target_futures(barrels*deltas[index]+option_deltas[index], 1, lot_size)
            if futures[contract] == target == 0:
                continue
            mark = spot.loc[(today, contract)]
            futures[contract], cost = rebalance_future(futures[contract], target, mark.bid, mark.ask, mark.settlement, lot_size)
            future_cost += cost

        # 5. Yesterday's quantities earn today's MTM; new orders only add costs.
        futures_pnl = sum(old_futures[c]*lot_size*(spot.at[(today, c), "settlement"]-last_prices[c])
                          for c in contracts if old_futures[c])
        options_pnl = sum(old_qty[n]*lot_size*(marks[old_held[n]].settlement_price-last_prices[old_held[n]])
                          for n in names if old_held[n] is not None)
        interest = old_cash*(growth-1)
        collar_pnl = barrels*(value-previous_value)
        cash += futures_pnl+options_pnl+option_cost+future_cost+interest
        for name in names:
            report[f"held_{name}_ticker"] = held[name]
            report[f"held_{name}_quantity"] = quantity[name]
            report[f"held_{name}_iv_date"] = iv_dates.get(held[name])
            report[f"held_{name}_quote_date"] = marks[held[name]].quote_date if held[name] is not None else None
            report[f"held_{name}_mark_source"] = marks[held[name]].mark_source if held[name] is not None else None
            report[f"held_{name}_iv_extrapolated"] = marks[held[name]].iv_extrapolated if held[name] is not None else False
            report[f"{name}_target_vega"] = target_vegas[name]
        report.update(mark_diagnostics(marks, old_held, held))
        records.append(dict(date=today, **report, collar_value_per_barrel=value,
            delta_april=deltas[0], delta_may=deltas[1], vega_april_per_barrel=vegas[0], vega_may_per_barrel=vegas[1],
            position_april=futures[contracts[0]], position_may=futures[contracts[1]],
            collar_pnl=collar_pnl, futures_pnl=futures_pnl, options_pnl=options_pnl,
            execution_pnl=future_cost, option_execution_pnl=option_cost, interest_pnl=interest,
            hedged_pnl=collar_pnl+cash-old_cash, cash=cash, portfolio_value=barrels*value+cash))
        last_prices = {c: spot.at[(today, c), "settlement"] for c in contracts}
        last_prices.update({ticker: marks[ticker].settlement_price for ticker in held.values() if ticker is not None})
        previous_value = value
    result = pd.DataFrame(records).set_index("date")
    result["accounting_error"] = check_accounting(result)
    result.attrs["strategy"] = "put_call_both_futures"
    return result


if __name__ == "__main__":
    # Un solo percorso di caricamento, pricing e reporting, condiviso con la CLI.
    from main import cli
    cli(default_output=Path("output/leg_hedging"))
