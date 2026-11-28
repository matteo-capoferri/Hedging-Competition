"""Separate experiment: python -m backtest.run_backtest_leg_hedging"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from backtest.backtesting import prepare_day, select_option, evaluate_option, check_accounting
from backtest.hedge import rebalance_future, rebalance_option, target_futures
from models.estimate_iv_beta import estimate_iv_beta
from models.estimate_delta_beta import estimate_delta_beta
from sensitivities.collar_leg_sensitivities import collar_leg_sensitivities


def run_backtest_leg_hedging(dates, arguments, spot, smiles, quotes, *, sofr=None,
                            payment_date=None, barrels=1_000_000, lot_size=1_000, market_quotes=None):
    """
    INPUT:
        dates, arguments = ordered trading dates and fixed collar pricing settings.
        spot, smiles, quotes = the same market data as the original backtest.
        sofr, payment_date = optional funding data and collar payment date.
        barrels, lot_size = collar notional and barrels per traded contract.
        market_quotes = unfiltered quotes for marking/closing April options only.
            If omitted, use quotes. May retains the original filtered-quote policy.
    OUTPUT:
        result = daily P&L, costs and actual holdings for put, call and May hedge.

    April uses a put and call sized on each signed leg vega; May keeps the
    existing net-vega selection, including proxies. New April positions need
    30 days and a strike within 5% of the equivalent strike; retain until
    15 days or outside that band. Missing quotes prevent trading, not MTM.
    """
    dates = pd.DatetimeIndex(dates)
    if dates.empty or dates.hasnans or dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError("Dates must be valid, unique and chronological")
    if sofr is not None and (not sofr.index.equals(dates) or payment_date is None or payment_date < dates[-1]):
        raise ValueError("Funding dates and payment date must cover the backtest")
    contracts = arguments["contracts"]
    names = ("put", "call", "may")
    chosen = dict.fromkeys(names)
    held = dict.fromkeys(names)
    quantity = dict.fromkeys(names, 0)
    futures = dict.fromkeys(contracts, 0)
    last_prices, last_weights = {}, {}
    histories = {ticker: rows.sort_values("date") for ticker, rows in quotes.groupby("option_ticker")}
    market_quotes = quotes if market_quotes is None else market_quotes
    market_history = {ticker: rows.sort_values("date") for ticker, rows in market_quotes.groupby("option_ticker")}
    cash, previous_value = 0., 0.
    records = []
    for today in dates:
        # 1. Today's market and yesterday's positions.
        daily, settings, growth = prepare_day(today, arguments, spot, quotes, sofr, payment_date)
        old_held, old_qty, old_futures = held.copy(), quantity.copy(), futures.copy()
        old_cash = cash
        report = {}

        # 2. Signed put/call Greeks; their sum is the original collar.
        legs = collar_leg_sensitivities(today, settings, spot, smiles)
        value = legs["put"]["value"] + legs["call"]["value"]
        deltas = legs["put"]["deltas"] + legs["call"]["deltas"]
        vegas = legs["put"]["vegas"] + legs["call"]["vegas"]
        target_vegas = {"put": legs["put"]["vegas"][0], "call": legs["call"]["vegas"][0], "may": vegas[1]}

        # 3. April selects each option type near its equivalent strike.
        for name, kind in (("put", "Put"), ("call", "Call")):
            target = legs[name]["strike"]
            previous = chosen[name]
            chosen[name] = None
            report[f"target_{name}_strike"] = target
            if target is None:
                continue
            if previous is not None and (previous.expiration-today).days >= 15 and .95 <= previous.strike/target <= 1.05:
                current = daily.loc[daily.option_ticker == previous.option_ticker]
                chosen[name] = previous if current.empty else current.iloc[0]
                continue
            candidates = daily.loc[(daily.actual_underlying_ticker == contracts[0])
                & (daily.option_type == kind) & ((daily.expiration-today).dt.days >= 30)
                & (daily.strike/target).between(.95, 1.05)].copy()
            if not candidates.empty:
                candidates["distance"] = abs(candidates.strike-target)
                candidates["spread"] = candidates.option_ask-candidates.option_bid
                chosen[name] = candidates.sort_values(["distance", "spread", "option_ticker"]).iloc[0]

        # May uses exactly the existing selection and historical proxy beta rules.
        excluded, may_beta = [], None
        while True:
            option = select_option(today, contracts[1], quotes, chosen["may"], excluded)
            if option is None:
                break
            underlying = option.actual_underlying_ticker
            may_beta, _ = estimate_iv_beta(today, contracts[1], underlying, quotes)
            weights = estimate_delta_beta(today, underlying, contracts, spot, quotes)
            if may_beta is not None and weights is not None:
                last_weights[underlying] = weights
                break
            excluded.append(underlying)
        chosen["may"] = option

        # Mark both previous holdings and new candidates with the latest known quote.
        tickers = set(ticker for ticker in held.values() if ticker is not None)
        tickers.update(option.option_ticker for option in chosen.values() if option is not None)
        april_tickers = {held[n] for n in ("put", "call") if held[n] is not None}
        april_tickers.update(chosen[n].option_ticker for n in ("put", "call") if chosen[n] is not None)
        marks, greeks, iv_dates = {}, {}, {}
        for ticker in tickers:
            history = market_history[ticker] if ticker in april_tickers else histories[ticker]
            known = history.loc[(history.date <= today) & history.settlement_price.notna()]
            marks[ticker] = known.iloc[-1]
            if marks[ticker].date < today:
                warnings.warn(f"{ticker} on {today:%Y-%m-%d}: using {marks[ticker].date:%Y-%m-%d}; no trade", RuntimeWarning)
            # Reuse the latest invertible IV; execution marks need not pass smile filters.
            iv_quote = histories[ticker].loc[histories[ticker].date <= today].iloc[-1]
            marks[ticker] = marks[ticker].combine_first(iv_quote)
            if (iv_quote.expiration-today).days <= 0:
                raise ValueError(f"{ticker}: unclosed option reached expiry; settlement handling required")
            greeks[ticker] = evaluate_option(today, iv_quote, spot, quotes)
            iv_dates[ticker] = iv_quote.date

        # 4. Close a changed ticker first; failed closes keep the old hedge.
        option_cost = 0.
        for name in names:
            option = chosen[name]
            ticker = None if option is None else option.option_ticker
            report[f"selected_{name}_ticker"] = ticker
            report[f"{name}_status"] = "no_candidate" if option is None else "rebalanced"
            if held[name] is not None and held[name] != ticker:
                closing = marks[held[name]]
                if closing.date < today or not (np.isfinite(closing.option_bid)
                    and np.isfinite(closing.option_ask) and 0 <= closing.option_bid <= closing.option_ask):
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
                option.option_bid, option.option_ask, option.settlement_price,
                beta=may_beta if name == "may" else 1., barrels=barrels, lot_size=lot_size)
            option_cost += cost
            held[name] = ticker if quantity[name] else None

        # Futures hedge the delta of the collar plus ALL actual option positions.
        option_deltas = np.zeros(2)
        for name in names:
            ticker = held[name]
            if ticker is None:
                continue
            underlying = marks[ticker].actual_underlying_ticker
            weights = estimate_delta_beta(today, underlying, contracts, spot, quotes)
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
            report[f"held_{name}_quote_date"] = marks[held[name]].date if held[name] is not None else None
            report[f"{name}_target_vega"] = target_vegas[name]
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
    return result


if __name__ == "__main__":
    from main import DATA_DIR, CONTRACTS, EMISSION_DATE, CALL_STRIKE, SOFR_FILE
    from preprocessing.market_data import prepare_market_data
    from preprocessing.build_calendar import build_calendar
    from preprocessing.sofr import prepare_sofr
    from models.extract_smile import extract_smile
    from models.estimate_rho import estimate_rho
    from pricing.calculate_collar_strike_mm import calculate_collar_strike_mm
    from reporting.backtest_report import save_backtest_report

    quotes, spot = prepare_market_data(DATA_DIR, EMISSION_DATE, CONTRACTS, all_options=True)
    smiles = extract_smile(quotes.loc[quotes.actual_underlying_ticker.isin(CONTRACTS)])
    _, future, steps = build_calendar(EMISSION_DATE, CONTRACTS)
    strike = calculate_collar_strike_mm(spot.at[(EMISSION_DATE, CONTRACTS[0]), "settlement"],
        spot.at[(EMISSION_DATE, CONTRACTS[1]), "settlement"], smiles, EMISSION_DATE, CONTRACTS,
        future, steps, CALL_STRIKE, correlation=estimate_rho(EMISSION_DATE, spot, CONTRACTS))
    dates = spot.index.get_level_values("date").unique().sort_values()
    dates = dates[(dates >= EMISSION_DATE) & (dates <= future.date.max())]
    market_quotes = pd.read_parquet(DATA_DIR / "unpivoted_bid_offer_train_clean.parquet",
        columns=["date", "option_ticker", "settlement_price", "option_bid", "option_ask"])
    market_quotes["date"] = pd.to_datetime(market_quotes["date"])
    result = run_backtest_leg_hedging(dates, dict(Kp=strike, Kc=CALL_STRIKE, contracts=CONTRACTS),
        spot, smiles, quotes, sofr=prepare_sofr(SOFR_FILE, dates), payment_date=future.date.max(), market_quotes=market_quotes)
    save_backtest_report(result, Path("output/leg_hedging"))
    print("Sessions:", len(result), "Mean squared P&L:", result.hedged_pnl.pow(2).mean())
    print("Cumulative P&L:", result.hedged_pnl.sum(), "Max accounting error:", result.accounting_error.abs().max())
