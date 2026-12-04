"""Put/call hedging: python -m backtest.run_backtest_leg_hedging"""
import warnings
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from backtest.backtesting import prepare_day, select_option, evaluate_option, check_accounting
from backtest.option_marks import MissingOptionMark, expired_option, futures_market, mark_option, mark_diagnostics
from backtest.hedge import option_order, rebalance_future, target_option, target_futures
from backtest.option_selection import FrontOptionSelector, OptionSelectionPolicy, QuoteHistory
from backtest.pnl_attribution import RiskAttribution
from models.black76 import implied_volatility
from models.estimate_iv_beta import estimate_iv_beta
from models.estimate_delta_beta import estimate_delta_beta
from preprocessing.market_inputs import SmilePolicy, SmileResolver, UnsupportedSmile, iv_location
from preprocessing.options import filter_option_quotes
from sensitivities.collar_leg_sensitivities import collar_leg_sensitivities


def run_backtest_leg_hedging(dates, arguments, spot, smiles, quotes, *, sofr=None,
                            payment_date=None, barrels=1_000_000, lot_size=1_000, market_quotes=None,
                            smile_policy=SmilePolicy(), smile_atm_quotes=None, smile_sessions=None,
                            attribution=False, option_selection=OptionSelectionPolicy()):
    """
    INPUT:
        dates, arguments = ordered trading dates and fixed collar pricing settings.
        spot and smiles = valuation inputs; quotes = filtered calibration history.
        sofr, payment_date = optional funding data and collar payment date.
        barrels, lot_size = collar notional and barrels per traded contract.
        market_quotes = raw option tape for trades and observed marks.
            Missing settlements are modelled and simulate cash settlement and funding.
        smile_policy = collar smile rules. None reproduces the unbounded legacy carry.
        smile_atm_quotes = optional separate tape for ATM observations.
        smile_sessions = exchange sessions used to measure source age.
        attribution = optional read-only MM full revaluation and risk diagnostics.
        option_selection = front put/call selection policy; legacy by default.
    OUTPUT:
        result = daily P&L, costs and actual holdings for put, call and May hedge.

    April uses a put and call sized on each signed leg vega; May keeps the
    existing net-vega selection, including proxies. New April positions need
    30 days and a strike within 5% of the equivalent strike; retain until
    15 days or outside that band. Missing quotes prevent trading, not MTM.
    """
    started = perf_counter()
    dates = pd.DatetimeIndex(dates)
    if dates.empty or dates.hasnans or dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError("Dates must be valid, unique and chronological")
    if sofr is not None and (not sofr.index.equals(dates) or payment_date is None or payment_date < dates[-1]):
        raise ValueError("Funding dates and payment date must cover the backtest")
    contracts = arguments["contracts"]
    if attribution and arguments.get("method", "mm") != "mm":
        raise ValueError("P&L attribution requires the moment matching marking model")
    diagnostic = RiskAttribution(contracts, spot, quotes, barrels, lot_size) if attribution else None
    names = ("put", "call", "may")
    chosen = dict.fromkeys(names)
    held = dict.fromkeys(names)
    quantity = dict.fromkeys(names, 0)
    futures = dict.fromkeys(contracts, 0)
    last_prices, last_weights = {}, {}
    market_quotes = quotes if market_quotes is None else market_quotes
    resolver = SmileResolver(spot, smiles, sessions=smile_sessions,
                             quotes=market_quotes if smile_atm_quotes is None else smile_atm_quotes,
                             contracts=contracts, policy=smile_policy)
    selector = None
    if option_selection.mode != "legacy":
        selector = FrontOptionSelector(option_selection, QuoteHistory(resolver.sessions, market_quotes),
                                       barrels=barrels, lot_size=lot_size,
                                       tolerance=arguments.get("option_rebalance_tolerance", 0.))
    calibration_dates = quotes.groupby("date").indices
    market_dates = market_quotes.groupby("date").indices
    metadata = {}
    stale_sessions = dict.fromkeys(names, 0)
    cash, previous_value = 0., 0.
    records = []
    for today in dates:
        # 1. Today's market and yesterday's positions.
        _, settings, growth = prepare_day(today, arguments, spot, None, sofr, payment_date)
        daily = quotes.iloc[calibration_dates.get(today, [])]
        daily_market = market_quotes.iloc[market_dates.get(today, [])].set_index("option_ticker", drop=False)
        trading = filter_option_quotes(daily_market) if not daily_market.empty else daily_market
        if not trading.empty:
            trading = trading.loc[trading.underlying_settlement.between(0, np.inf, inclusive="neither")]
        # Keep the ticker column for the original ranking and tie-break.
        trading = trading.reset_index(drop=True)
        calibration_tickers = set(daily.option_ticker)
        old_held, old_qty, old_futures = held.copy(), quantity.copy(), futures.copy()
        old_cash = cash
        report = {}

        # 2. Signed put/call Greeks; their sum is the original collar.
        decisions = {}
        settings.update(smile_resolver=resolver, smile_decisions=decisions)
        degraded = False
        try:
            legs = collar_leg_sensitivities(today, settings, spot, smiles)
            value = legs["put"]["value"] + legs["call"]["value"]
            deltas = legs["put"]["deltas"] + legs["call"]["deltas"]
            vegas = legs["put"]["vegas"] + legs["call"]["vegas"]
            target_vegas = {"put": legs["put"]["vegas"][0], "call": legs["call"]["vegas"][0], "may": vegas[1]}
        except UnsupportedSmile as error:
            if smile_policy is None:
                raise
            degraded = True
            legs = {}
            value = np.nan
            deltas, vegas = np.full(2, np.nan), np.full(2, np.nan)
            target_vegas = dict.fromkeys(names, np.nan)
            report["collar_valuation_issue"] = str(error)
        report["collar_valuation_unsupported"] = degraded
        terminal = not degraded and today == payment_date and not (deltas.any() or vegas.any())
        held_tickers = {ticker for ticker in held.values() if ticker is not None}
        marks, greeks, iv_dates, greek_quotes = {}, {}, {}, {}
        loaded = set()
        mark_arguments = {"need_greeks": not terminal}
        if selector is not None:
            mark_arguments["invert"] = lru_cache(maxsize=None)(implied_volatility)

        def quote_for(option):
            ticker = option.option_ticker
            if ticker in loaded:
                return marks.get(ticker), greeks.get(ticker)
            loaded.add(ticker)
            if option.expiration <= today:
                expiry_rows = market_quotes.iloc[market_dates.get(option.expiration, [])]
                marks[ticker] = expired_option(option, expiry_rows, spot)
                return marks[ticker], None
            try:
                marks[ticker], greek_quote = mark_option(today, option, daily, daily_market, spot, **mark_arguments)
            except MissingOptionMark:
                if ticker in held_tickers:
                    raise
                return None, None
            if greek_quote is not None:
                if diagnostic is not None:
                    greek_quotes[ticker] = greek_quote
                try:
                    sensitivities = evaluate_option(today, greek_quote, spot, quotes)
                    if np.isfinite(sensitivities).all():
                        greeks[ticker] = sensitivities
                except ValueError:
                    pass
            iv_dates[ticker] = marks[ticker]["iv_date"]
            return marks[ticker], greeks.get(ticker)
        for contract, leg in zip(contracts, ("april", "may")):
            decision = decisions.get((today, contract))
            if decision is None:
                continue
            for field in ("source", "quality", "source_date", "age_sessions", "expiration",
                          "atm_location", "atm_shift", "proxy", "proxy_obs", "proxy_r2", "proxy_beta"):
                report[f"smile_{leg}_{field}"] = getattr(decision, field)
            if decision.source not in ("inactive", "degraded"):
                for name, sensitivity in legs.items():
                    moneyness = sensitivity.get("moneyness")
                    if moneyness is not None:
                        location = iv_location(moneyness * decision.price, decision.smile)
                        source = decision.source
                        if source == "current":
                            source = "observed" if location == "node" else location
                        report[f"smile_{leg}_{name}_iv_location"] = location
                        report[f"smile_{leg}_{name}_iv_source"] = source

        # In degraded mode retain actual positions, with normal settlement and expiry processing.
        may_beta = None
        ranked = {}
        if degraded:
            chosen = {name: metadata[ticker] if ticker is not None else None for name, ticker in held.items()}
        else:
            # 3. April selects each option type near its equivalent strike.
            for name, kind in (("put", "Put"), ("call", "Call")):
                target = legs[name]["strike"]
                previous = chosen[name]
                chosen[name] = None
                report[f"target_{name}_strike"] = target
                if selector is not None and not terminal:
                    pool = trading.loc[trading.actual_underlying_ticker.eq(contracts[0])
                                       & trading.option_type.eq(kind)] if not trading.empty else trading
                    plan = selector.select(today, target, target_vegas[name], pool, metadata.get(held[name]),
                                           quantity[name], spot.loc[(today, contracts[0])], quote_for)
                    ranked[name] = plan
                    chosen[name] = plan.option
                    report[f"{name}_selection_status"] = plan.status
                    report[f"{name}_selection_blocked_reason"] = plan.blocked_reason
                    if plan.ranking is not None:
                        for key, metric in vars(plan.ranking).items():
                            report[f"{name}_rank_{key}"] = metric
                    continue
                if target is None:
                    continue
                if previous is not None and (previous.expiration-today).days >= 15 and .95 <= previous.strike/target <= 1.05:
                    current = daily_market.loc[daily_market.option_ticker == previous.option_ticker]
                    chosen[name] = previous if current.empty else current.iloc[0]
                    continue
                candidates = trading.loc[(trading.actual_underlying_ticker == contracts[0])
                    & (trading.option_type == kind) & ((trading.expiration-today).dt.days >= 30)
                    & (trading.strike/target).between(.95, 1.05)].copy()
                if not candidates.empty:
                    candidates["distance"] = abs(candidates.strike-target)
                    candidates["spread"] = candidates.option_ask-candidates.option_bid
                    chosen[name] = candidates.sort_values(["distance", "spread", "option_ticker"]).iloc[0]

            # May uses exactly the existing selection and historical proxy beta rules.
            excluded = []
            while True:
                option = select_option(today, contracts[1], quotes, chosen["may"], excluded, trading, daily_market)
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

        # Observed marks remain usable even when a hedge Greek cannot be computed.
        tickers = held_tickers.copy()
        for option in chosen.values():
            if option is not None:
                metadata[option.option_ticker] = option
                if not terminal:
                    tickers.add(option.option_ticker)
        for ticker in tickers:
            quote_for(metadata[ticker])

        # Expiry MTM includes the strike-to-settlement gain. Transfer the resulting
        # future at the expiry settlement so that the gain is booked only once.
        deliveries_today, deliveries_before_today = {}, {}
        delivery_pnl = 0.
        for name, ticker in old_held.items():
            if ticker is None or marks[ticker].expiration > today:
                continue
            mark = marks[ticker]
            underlying = mark.actual_underlying_ticker
            lots = old_qty[name] * mark.exercise_direction
            report.update({f"{name}_expiry_ticker": ticker, f"{name}_expiry_date": mark.expiration,
                           f"{name}_expiry_source": mark.mark_source, f"{name}_expiry_mark": mark.settlement_price,
                           f"{name}_expiry_published": mark.expiry_published_price,
                           f"{name}_expiry_action": ("exercise" if old_qty[name] > 0 else "assignment") if lots else "lapse",
                           f"{name}_exercise_future": underlying if lots else None,
                           f"{name}_exercise_lots": lots})
            held[name], quantity[name] = None, 0
            if not lots:
                continue
            if mark.expiration == today:
                # The exercise deadline follows settlement. The daily quotes do
                # not establish an executable price after delivery on that day.
                deliveries_today[underlying] = deliveries_today.get(underlying, 0) + lots
            else:
                settlement, _, _ = futures_market(today, underlying, daily_market, spot)
                delivery_pnl += lots * lot_size * (settlement - mark.expiry_future_settlement)
                futures[underlying] = futures.get(underlying, 0) + lots
                deliveries_before_today[underlying] = deliveries_before_today.get(underlying, 0) + lots

        # Close a changed ticker before considering a replacement.
        option_cost = 0.
        option_turnover = 0
        for name in names:
            option = chosen[name]
            ticker = None if option is None else option.option_ticker
            report[f"selected_{name}_ticker"] = ticker
            report[f"{name}_status"] = "no_candidate" if option is None else "rebalanced"
            old = held[name]
            rejected = None
            plan = ranked.get(name)
            frozen = plan is not None and plan.freeze
            if degraded:
                report[f"{name}_status"] = "degraded_hold" if old is not None else "degraded_no_entry"
            if frozen:
                report[f"{name}_status"] = plan.status
                rejected = plan.blocked_reason
            if old is not None and not (degraded or frozen) and (old != ticker or terminal):
                closing = marks[old]
                quantity[name], cost, rejected = option_order(quantity[name], 0, closing.option_bid,
                    closing.option_ask, closing.settlement_price, lot_size)
                option_turnover += abs(old_qty[name] - quantity[name])
                option_cost += cost
                if quantity[name] != 0:
                    report[f"{name}_status"] = "missing_closing_quote"
                else:
                    held[name] = None

            if not (degraded or frozen or rejected or terminal or option is None):
                beta = may_beta if name == "may" else 1.
                hedge_vega = target_vegas[name]
                if ticker not in daily_market.index:
                    rejected = "missing_quote"
                    report[f"{name}_status"] = "stale_quote"
                elif ticker not in marks:
                    rejected = "missing_mark"
                elif hedge_vega * beta != 0 and (ticker not in greeks or greeks[ticker][1] <= 0):
                    rejected = "missing_greeks"
                else:
                    vega = greeks[ticker][1] if ticker in greeks else None
                    target = plan.ranking.lots if plan is not None else target_option(quantity[name], hedge_vega, vega,
                        beta=beta, barrels=barrels, lot_size=lot_size,
                        tolerance=arguments.get("option_rebalance_tolerance", 0.0))
                    mark = marks[ticker]
                    before_order = quantity[name]
                    quantity[name], cost, rejected = option_order(quantity[name], target, mark.option_bid,
                        mark.option_ask, mark.settlement_price, lot_size)
                    option_turnover += abs(quantity[name] - before_order)
                    option_cost += cost
                    held[name] = ticker if quantity[name] else None
            if rejected and report[f"{name}_status"] == "rebalanced":
                report[f"{name}_status"] = "execution_rejected"
            report[f"{name}_execution_rejected"] = rejected
            relevant = {c for c in (old, ticker) if c in daily_market.index}
            report[f"{name}_calibration_rejected"] = bool(relevant - calibration_tickers)
            report[f"{name}_missing_quote"] = rejected == "missing_quote"
            report[f"{name}_wide_spread"] = rejected == "wide_spread"
            report[f"{name}_missing_greeks"] = (not terminal and
                (rejected == "missing_greeks" or (held[name] is not None and held[name] not in greeks)))

        # Futures hedge the delta of the collar plus ALL actual option positions.
        option_deltas = np.zeros(2)
        # No delta target is defined when an actual holding has no Greek.
        missing_delta = not terminal and any(t is not None and t not in greeks for t in held.values())
        report["futures_rebalance_blocked"] = degraded or missing_delta
        for name in names:
            ticker = held[name]
            if terminal or missing_delta or ticker is None:
                continue
            underlying = marks[ticker].actual_underlying_ticker
            weights = estimate_delta_beta(today, underlying, contracts, spot, quotes)
            if weights is None:
                warnings.warn(f"{underlying}: keeping previous delta weights on {today:%Y-%m-%d}", RuntimeWarning)
                weights = last_weights[underlying]
            last_weights[underlying] = weights
            option_deltas += quantity[name]*lot_size*greeks[ticker][0]*np.array(weights)
        future_cost = 0.
        future_turnover = 0
        for index, contract in enumerate(contracts):
            if degraded or missing_delta:
                break
            target = target_futures(barrels*deltas[index]+option_deltas[index], 1, lot_size)
            if futures[contract] == target == 0:
                continue
            mark = spot.loc[(today, contract)]
            before_order = futures[contract]
            futures[contract], cost = rebalance_future(futures[contract], target, mark.bid, mark.ask, mark.settlement, lot_size)
            future_turnover += abs(futures[contract] - before_order)
            future_cost += cost

        # A proxy can deliver a future outside the two hedge legs. Unwind it
        # at the first available executable quote, preserving the existing delta targets.
        proxy_prices = {}
        for contract in futures:
            if contract in contracts or not (old_futures.get(contract, 0) or futures[contract]):
                continue
            price, bid, ask = futures_market(today, contract, daily_market, spot)
            proxy_prices[contract] = price
            before_order = futures[contract]
            futures[contract], cost = rebalance_future(futures[contract], 0, bid, ask, price, lot_size)
            future_turnover += abs(futures[contract] - before_order)
            future_cost += cost

        # 5. Yesterday's quantities earn today's MTM; new orders only add costs.
        futures_pnl = sum(old_futures[c]*lot_size*(spot.at[(today, c), "settlement"]-last_prices[c])
                          for c in contracts if old_futures[c])
        futures_pnl += delivery_pnl + sum(
            old_futures.get(c, 0) * lot_size * (price - last_prices[c])
            for c, price in proxy_prices.items() if old_futures.get(c, 0)
        )
        for contract, lots in deliveries_today.items():
            futures[contract] = futures.get(contract, 0) + lots
        proxy_positions = {c: q for c, q in futures.items() if c not in contracts and q}
        if proxy_positions:
            report["open_exercise_futures"] = str(proxy_positions)
        if terminal and (any(futures.values()) or any(quantity.values())):
            open_futures = {c: q for c, q in futures.items() if q}
            open_options = {held[n]: q for n, q in quantity.items() if q}
            report["terminal_open_positions"] = str(dict(futures=open_futures, options=open_options))
            warnings.warn(f"Unliquidated hedges at {today:%Y-%m-%d}: {report['terminal_open_positions']}",
                          RuntimeWarning)
        # Record hedge exposures separately so a common collar valuation can be used in comparisons.
        option_vegas = {}
        for name, ticker in held.items():
            if ticker is None:
                option_vegas[name] = 0.
                continue
            beta = 1.
            underlying = marks[ticker].actual_underlying_ticker
            if name == "may" and underlying != contracts[1]:
                if chosen[name] is not None and chosen[name].option_ticker == ticker and may_beta is not None:
                    beta = may_beta
                else:
                    beta, _ = estimate_iv_beta(today, contracts[1], underlying, quotes)
            option_vegas[name] = (quantity[name] * lot_size * greeks[ticker][1] / beta
                                  if ticker in greeks and beta is not None and beta > 0 else np.nan)
            report[f"{name}_held_exposure_unavailable"] = not np.isfinite(option_vegas[name])
        for leg, index in (("april", 0), ("may", 1)):
            delta_available = not (missing_delta or proxy_positions or (terminal and any(held.values())))
            hedge_delta = futures[contracts[index]] * lot_size + option_deltas[index] if delta_available else np.nan
            hedge_vega = option_vegas["put"] + option_vegas["call"] if index == 0 else option_vegas["may"]
            report[f"hedge_delta_{leg}"] = hedge_delta
            report[f"hedge_vega_{leg}"] = hedge_vega
            report[f"residual_delta_{leg}"] = barrels * deltas[index] + hedge_delta
            report[f"residual_vega_{leg}"] = barrels * vegas[index] + hedge_vega
        options_pnl = sum(old_qty[n]*lot_size*(marks[old_held[n]].settlement_price-last_prices[old_held[n]])
                          for n in names if old_held[n] is not None)
        interest = old_cash*(growth-1)
        collar_pnl = barrels*(value-previous_value)
        cash += futures_pnl+options_pnl+option_cost+future_cost+interest
        for name in names:
            retained = held[name]
            if retained is None or retained != old_held[name]:
                stale_sessions[name] = 0
            elif marks[retained].quote_date != today:
                stale_sessions[name] += 1
            else:
                stale_sessions[name] = 0
            report[f"{name}_stale_sessions"] = stale_sessions[name]
            report[f"held_{name}_ticker"] = held[name]
            report[f"held_{name}_quantity"] = quantity[name]
            report[f"held_{name}_iv_date"] = iv_dates.get(held[name])
            report[f"held_{name}_quote_date"] = marks[held[name]].quote_date if held[name] is not None else None
            report[f"held_{name}_mark_source"] = marks[held[name]].mark_source if held[name] is not None else None
            report[f"held_{name}_iv_extrapolated"] = marks[held[name]].iv_extrapolated if held[name] is not None else False
            report[f"{name}_target_vega"] = target_vegas[name]
            report[f"residual_vega_{name}_leg"] = barrels * target_vegas[name] + option_vegas[name]
        report.update(mark_diagnostics(marks, old_held, held))
        report["theoretical_mark"] = report["model_option_marks"] > 0
        entry = dict(date=today, **report, collar_value_per_barrel=value,
            front_future_settlement=spot.at[(today, contracts[0]), "settlement"],
            second_future_settlement=spot.at[(today, contracts[1]), "settlement"],
            delta_april=deltas[0], delta_may=deltas[1], vega_april_per_barrel=vegas[0], vega_may_per_barrel=vegas[1],
            position_april=futures[contracts[0]], position_may=futures[contracts[1]],
            futures_turnover_lots=future_turnover, options_turnover_lots=option_turnover,
            collar_pnl=collar_pnl, futures_pnl=futures_pnl, options_pnl=options_pnl,
            execution_pnl=future_cost, option_execution_pnl=option_cost, interest_pnl=interest,
            hedged_pnl=collar_pnl+cash-old_cash, cash=cash, portfolio_value=barrels*value+cash)
        if diagnostic is not None:
            old_book = {name: (t, old_qty[name]) for name, t in old_held.items() if t is not None}
            new_book = {name: (t, quantity[name]) for name, t in held.items() if t is not None}
            if terminal:
                # The trading strategy only needs marks to exit. Attribution can also use today's IV.
                for ticker in held_tickers:
                    if marks[ticker].expiration > today and ticker not in greek_quotes:
                        _, quote = mark_option(today, metadata[ticker], daily, daily_market, spot)
                        if quote is not None:
                            greek_quotes[ticker] = quote
            pre_futures = old_futures.copy()
            for deliveries in (deliveries_before_today, deliveries_today):
                for contract, lots in deliveries.items():
                    pre_futures[contract] = pre_futures.get(contract, 0) + lots
            moves = [old_futures[c] * lot_size * (spot.at[(today, c), "settlement"] - last_prices[c])
                     if old_futures[c] else 0. for c in contracts]
            moves.append(sum(old_futures[c] * lot_size * (p - last_prices[c])
                             for c, p in proxy_prices.items() if old_futures.get(c, 0)))
            entry.update(diagnostic.record(today, entry, settings, old_book=old_book, new_book=new_book,
                         marks=marks, greek_quotes=greek_quotes, daily=daily, old_futures=pre_futures,
                         new_futures=futures, futures_moves=moves, delivery_pnl=delivery_pnl,
                         last_weights=last_weights))
        records.append(entry)
        last_prices = {c: spot.at[(today, c), "settlement"] for c in contracts}
        last_prices.update(proxy_prices)
        for contract in deliveries_today:
            if contract not in last_prices:
                last_prices[contract] = futures_market(today, contract, daily_market, spot)[0]
        last_prices.update({ticker: marks[ticker].settlement_price for ticker in held.values() if ticker is not None})
        previous_value = value
    result = pd.DataFrame(records).set_index("date")
    result["accounting_error"] = check_accounting(result, supported=~result.collar_valuation_unsupported)
    hedge_cash = result[["futures_pnl", "options_pnl", "execution_pnl", "option_execution_pnl", "interest_pnl"]].sum(
        axis=1, skipna=False
    )
    cash_change = result.cash - result.cash.shift(fill_value=0.)
    if not np.allclose(hedge_cash, cash_change, rtol=0., atol=1e-6):
        raise ValueError("Hedge cash does not reconcile")
    result.attrs["strategy"] = "put_call" if selector is None else f"put_call_{option_selection.mode}"
    result.attrs["option_selection"] = option_selection.mode
    result.attrs["runtime_seconds"] = perf_counter() - started
    if diagnostic is not None:
        result.attrs["attribution_options"] = diagnostic.option_rows
        result.attrs["attribution_seconds"] = diagnostic.seconds
    return result


if __name__ == "__main__":
    # Un solo percorso di caricamento, pricing e reporting, condiviso con la CLI.
    from main import cli
    cli(default_output=Path("output/leg_hedging"))
