"""Operational runner for archived c23884c PCHIP conventions."""
import numpy as np
import pandas as pd
from config import OPTION_MIN_DAYS, OPTION_STRIKE_BAND

from backtest.backtesting import prepare_day, select_option, evaluate_option, check_accounting
from backtest.option_marks import mark_option, mark_diagnostics
from backtest.hedge import rebalance_future, target_futures
from models.estimate_iv_beta import estimate_iv_beta
from models.estimate_delta_beta import estimate_delta_beta
from models.black76 import black_76
from models.extract_smile import smile_nodes
from sensitivities.collar_leg_sensitivities import collar_leg_sensitivities
from experiments.futures_overlay.market_risk import HeldOption


from .emergency import collar_reprice, option_risk, option_vectors, recovery, substitute
from .lifecycle import UnsupportedSettlement, future_market, option_delivery
from .protection import economic_grid, choose_front


def run_pchip(dates, arguments, spot, smiles, quotes, *, sofr=None, payment_date=None,
              barrels=1_000_000, lot_size=1_000, marking_quotes=None,
              calibration_quotes=None, final_futures=None, mode="normal", order_capacity=None,
              assess_roll=False, event_cash_index=None, last_trade_dates=None):
    """Pinned PCHIP benchmark selection with explicit clearing and optional recovery."""
    if mode not in ("normal", "emergency", "cap2"):
        raise ValueError(f"Unknown strategy mode {mode}")
    final_futures = final_futures or {}
    last_trade_dates = dict(last_trade_dates or {})
    last_trade_dates.update({ticker: row.last_trade_date for ticker, row in final_futures.items()})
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
    marking_quotes = quotes if marking_quotes is None else marking_quotes
    histories = {ticker: rows.sort_values("date")
                 for ticker, rows in marking_quotes.groupby("option_ticker")}
    raw_by_day = {d: g for d, g in marking_quotes.groupby('date', sort=False)}
    empty = marking_quotes.iloc[:0]
    cash, previous_value = 0., 0.
    prior_wanted = dict.fromkeys(names)
    contract_deliveries = {}
    recovered = dict.fromkeys(names)
    outages = set()
    emergency_days = 0
    records = []
    may_quotes = quotes
    if not arguments.get("allow_proxies", True):
        may_quotes = quotes.loc[quotes.actual_underlying_ticker.eq(contracts[1])]
    for today in dates:
        # 1. Today's market and yesterday's positions.
        daily, settings, growth = prepare_day(today, arguments, spot, quotes, sofr, payment_date)
        daily_calibration = calibration_quotes.loc[calibration_quotes.date == today]
        daily_market = raw_by_day.get(today, empty)
        old_held, old_qty, old_futures = held.copy(), quantity.copy(), futures.copy()
        old_cash = cash
        report = {}
        today_events = []
        future_vm = 0.
        option_vm = 0.
        event_interest = 0.
        closing_futures = {}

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
                option = select_option(today, contracts[1], may_quotes, chosen[name], excluded,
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


        marks, greek_quotes, greeks = {}, {}, {}

        def live_mark(metadata):
            ticker = metadata.option_ticker
            if ticker in marks:
                return marks[ticker], greeks.get(ticker, (np.nan, np.nan))
            try:
                mark, greek = mark_option(today, metadata, daily_calibration, daily_market, spot)
                marks[ticker] = mark
                greek_quotes[ticker] = greek
                greeks[ticker] = evaluate_option(today, greek, spot, marking_quotes)
            except (ValueError, KeyError, ArithmeticError):
                row = daily_market.loc[daily_market.option_ticker.eq(ticker)].drop_duplicates()
                if ticker not in marks:
                    if len(row) != 1 or not 0 <= row.iloc[0].settlement_price < np.inf:
                        raise UnsupportedSettlement(f"{ticker} on {today}: missing supported option mark")
                    row = row.iloc[0]
                    marks[ticker] = metadata.copy()
                    marks[ticker][["date", "quote_date", "settlement_price", "option_bid", "option_ask",
                                   "mark_source", "iv_date", "iv_extrapolated"]] = [
                        today, today, row.settlement_price, row.option_bid, row.option_ask,
                        "settlement", pd.NaT, False]
            return marks[ticker], greeks.get(ticker, (np.nan, np.nan))

        # Inherited futures earn VM before any order. Cash index is an explicit
        # clearing event with its own publication date, never a proxy daily mark.
        future_markets = {}

        def market(ticker):
            if ticker not in future_markets:
                future_markets[ticker] = future_market(today, ticker, spot, daily_market)
            return future_markets[ticker]

        futures = old_futures.copy()
        for ticker, qty in old_futures.items():
            if not qty:
                continue
            final = final_futures.get(ticker)
            if final is not None and today >= final.publication_date:
                future_vm += qty * lot_size * (final.cash_index - last_prices[ticker])
                futures[ticker] = 0
                today_events.append((ticker, "final_cash_index", qty))
            elif ticker not in last_trade_dates or today <= last_trade_dates[ticker]:
                future_vm += qty * lot_size * (market(ticker)[0] - last_prices[ticker])
            elif final is None:
                raise UnsupportedSettlement(f"{ticker}: open after last trade; supply the ICE cash index")

        delivery_positions = {}
        for name, ticker in old_held.items():
            if ticker is None:
                continue
            history = histories[ticker]
            metadata = history.loc[history.date.le(today)].iloc[-1]
            if metadata.expiration > today:
                mark, _ = live_mark(metadata)
                option_vm += old_qty[name] * lot_size * (mark.settlement_price - last_prices[ticker])
                continue
            event = option_delivery(metadata, old_qty[name], spot, raw_by_day.get(metadata.expiration, empty))
            final_vm = old_qty[name] * lot_size * (event.final_option - last_prices[ticker])
            option_vm += final_vm
            if event.date < today and sofr is not None and final_vm:
                if event_cash_index is None or event.date not in event_cash_index.index:
                    raise UnsupportedSettlement(f"Missing SOFR cash index on {event.date} for skipped expiry")
                event_interest += final_vm * (event_cash_index.at[today] / event_cash_index.at[event.date] - 1.)
            report[f"{name}_expiry"] = event.action
            report[f"{name}_expiry_ticker"] = ticker
            report[f"{name}_expiry_date"] = event.date
            report[f"{name}_expiry_lots"] = event.futures
            report[f"{name}_expiry_future"] = event.ticker
            report[f"{name}_expiry_mark"] = event.final_option
            report[f"{name}_expiry_published"] = event.published_option
            held[name], quantity[name], recovered[name] = None, 0, None
            if event.futures:
                today_events.append((event.ticker, event.action, event.futures))
                contract_deliveries[event.ticker] = True
                if event.date == today:
                    # Historical EOD quotes precede the expiry exercise deadline.
                    delivery_positions[event.ticker] = delivery_positions.get(event.ticker, 0) + event.futures
                    closing_futures[event.ticker] = event.future_basis
                else:
                    final = final_futures.get(event.ticker)
                    if final is not None and today >= final.publication_date:
                        future_vm += event.futures * lot_size * (final.cash_index - event.future_basis)
                        today_events.append((event.ticker, "final_cash_index", event.futures))
                    else:
                        basis = market(event.ticker)[0] if final is None or today <= final.last_trade_date else (
                            future_market(final.last_trade_date, event.ticker, spot,
                                          raw_by_day.get(final.last_trade_date, empty))[0])
                        future_vm += event.futures * lot_size * (basis - event.future_basis)
                        futures[event.ticker] = futures.get(event.ticker, 0) + event.futures
                        closing_futures[event.ticker] = basis

        desired, rejected = {}, {}
        option_cost, option_turnover = 0., 0
        terminal = today == dates[-1]
        preventive = {}

        def trade_option(ticker, before, target):
            nonlocal option_cost, option_turnover
            mark = marks[ticker]
            if order_capacity is not None:
                # Optional observed available lots by date and ticker.
                cap = order_capacity.get((today, ticker), np.inf)
                if cap < 0 or np.isnan(cap) or (np.isfinite(cap) and int(cap) != cap):
                    raise ValueError(f"{ticker}: invalid order capacity")
                target = before + int(np.clip(target - before, -cap, cap))
            out, cost = rebalance_future(before, target, mark.option_bid, mark.option_ask,
                                          mark.settlement_price, lot_size)
            option_cost += cost
            option_turnover += abs(out - before)
            return out

        for name in names:
            option = chosen[name]
            ticker = None if option is None else option.option_ticker
            if option is not None and option.expiration <= today:
                ticker, option = None, None
            report[f"selected_{name}_ticker"] = ticker
            wanted = 0 if ticker is None else None
            status = "no_candidate" if option is None else "rebalanced"
            if option is not None:
                try:
                    _, (_, vega) = live_mark(option)
                    exposure = barrels * target_vegas[name] * option_betas[name]
                    if exposure == 0:
                        wanted = 0
                    elif 0 < vega < np.inf:
                        raw_qty = round(-exposure / (lot_size * vega))
                        band = int(arguments.get("option_rebalance_tolerance", 0.) * abs(raw_qty))
                        before = quantity[name] if held[name] == ticker else 0
                        wanted = min(max(before, raw_qty - band), raw_qty + band)
                except UnsupportedSettlement:
                    status = "target_unvalued"
            desired[name] = (ticker, wanted)
            if held[name] is not None and held[name] != ticker:
                closing = marks[held[name]]
                keep_replacement = (mode == "emergency" and not terminal
                                    and recovered[name] == held[name] and
                                    (wanted is None or wanted != 0 and
                                     (ticker not in marks or not np.isfinite(marks[ticker].option_bid
                                                                          if wanted < 0 else marks[ticker].option_ask))))
                if closing.quote_date == today and not keep_replacement:
                    quantity[name] = trade_option(held[name], quantity[name], 0)
                if quantity[name]:
                    rejected[name] = "held_substitute" if keep_replacement else "missing_closing_quote"
                    continue
                held[name], recovered[name] = None, None
            if ticker is None:
                if not terminal and prior_wanted[name] is not None and target_vegas[name] != 0:
                    rejected[name] = "no_roll_candidate"
                continue
            if wanted is None or option.date < today:
                rejected[name] = "unavailable_target_risk" if wanted is None else "stale_quote"
                continue
            quantity[name] = trade_option(ticker, quantity[name], wanted)
            held[name] = ticker if quantity[name] else None
            if quantity[name] != wanted:
                rejected[name] = "missing_execution_side"
            if wanted:
                prior_wanted[name] = ticker
            report[f"{name}_status"] = status

        # An expiry is a compromise only if the planned risk has not been restored.
        for name in names:
            if f"{name}_expiry" in report and held[name] is None and not terminal and target_vegas[name] != 0:
                rejected.setdefault(name, "expired_without_replacement")
            # A missing row is not a new order. Rebuild a theoretical target
            # only if the formerly selected instrument still has supported IV.
            if name in rejected and desired[name][0] is None and prior_wanted[name] in histories:
                old_ticker = prior_wanted[name]
                hist = histories[old_ticker]
                reference = hist.loc[hist.date.le(today)].iloc[-1]
                if reference.expiration > today:
                    try:
                        _, (_, vega) = live_mark(reference)
                        beta, _ = estimate_iv_beta(today, contracts[name.startswith("may_")],
                                                  reference.actual_underlying_ticker, calibration_quotes)
                        if 0 < vega < np.inf and beta is not None:
                            desired[name] = (old_ticker, round(-barrels * target_vegas[name]
                                                              * beta / (lot_size * vega)))
                    except UnsupportedSettlement:
                        pass
        # A filtered stale selection is common on the training tape and is not
        # proof of lost inventory. Start an outage only with an expiry or a
        # concrete unfilled order. Keep it open until the target is recovered.
        outages.intersection_update(name for name in rejected if target_vegas[name] != 0)
        outages.update(name for name in rejected if rejected[name] in
                       {"missing_execution_side", "missing_closing_quote", "expired_without_replacement"}
                       or f"{name}_expiry" in report)

        forwards = np.array([market(c)[0] for c in contracts])
        risk_target_known = True
        target_book, actual_book = [], []
        missing_delta, missing_vega = np.full(2, np.nan), np.full(2, np.nan)
        option_deltas = np.zeros(2)

        def weights(ticker):
            underlying = marks[ticker].actual_underlying_ticker
            w = estimate_delta_beta(today, underlying, contracts, spot, marking_quotes)
            if w is None:
                w = last_weights.get(underlying)
            else:
                last_weights[underlying] = w
            return w

        def reprice_option(name, ticker, lots):
            quote = greek_quotes[ticker]
            underlying = quote.actual_underlying_ticker
            if underlying in contracts:
                # Direct implied-vol factors are distinct from the prices.
                iv_weights = np.array([underlying == c for c in contracts], dtype=float)
            else:
                index = int(name.startswith("may_"))
                beta, _ = estimate_iv_beta(today, contracts[index], underlying, calibration_quotes)
                # Legacy beta regresses target IV on proxy IV. The diagnostic
                # loading is its inverse. Unusable betas do not invent a vega.
                iv_weights = np.full(2, np.nan)
                if beta is not None and abs(beta) > np.sqrt(np.finfo(float).eps):
                    iv_weights = np.zeros(2)
                    iv_weights[index] = 1 / beta
            return option_risk(today, quote, lots, weights(ticker), spot, daily_market, iv_weights)

        # First try replacing a failed order with a live same-underlying vanilla.
        if mode == "emergency" and not terminal:
            for name in outages:
                ticker, wanted = desired[name]
                if not wanted or ticker not in greeks or held[name] is not None:
                    continue
                ref = greek_quotes[ticker]
                limit = min(int(barrels // lot_size), abs(wanted))
                pick = substitute(ref, wanted, greeks[ticker], daily, today, spot, daily_market,
                                  live_mark, lot_size, limit)
                if pick is not None:
                    replacement, target = pick
                    quantity[name] = trade_option(replacement, 0, target)
                    if quantity[name]:
                        held[name] = recovered[name] = replacement
                        report[f"{name}_substitute"] = replacement

        if assess_roll and not terminal:
            for name, ticker in held.items():
                if ticker is None or ticker not in greeks:
                    continue
                mark = marks[ticker]
                if np.busday_count(today.date(), mark.expiration.date()) > 5:
                    continue
                retained = quantity[name]
                close_side = mark.option_bid if retained > 0 else mark.option_ask
                pick = substitute(greek_quotes[ticker], retained, greeks[ticker], daily, today, spot,
                                  daily_market, live_mark, lot_size, abs(retained))
                report[f"{name}_preventive_roll"] = "available" if pick and np.isfinite(close_side) else "blocked"
                if pick and np.isfinite(close_side):
                    new, lots = pick
                    replacement = marks[new]
                    side = replacement.option_ask if lots > 0 else replacement.option_bid
                    report[f"{name}_preventive_cost"] = lot_size * (
                        retained * (mark.settlement_price - close_side)
                        + lots * (side - replacement.settlement_price))

        # Baseline second future continues using the filled book. Where an
        # emergency target is observable, the intended benchmark is reconstructed.
        actual_known = True
        for name, ticker in held.items():
            if ticker is None:
                continue
            w = weights(ticker)
            if w is None or ticker not in greeks or not np.isfinite(greeks[ticker][0]):
                actual_known = False
                continue
            option_deltas += quantity[name] * lot_size * greeks[ticker][0] * np.asarray(w)
        baseline = np.array([0, target_futures(barrels*deltas[1]+option_deltas[1], 1, lot_size)
                             if actual_known else old_futures.get(contracts[1], 0)])
        exec_quotes = np.array([market(c)[1:] for c in contracts])
        before_futures = np.array([futures.get(c, 0) for c in contracts])
        deliberate = baseline.copy()
        risk_before = risk_after = np.nan
        active = False
        compromise = False
        actual_repriced = False

        if outages or mode == "cap2":
            try:
                actual_book = [reprice_option(n, t, quantity[n]) for n, t in held.items() if t is not None]
                actual_repriced = True
                for name, (ticker, qty) in desired.items():
                    if name not in outages:
                        ticker, qty = held[name], quantity[name]
                    if qty is None or (ticker is None and name in outages):
                        risk_target_known = False
                    elif qty:
                        try:
                            target_book.append(reprice_option(name, ticker, qty))
                        except (ValueError, KeyError, ArithmeticError):
                            risk_target_known = False
                delta_a, vega_a = option_vectors(actual_book, forwards, lot_size)
                delta_b, vega_b = option_vectors(target_book, forwards, lot_size)
                if risk_target_known:
                    missing_delta = delta_a - delta_b
                    missing_vega = vega_a - vega_b
                    # A lost exposure must exceed a half futures lot or one
                    # minimum option tick per lot under a one-point IV shock.
                    compromise = bool(outages and (np.max(abs(missing_delta)) >= lot_size / 2
                                                     or np.max(abs(missing_vega)) * .01 >= lot_size * .01))
                else:
                    compromise = bool(outages and any(name in outages and
                                      (held[name] is None or held[name] != desired[name][0])
                                      for name in names))
            except (ValueError, KeyError, ArithmeticError):
                risk_target_known = False

        if not terminal and ((mode == "emergency" and compromise) or mode == "cap2"):
            try:
                if not actual_repriced:
                    raise ValueError("actual book cannot be repriced")
                moves, ivs, probs = economic_grid(forwards)
                risk = collar_reprice(today, settings, spot, smiles, forwards, barrels, moves, ivs,
                                      sticky=mode == "cap2")
                for o in actual_book:
                    if mode == "cap2":
                        mark = marks[o.ticker]
                        peers = daily_calibration.loc[
                            daily_calibration.actual_underlying_ticker.eq(mark.actual_underlying_ticker)
                            & daily_calibration.expiration.eq(mark.expiration)]
                        nodes = smile_nodes(peers, time=o.time, skip_invalid=True)
                        opt = HeldOption(o.lots, lot_size, mark.settlement_price, o.forward, o.weights,
                                         o.strike, o.time, o.iv, o.kind,
                                         nodes.index.to_numpy(), nodes.to_numpy(), black_76)
                        initial = opt.shocked_value(np.zeros(2), True, 0., 0., 0)
                        risk += np.array([opt.shocked_value(move, True, vol, 0., 0) - initial
                                          for move, vol in zip(moves, ivs)])
                    else:
                        risk += o.changes(moves, ivs, lot_size)
                # Non-hedgeable proxy deliveries remain actual economic exposure.
                for ticker, qty in {**futures, **{c: futures.get(c, 0) + q
                                                  for c, q in delivery_positions.items()}}.items():
                    if not qty or ticker in contracts:
                        continue
                    w = estimate_delta_beta(today, ticker, contracts, spot, marking_quotes)
                    if w is None:
                        raise ValueError("no causal delta weights for delivered proxy future")
                    risk += moves @ np.asarray(w) * qty * lot_size
                deliveries = np.array([delivery_positions.get(c, 0) for c in contracts])
                risk += moves @ deliveries * lot_size
                if mode == "cap2":
                    q, active, _ = choose_front(risk + moves[:, 1]*baseline[1]*lot_size,
                        moves[:, 0]*lot_size, probs, before_futures[0], *exec_quotes[0], lot_size, 2, 2.)
                    deliberate[0] = q
                else:
                    unadjusted = baseline.copy()
                    intended_futures = baseline.copy()
                    if risk_target_known:
                        legacy_target = sum(o.lots * lot_size * greeks[o.ticker][0] *
                                            o.weights[1] for o in target_book)
                        intended_futures[1] = target_futures(barrels*deltas[1]+legacy_target, 1, lot_size)
                        missing = missing_delta + deliveries * lot_size
                    else:
                        # Some desired Greeks are unknowable. Use the actual
                        # fixed-strike risk under the same pricer, size at most
                        # half of its residual, and still apply the reprice gate.
                        bumps = np.diag(forwards * .001)
                        signed = np.vstack([bumps, -bumps])
                        shifts = collar_reprice(today, settings, spot, smiles, forwards, barrels,
                                                signed, np.zeros(4))
                        missing = ((shifts[:2]-shifts[2:]) / (2*bumps.diagonal())
                                   + delta_a + (baseline + deliveries)*lot_size)
                    deliberate, risk_before, risk_after = recovery(
                        forwards, risk, missing, before_futures, intended_futures,
                        exec_quotes[:, 0], exec_quotes[:, 1], lot_size, barrels,
                        known=risk_target_known, fallback=unadjusted)
                    reachable_baseline = np.where(np.isfinite(exec_quotes).all(axis=1)
                                                  & (exec_quotes[:, 0] > 0)
                                                  & (exec_quotes[:, 0] <= exec_quotes[:, 1]),
                                                  unadjusted, before_futures)
                    active = bool(np.any(deliberate != reachable_baseline))
            except (ValueError, KeyError, ArithmeticError) as exc:
                report["emergency_unsupported"] = str(exc)
                deliberate = baseline.copy()
        if terminal:
            deliberate[:] = 0
        emergency_days = emergency_days + 1 if compromise and mode == "emergency" else 0

        future_cost, future_turnover = 0., 0
        future_targets = dict(zip(contracts, deliberate))
        # The competition allows trading the two hedge futures. A proxy resulting
        # from exercise may be unwound, with a real quote, without opening new risk.
        for ticker in sorted(futures.keys() | future_targets.keys()):
            prior = futures.get(ticker, 0)
            target = future_targets.get(ticker, 0)
            if (ticker in last_trade_dates and today > last_trade_dates[ticker]) or prior == target:
                continue
            if ticker not in contracts and not contract_deliveries.get(ticker):
                continue
            price, bid, ask = market(ticker)
            futures[ticker], cost = rebalance_future(prior, target, bid, ask, price, lot_size)
            future_cost += cost
            future_turnover += abs(futures[ticker] - prior)
        for ticker, q in delivery_positions.items():
            futures[ticker] = futures.get(ticker, 0) + q

        interest = old_cash*(growth-1) + event_interest
        collar_pnl = barrels*(value-previous_value)
        cash += future_vm+option_vm+option_cost+future_cost+interest
        for name in names:
            ticker = held[name]
            report[f"held_{name}_ticker"] = ticker
            report[f"held_{name}_quantity"] = quantity[name]
            report[f"held_{name}_mark_source"] = marks[ticker].mark_source if ticker is not None else None
            report[f"target_{name}_ticker"], report[f"target_{name}_quantity"] = desired[name]
            report[f"{name}_status"] = rejected.get(name, report.get(f"{name}_status", "no_candidate"))
            report[f"{name}_unfilled_lots"] = (None if desired[name][1] is None else
                 desired[name][1] - (quantity[name] if ticker == desired[name][0] else 0))
            report[f"{name}_target_vega"] = target_vegas[name]
        report.update(mark_diagnostics(marks, {n: t for n, t in old_held.items() if t in marks}, held))
        carrying = {ticker: qty for ticker, qty in sorted(futures.items()) if qty}
        records.append(dict(date=today, **report, collar_value_per_barrel=value,
            collar_value_usd=barrels*value, position_april=futures.get(contracts[0], 0),
            position_may=futures.get(contracts[1], 0), front=futures.get(contracts[0], 0),
            second=futures.get(contracts[1], 0), collar_pnl=collar_pnl,
            futures_pnl=future_vm, options_pnl=option_vm, execution_pnl=future_cost,
            option_execution_pnl=option_cost, interest_pnl=interest, cash=cash,
            hedged_pnl=collar_pnl+cash-old_cash, portfolio_value=barrels*value+cash,
            option_turnover=option_turnover, futures_turnover=future_turnover,
            futures_positions=str(carrying), open_options=sum(t is not None for t in held.values()),
            clearing_events=str(today_events), future_orders_blocked=sum(
                futures.get(c, 0)-delivery_positions.get(c, 0) != future_targets[c] for c in contracts),
            benchmark_front=baseline[0], benchmark_second=baseline[1],
            missing_delta_front=missing_delta[0], missing_delta_second=missing_delta[1],
            missing_vega_front=missing_vega[0], missing_vega_second=missing_vega[1],
            target_risk_supported=risk_target_known, compromised=compromise,
            option_outages=",".join(sorted(outages)),
            emergency_active=active and mode == "emergency", emergency_run=emergency_days,
            stress_risk_base=risk_before, stress_risk_after=risk_after))
        for ticker, qty in carrying.items():
            final = final_futures.get(ticker)
            pending = final is not None and today > final.last_trade_date
            if not pending and ticker not in closing_futures:
                closing_futures[ticker] = market(ticker)[0]
            if pending and ticker not in closing_futures:
                closing_futures[ticker] = last_prices[ticker]
        last_prices = closing_futures
        last_prices.update({ticker: marks[ticker].settlement_price for ticker in held.values() if ticker is not None})
        previous_value = value

    result = pd.DataFrame(records).set_index("date")
    result["accounting_error"] = check_accounting(result)
    return result
