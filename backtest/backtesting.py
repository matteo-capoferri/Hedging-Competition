import warnings

import numpy as np
import pandas as pd

from models.estimate_rho import estimate_rho
from models.black76 import implied_volatility, black_greeks
from preprocessing.sofr import discount_factor
from sensitivities.collar_vegas import collar_vegas
from sensitivities.price_and_deltas import price_and_deltas


def prepare_day(today, pricing_arguments, spot, quotes, sofr, payment_date):
    """
    INPUT:
        today = valuation date; pricing_arguments = fixed collar settings.
        spot, quotes = full market histories; quotes may be None.
        sofr = optional funding history; payment_date = collar payment date.
    OUTPUT:
        today_quotes = option quotes for today.
        today_args = pricing settings with today's correlation and discount factor.
        cash_growth = interest factor for yesterday's cash.
    """
    contracts = pricing_arguments["contracts"]
    today_quotes = None if quotes is None else quotes.loc[quotes["date"] == today]
    rho = estimate_rho(today, spot, contracts)
    today_args = dict(pricing_arguments, correlation=rho)
    cash_growth = 1.0
    if sofr is not None:
        rate = sofr.at[today, "known_rate"]
        today_args["DF"] = discount_factor(today, payment_date, rate)
        cash_growth = sofr.at[today, "cash_growth"]

    return today_quotes, today_args, cash_growth


def evaluate_collar(today, method, today_args, spot, smiles):
    """
    INPUT:
        today, method, today_args = valuation date, pricing method and settings.
        spot, smiles = futures prices and daily volatility smiles.
    OUTPUT:
        value, deltas, vegas = collar value and April/May sensitivities per barrel.
    """
    collar_value, delta_april, delta_may = price_and_deltas(
        today, method, today_args, spot, smiles
    )
    vega_april, vega_may = collar_vegas(
        today, method, today_args, spot, smiles
    )

    return collar_value, (delta_april, delta_may), (vega_april, vega_may)


def select_option(today, contract, quotes, previous=None, excluded=(), trading=None, current=None):
    """
    INPUT:
        today = current market date.
        contract = underlying future to hedge.
        quotes = filtered option quotes with ticker and expiration.
        previous = previously selected row, or None.
        excluded = underlying tickers excluded from today's candidates, not history.
    OUTPUT:
        option = selected row, or None if no suitable option exists.
            date remains the original quote date when carrying prices forward.

    Keep the option while at least 15 days remain and 0.95 <= strike / future <= 1.05.
    New selections require 30 days; rank by ATM distance, then bid-ask spread.
    Try the requested future first, then positive correlations in descending order.
    Correlations use up to 60 recent sessions and at least 20 common log returns.
    """
    daily = quotes.loc[quotes["date"] == today] if trading is None else trading
    daily = daily.loc[~daily["actual_underlying_ticker"].isin(excluded)]
    current = daily if current is None else current
    if previous is not None and previous["actual_underlying_ticker"] in excluded:
        previous = None
    if previous is not None and (previous["expiration"] - today).days >= 15:
        live = current.loc[current["option_ticker"] == previous["option_ticker"]]
        alternatives = daily.loc[
            (daily["actual_underlying_ticker"] == previous["actual_underlying_ticker"])
            & (daily["expiration"] == previous["expiration"])
        ]
        still_atm = True
        if not alternatives.empty:
            future_price = alternatives["underlying_settlement"].iloc[0]
            moneyness = previous["strike"] / future_price
            still_atm = 0.95 <= moneyness <= 1.05
        if still_atm:
            if not live.empty:
                return live.iloc[0].copy()
            if trading is None:
                warnings.warn(
                    f"{previous['option_ticker']} on {today:%Y-%m-%d}: no current eligible quote.",
                    RuntimeWarning, stacklevel=2,
                )
            return previous.copy()
    # Start with the original underlying. Build the fallback order only if needed.
    underlying_order = [contract]
    for underlying in underlying_order:
        candidates = daily.loc[
            (daily["actual_underlying_ticker"] == underlying)
            & ((daily["expiration"] - today).dt.days >= 30)
        ].copy()
        if not candidates.empty:
            candidates["distance"] = abs(candidates["strike"] - candidates["underlying_settlement"])
            candidates["spread"] = candidates["option_ask"] - candidates["option_bid"]
            return candidates.sort_values(["distance", "spread", "option_ticker"]).iloc[0].copy()

        if underlying == contract:
            history = quotes.loc[quotes["date"] <= today,
                                 ["date", "actual_underlying_ticker", "underlying_settlement"]]
            prices = history.drop_duplicates().pivot(
                index="date", columns="actual_underlying_ticker", values="underlying_settlement"
            ).sort_index()
            if contract not in prices.columns:
                return None
            returns = np.log(prices).diff().tail(60)
            correlations = returns.corr(min_periods=20)[contract].drop(contract)
            correlations = correlations.loc[correlations > 0].sort_values(ascending=False)
            underlying_order.extend(correlations.index.tolist())
    return None


def evaluate_option(today, option, spot, quotes):
    """
    INPUT:
        today = valuation date; option = latest available quote for this option.
        spot, quotes = histories used to find the underlying futures price.
    OUTPUT:
        delta, vega = Greeks per barrel, using remaining time as of today.

    Infer IV from the quote's original date, then calculate today's Greeks.
    """
    # Model marks carry their IV explicitly: avoid inverting a tiny rounded price.
    option_iv = option.get("mark_iv")
    if option_iv is None:
        option_iv = implied_volatility(
            option["underlying_settlement"], option["strike"],
            option["time_to_expiry_days"] / 365,
            option["settlement_price"], option["option_type"],
        )
    option_underlying = option["actual_underlying_ticker"]
    # Same Greeks in both cases; only the source of the futures price differs.
    # Use spot when available, otherwise the latest underlying price in quotes.
    if (today, option_underlying) in spot.index:
        latest_future_price = spot.at[(today, option_underlying), "settlement"]
    elif option["date"] == today and 0 < option["underlying_settlement"] < np.inf:
        latest_future_price = option["underlying_settlement"]
    else:
        history = quotes.loc[(quotes["actual_underlying_ticker"] == option_underlying)
                             & (quotes["date"] <= today)].sort_values("date")
        latest_future_price = history["underlying_settlement"].iloc[-1]
    return black_greeks(
        latest_future_price, option["strike"],
        (option["expiration"] - today).days / 365,
        option_iv, option["option_type"],
    )


def check_accounting(result, *, supported=None):
    """Controlla la riconciliazione giornaliera e restituisce l'errore in USD."""
    # Controllo condiviso da esecuzioni reali e test: non cambia il P&L.
    pnl_from_values = result["portfolio_value"].diff()
    pnl_from_values.iloc[0] = result["portfolio_value"].iloc[0]
    pnl_column = "hedged_pnl" if "hedged_pnl" in result else "delta_hedged_pnl"
    error = result[pnl_column] - pnl_from_values
    if supported is not None:
        paired = supported & supported.shift(fill_value=True)
        if not (result.portfolio_value.isna().equals(~supported)
                and result[pnl_column].isna().equals(~paired)):
            raise ValueError("Il P&L mancante non si riconcilia con le valutazioni non supportate.")
        error_to_check = error[paired]
    else:
        error_to_check = error
    if not np.allclose(error_to_check, 0.0, rtol=0.0, atol=1e-6):
        raise ValueError("Il P&L per componenti non riconcilia con il valore del portafoglio.")
    return error
