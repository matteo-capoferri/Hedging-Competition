import warnings

import numpy as np
import pandas as pd
from config import OPTION_MIN_DAYS, OPTION_STRIKE_BAND

from models.estimate_rho import estimate_rho
from models.black76 import implied_volatility, black_greeks
from preprocessing.sofr import discount_factor
from sensitivities.price_deltas_vegas import price_deltas_vegas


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
    today_args.setdefault("DF", 1.0)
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
    collar_value, delta_april, delta_may, vega_april, vega_may = price_deltas_vegas(
        today, method, today_args, spot, smiles
    )

    return collar_value, (delta_april, delta_may), (vega_april, vega_may)


def select_option(today, contract, quotes, previous=None, excluded=(), *,
                  option_type=None, target_moneyness=1.0):
    """
    INPUT:
        today = current market date.
        contract = underlying future to hedge.
        quotes = filtered option quotes with ticker and expiration.
        previous = previously selected row, or None.
        excluded = underlying tickers excluded from today's candidates, not history.
        option_type = optional Put/Call restriction, including proxy candidates.
        target_moneyness = equivalent strike / target future; transferred to proxies.
    OUTPUT:
        option = selected row, or None if no suitable option exists.
            date remains the original quote date when carrying prices forward.

    Open/retain with at least OPTION_MIN_DAYS calendar days and within
    OPTION_STRIKE_BAND of the equivalent strike; rank by target distance, then spread.
    Try the requested future first, then positive correlations in descending order.
    Correlations use up to 60 recent sessions and at least 20 common log returns.
    """
    daily = quotes.loc[(quotes["date"] == today)
                       & ~quotes["actual_underlying_ticker"].isin(excluded)]
    if option_type is not None:
        daily = daily.loc[daily.option_type == option_type]
        if previous is not None and previous.option_type != option_type:
            previous = None
    if previous is not None and previous["actual_underlying_ticker"] in excluded:
        previous = None
    if previous is not None and (previous["expiration"] - today).days >= OPTION_MIN_DAYS:
        current = daily.loc[daily["option_ticker"] == previous["option_ticker"]]
        alternatives = daily.loc[
            (daily["actual_underlying_ticker"] == previous["actual_underlying_ticker"])
            & (daily["expiration"] == previous["expiration"])
        ]
        still_atm = True
        if not alternatives.empty:
            future_price = alternatives["underlying_settlement"].iloc[0]
            moneyness = previous["strike"] / (future_price * target_moneyness)
            still_atm = 1 - OPTION_STRIKE_BAND <= moneyness <= 1 + OPTION_STRIKE_BAND
        if still_atm:
            if not current.empty:
                return current.iloc[0].copy()
            warnings.warn(
                f"{previous['option_ticker']} on {today:%Y-%m-%d}: using filtered quote "
                f"from {previous['date']:%Y-%m-%d}; no current eligible quote. "
                "Strike band cannot be verified when no same-expiry quotes are available.",
                RuntimeWarning, stacklevel=2,
            )
            return previous.copy()
    # Start with the original underlying. Build the fallback order only if needed.
    underlying_order = [contract]
    for underlying in underlying_order:
        candidates = daily.loc[
            (daily["actual_underlying_ticker"] == underlying)
            & ((daily["expiration"] - today).dt.days >= OPTION_MIN_DAYS)
            & (daily["strike"] / (daily["underlying_settlement"] * target_moneyness)).between(
                1 - OPTION_STRIKE_BAND, 1 + OPTION_STRIKE_BAND)
        ].copy()
        if not candidates.empty:
            candidates["distance"] = abs(candidates["strike"] - candidates["underlying_settlement"] * target_moneyness)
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
    else:
        history = quotes.loc[(quotes["actual_underlying_ticker"] == option_underlying)
                             & (quotes["date"] <= today)].sort_values("date")
        latest_future_price = history["underlying_settlement"].iloc[-1]
    return black_greeks(
        latest_future_price, option["strike"],
        (option["expiration"] - today).days / 365,
        option_iv, option["option_type"],
    )


def check_accounting(result):
    """Controlla la riconciliazione giornaliera e restituisce l'errore in USD."""
    # Controllo condiviso da esecuzioni reali e test: non cambia il P&L.
    pnl_from_values = result["portfolio_value"].diff()
    pnl_from_values.iloc[0] = result["portfolio_value"].iloc[0]
    pnl_column = "hedged_pnl" if "hedged_pnl" in result else "delta_hedged_pnl"
    error = result[pnl_column] - pnl_from_values
    if not np.isfinite(error).all() or not np.allclose(error, 0.0, rtol=0.0, atol=1e-6):
        raise ValueError("Il P&L per componenti non riconcilia con il valore del portafoglio.")
    return error
