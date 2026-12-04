"""Valorizzazione comune: settlement corrente, altrimenti Black sullo smile di oggi."""
import numpy as np
import pandas as pd

from models.black76 import black_76, implied_volatility
from models.extract_smile import smile_nodes
from preprocessing.market_inputs import atm_iv


def model_option_quote(today, option, daily_quotes, spot, *, include_atm=False, invert=None):
    """Stima senza il ticker da valutare, solo con stesso future/scadenza e data.

    Almeno due strike distinti; fuori dal supporto si usa la IV dell'estremo,
    segnalando l'estrapolazione. Nessun riporto di IV da date precedenti.
    La riga restituita serve ai Greeks e al mark, MAI all'esecuzione.
    """
    today = pd.Timestamp(today)
    underlying = option['actual_underlying_ticker']
    days = (option['expiration'] - today).days
    if days <= 0:
        raise ValueError(f"{option['option_ticker']}: lo smile richiede un'opzione in vita")
    peers = daily_quotes.loc[
        (daily_quotes.date == today)
        & (daily_quotes.actual_underlying_ticker == underlying)
        & (daily_quotes.expiration == option['expiration'])
        & (daily_quotes.option_ticker != option['option_ticker'])
    ]
    if (today, underlying) in spot.index:
        future = float(spot.at[(today, underlying), 'settlement'])
    else:
        prices = peers.underlying_settlement.dropna().unique()
        if len(prices) != 1:
            raise ValueError(f"{underlying} al {today}: future corrente mancante o ambiguo")
        future = float(prices[0])
    if not np.isfinite(future) or future <= 0:
        raise ValueError(f"{underlying} al {today}: future corrente non valido")
    smile = smile_nodes(peers, time=days / 365, skip_invalid=True, invert=invert)
    if len(smile) < 2:
        raise ValueError(f"{option['option_ticker']} al {today}: smile corrente insufficiente")
    strike = option['strike']
    iv = float(np.interp(strike, smile.index, smile.values))
    result = option.copy()
    result['date'] = today
    result['underlying_settlement'] = future
    result['time_to_expiry_days'] = days
    result['settlement_price'] = black_76(future, strike, days / 365, iv, option['option_type'])
    result['mark_iv'] = iv
    result['iv_extrapolated'] = bool(strike < smile.index.min() or strike > smile.index.max())
    if include_atm:
        result['atm_iv'], result['atm_location'] = atm_iv(future, {"K": smile.index, "IV": smile.values})
    result['option_bid'] = result['option_ask'] = np.nan
    return result


def futures_market(day, ticker, market, spot):
    """Settlement and executable quotes of this future on this date only."""
    if (day, ticker) in spot.index:
        row = spot.loc[(day, ticker)]
        if np.isfinite(row.settlement):
            return row.settlement, row.get("bid", np.nan), row.get("ask", np.nan)

    rows = market.loc[market.date == day]
    if "actual_underlying_ticker" in rows:
        rows = rows.loc[rows.actual_underlying_ticker == ticker]
        prices = rows.underlying_settlement.dropna().unique()
        if len(prices) == 1 and np.isfinite(prices[0]):
            return (prices[0], *(unique_quote(rows, side) for side in ("bid", "ask")))
    raise ValueError(f"{ticker} on {day:%Y-%m-%d}: missing or ambiguous futures settlement")


def unique_quote(rows, side):
    values = rows.get(f"underlying_{side}", pd.Series(dtype=float)).dropna().unique()
    return values[0] if len(values) == 1 else np.nan


def expired_option(option, market, spot):
    """ICE Brent (B), default auto-exercise, with no override or early exercise."""
    expiry = option.expiration
    ticker = option.option_ticker
    published = market.loc[(market.date == expiry) & (market.option_ticker == ticker),
                           "settlement_price"].dropna().unique()
    if len(published) > 1 or (len(published) and not (0 <= published[0] < np.inf)):
        raise ValueError(f"{ticker} on {expiry:%Y-%m-%d}: invalid expiry settlement")

    future, _, _ = futures_market(expiry, option.actual_underlying_ticker, market, spot)
    side = {"Call": 1, "Put": -1}[option.option_type]
    intrinsic = side * (future - option.strike)
    direction = side if intrinsic >= .01 - 1e-8 else 0
    payoff = intrinsic if direction else 0.
    source = "expiry_intrinsic"
    if len(published):
        if not direction and np.isclose(published[0], .01, rtol=0, atol=1e-8):
            # The dataset shows the minimum tick even for options that lapse.
            source = "expiry_worthless_min_tick"
        elif np.isclose(published[0], payoff, rtol=0, atol=1e-8):
            payoff, source = published[0], "expiry_settlement"
        else:
            raise ValueError(f"{ticker} on {expiry:%Y-%m-%d}: expiry settlement "
                             f"{published[0]:g} disagrees with ICE exercise value {payoff:g}")

    mark = option.copy()
    mark["settlement_price"], mark["mark_source"] = payoff, source
    mark["date"], mark["quote_date"] = expiry, expiry if len(published) else pd.NaT
    mark["option_bid"] = mark["option_ask"] = np.nan
    mark["iv_date"], mark["iv_extrapolated"] = pd.NaT, False
    mark["expiry_published_price"] = published[0] if len(published) else np.nan
    mark["expiry_future_settlement"], mark["exercise_direction"] = future, direction
    return mark


class MissingOptionMark(ValueError):
    """Neither an observed settlement nor a supportable same-day model mark."""


def mark_option(today, option, daily_quotes, daily_market, spot, *, need_greeks=True, invert=None):
    """Return a settlement mark and, when supported, separate inputs for Greeks."""
    today = pd.Timestamp(today)
    ticker = option["option_ticker"]
    if option["expiration"] <= today:
        return expired_option(option, daily_market, spot), None
    if daily_market.index.name == "option_ticker":
        current = daily_market.loc[[ticker]] if ticker in daily_market.index else daily_market.iloc[:0]
        current = current.loc[current.date == today].drop_duplicates()
    else:
        current = daily_market.loc[(daily_market.date == today) & (daily_market.option_ticker == ticker)].drop_duplicates()
    if len(current) > 1:
        raise ValueError(f"Quotazioni ambigue per {ticker} al {today}")
    row = current.iloc[0] if not current.empty else pd.Series(dtype=float)
    mark = option.copy()
    mark["date"], mark["quote_date"] = today, today if not current.empty else pd.NaT
    for field in ("settlement_price", "option_bid", "option_ask"):
        mark[field] = row.get(field, np.nan)

    observed = 0 <= mark.settlement_price < np.inf
    mark["mark_source"] = "settlement" if observed else "model"
    mark["iv_date"], mark["iv_extrapolated"] = pd.NaT, False
    if observed and not need_greeks:
        return mark, None

    greek_quote = None
    if observed:
        own = daily_quotes.loc[(daily_quotes.date == today) & (daily_quotes.option_ticker == ticker)]
        quote = own.iloc[0].copy() if not own.empty else row.copy()
        quote["settlement_price"] = mark.settlement_price
        # A quoted price can be a valid mark and still sit outside Black's IV bounds.
        future = quote.get("underlying_settlement", np.nan)
        days = quote.get("time_to_expiry_days", (option.expiration - today).days)
        intrinsic = max(0., future - option.strike if option.option_type == "Call" else option.strike - future)
        if 0 < future < np.inf and 0 < days < np.inf and mark.settlement_price > intrinsic:
            try:
                calculate_iv = implied_volatility if invert is None else invert
                quote["mark_iv"] = calculate_iv(future, option.strike, days / 365,
                                                mark.settlement_price, option.option_type)
                greek_quote = quote
            except ValueError:
                pass

    if greek_quote is None:
        try:
            greek_quote = model_option_quote(today, option, daily_quotes, spot, invert=invert)
        except ValueError as error:
            if observed:
                return mark, None
            raise MissingOptionMark(str(error)) from error
    if not observed:
        mark["settlement_price"] = greek_quote["settlement_price"]
    if need_greeks:
        mark["iv_date"] = today
        mark["iv_extrapolated"] = bool(greek_quote.get("iv_extrapolated", False))
    return mark, greek_quote if need_greeks else None


def mark_diagnostics(marks, previous, held):
    """Include anche posizioni chiuse oggi, che hanno generato MTM prima della chiusura."""
    used = {ticker for ticker in (*previous.values(), *held.values()) if ticker is not None}
    return {
        'model_option_marks': sum(marks[t]['mark_source'] == 'model' for t in used),
        'extrapolated_option_ivs': sum(bool(marks[t]['iv_extrapolated']) for t in used),
    }
