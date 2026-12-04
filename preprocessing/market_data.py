from dataclasses import dataclass, replace

import pandas as pd

from config import TRAIN

from preprocessing.options import filter_option_quotes, filter_smile_quotes


@dataclass
class MarketData:
    calibration_quotes: pd.DataFrame
    trading_quotes: pd.DataFrame
    marking_quotes: pd.DataFrame
    spot: pd.DataFrame


def prepare_market_data(data_dir, emission_date, contracts, all_options=False):
    """Original training interface used by notebooks."""
    config = replace(TRAIN.with_data_dir(data_dir), emission_date=emission_date, contracts=contracts)
    market = load_market_data(config)
    quotes, spot = market.calibration_quotes, market.spot
    if not all_options:
        quotes = quotes.loc[quotes.actual_underlying_ticker.isin(contracts)]
    return quotes, spot


def load_market_data(config, *, through=None):
    """Return separate calibration, trading and marking quotes plus futures."""
    quotes = pd.read_parquet(
        config.parquet,
        columns=["date", "option_ticker", "expiration", "actual_underlying_ticker", "strike", "option_type",
                 "settlement_price", "underlying_settlement", "time_to_expiry_days",
                 "option_bid", "option_ask", "underlying_bid", "underlying_ask"],
    )
    quotes["date"] = pd.to_datetime(quotes["date"])
    quotes["expiration"] = pd.to_datetime(quotes["expiration"])
    if through is not None:
        quotes = quotes.loc[quotes.date.isna() | quotes.date.le(through)].copy()
    keys = quotes[["date", "option_ticker"]]
    if keys.isna().any().any() or keys.duplicated().any():
        raise ValueError(f"{config.parquet}: missing or duplicate date/option_ticker")

    spot = load_futures(config.excel, quotes, config.contracts, through=through)
    spot = settlement_for(spot)
    spot = spot.set_index(["date", "future_ticker"])

    trading_quotes = filter_option_quotes(quotes)
    calibration_quotes = filter_smile_quotes(trading_quotes)
    # Trading requires valid contract metadata, but not an invertible settlement.
    valid_contract = (trading_quotes.expiration.notna()
                      & trading_quotes.actual_underlying_ticker.notna()
                      & trading_quotes.option_type.isin(["Call", "Put"])
                      & (trading_quotes.strike > 0) & (trading_quotes.strike < float("inf")))
    trading_quotes = trading_quotes.loc[valid_contract].copy()
    return MarketData(calibration_quotes, trading_quotes, quotes.copy(), spot)


def load_futures(excel, quotes, contracts, *, through=None):
    """Unisce le osservazioni dei futures da Excel e Parquet."""
    april, may = contracts
    columns = ["date", "future_ticker", "settlement", "bid", "ask"]

    april_spot = pd.read_excel(
        excel,
        sheet_name=april, usecols=["date", "settlement", "bid", "ask"],
        parse_dates=["date"],
    ).assign(future_ticker=april)

    if through is not None:
        april_spot = april_spot.loc[april_spot.date.isna() | april_spot.date.le(through)]
    if april_spot.date.isna().any() or april_spot.date.duplicated().any():
        raise ValueError(f"{excel}: missing or duplicate date in {april}")

    may_spot = quotes.loc[quotes["actual_underlying_ticker"] == may].rename(
        columns={
            "actual_underlying_ticker": "future_ticker",
            "underlying_settlement": "settlement",
            "underlying_bid": "bid",
            "underlying_ask": "ask",
        }
    )

    spot = pd.concat([april_spot[columns], may_spot[columns]], ignore_index=True)
    return spot.drop_duplicates().sort_values(["date", "future_ticker"], ignore_index=True)


def settlement_for(spot):
    """
    INPUT:
        spot = futures quotes, possibly with several rows for the same day.

    OUTPUT:
        clean_spot = one row per date and ticker, with one settlement price.
        Bid and ask are kept only if their available values agree.
    """
    rows = []
    for (date, ticker), quotes in spot.groupby(["date", "future_ticker"]):
        settlements = quotes["settlement"].dropna().unique()
        if len(settlements) != 1:
            raise ValueError(f"Missing or conflicting settlement for {ticker} on {date}")

        bids = quotes["bid"].dropna().unique()
        asks = quotes["ask"].dropna().unique()
        bid = bids[0] if len(bids) == 1 else float("nan")
        ask = asks[0] if len(asks) == 1 else float("nan")
        rows.append([date, ticker, settlements[0], bid, ask])

    clean_spot = pd.DataFrame(rows, columns=["date", "future_ticker", "settlement", "bid", "ask"])
    return clean_spot
