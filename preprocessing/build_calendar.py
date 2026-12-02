import numpy as np
import pandas as pd

from config import TRAIN, TEST


def ice_sessions(start, end):
    """ICE Brent trading weekdays verified for the two lab windows."""
    closures = pd.to_datetime(["2020-04-10", "2020-12-25", "2021-01-01", "2022-04-15"])
    return pd.bdate_range(start, end).difference(closures)


def fixing_schedule(config):
    """Use the front future for all fixings except the final one.

    Sessions checked against supplied ICE histories (COJ21 and COZ22 sheets).
    Brent LTD: ICE product 219; October confirmed by TempTradingHours2022, p. 6.
    """
    if config.averaging_month not in (TRAIN.averaging_month, TEST.averaging_month):
        raise ValueError(f"Unverified ICE fixing month: {config.averaging_month}")
    month = pd.Period(config.averaging_month, freq="M")
    dates = ice_sessions(month.start_time, month.end_time)
    if config.front_expiry not in dates or (dates[:-1] >= config.front_expiry).any():
        raise ValueError("Front future must remain unexpired through all preceding fixings")
    first, second = config.contracts
    return pd.DataFrame({"date": dates, "future_ticker":
                         np.where(dates < dates[-1], first, second)})


def build_calendar(valuation_date, contracts, schedule=None):
    if schedule is None:
        for config in (TRAIN, TEST):
            if tuple(contracts) == config.contracts:
                schedule = fixing_schedule(config)
                break
        else:
            raise ValueError("Provide the fixing schedule for these contracts")
    observed = schedule.loc[schedule.date <= valuation_date]
    future = schedule.loc[schedule.date > valuation_date]
    dates = pd.DatetimeIndex(future.date).insert(0, valuation_date)
    return observed, future, (dates[1:] - dates[:-1]).days.to_numpy() / 365
