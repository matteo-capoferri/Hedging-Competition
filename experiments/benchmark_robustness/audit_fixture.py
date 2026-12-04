from dataclasses import dataclass
import numpy as np
import pandas as pd
from models.black76 import black_76

@dataclass(frozen=True)
class Scenario:
    name: str
    sessions: int = 72
    lost: float = 0.
    early: bool = False
    blackout: bool = False
    wider: bool = False
    extreme: bool = False
    substitute: bool = False
    positive_iv: bool = False


def build(scenario, seed):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2005-01-03", periods=scenario.sessions)
    futures = ("SYN1", "SYN2")
    fixing = pd.DataFrame(dict(date=dates[-20:], future_ticker=[futures[0]]*18+[futures[1]]*2))
    args = dict(contracts=futures, schedule=fixing, Kp=64., Kc=73., allow_proxies=False)
    end = dates[-1]
    expiries = [end + pd.Timedelta(days=12)]
    start = int(scenario.sessions * .40)
    roll = int(scenario.sessions * .65)
    dim = 1. if scenario.positive_iv else -1.
    if scenario.early:
        expiries.insert(0, dates[roll])
        start = roll - 24
    half = .09 if scenario.wider else .025
    growth_days = pd.Series(dates, index=dates).diff().dt.days.fillna(0)
    sofr = pd.DataFrame(dict(known_rate=.035, cash_growth=1+.035*growth_days/360), index=dates)
    drivers = rng.normal(size=(len(dates), 3))
    forward = 69. + np.cumsum(.39*drivers[:, 0])
    basis = 1. + .24*drivers[:, 1]
    if scenario.early:
        # A joint move around the liquidity window, different from the one used
        # in the decision grid; the old option becomes materially ITM.
        index = np.arange(len(dates))
        forward += 5. * np.clip((index-start)/max(1, roll-start), 0, 1)
        basis += np.where((index >= roll-2) & (index <= roll+3), .9, 0)
    if scenario.extreme:
        forward += np.where(np.arange(len(dates)) >= start, 14., 0.)
    ivs = .28 + np.cumsum(.002*dim*drivers[:, 0]+.0015*drivers[:, 2])
    underlying, rows, caps = [], [], {}
    smiles = {contract: {} for contract in futures}
    strikes = np.arange(55., 85., 2.)
    for i, day in enumerate(dates):
        outage = start <= i <= (roll+4 if scenario.early else start+8)
        for j, contract in enumerate(futures):
            f = round(forward[i]+j*basis[i], 2)
            future_half = .12 if scenario.wider else .015
            blocked = scenario.blackout and roll-1 <= i <= roll+3
            underlying.append((day, contract, f, np.nan if blocked else f-future_half,
                                                 np.nan if blocked else f+future_half))
            vol = ivs[i] + (.11 if scenario.extreme and i >= start else 0)
            smile = np.maximum(.09, vol - .20 * np.log(strikes/f) + .09*np.log(strikes/f)**2)
            smiles[contract][day] = {"K": strikes, "IV": smile}
            for expiry in expiries:
                dt = (expiry-day).days
                if dt < 0:
                    continue
                for k, sigma in zip(strikes, smile):
                    for kind in ("Put", "Call"):
                        ticker = f"{contract}-{expiry.date()}-{kind}-{k:g}"
                        intrinsic = max(0., (1 if kind == "Call" else -1)*(f-k))
                        value = black_76(f, k, dt/365, sigma, kind) if dt else intrinsic
                        bid, ask = max(.001, value-half), max(.002, value+half)
                        if scenario.early and outage:
                            bid = ask = np.nan
                        # Partial liquidity only limits new and rebalance fills;
                        # cap the entire order when the book is initially opened.
                        if scenario.lost and i <= 8:
                            if scenario.substitute:
                                if k in (63., 65., 71., 73., 75.):
                                    bid = ask = np.nan
                            else:
                                # Actual fractional depth is set below relative to
                                # the normal book's simultaneous actionable target.
                                caps[day, ticker] = scenario.lost
                        rows.append(dict(date=day, option_ticker=ticker, expiration=expiry,
                            actual_underlying_ticker=contract, strike=k, option_type=kind,
                            settlement_price=value, underlying_settlement=f,
                            time_to_expiry_days=dt, option_bid=bid, option_ask=ask,
                            underlying_bid=f-future_half, underlying_ask=f+future_half))
    raw = pd.DataFrame(rows)
    # The reference universe can contain indicative quotes and published marks
    # when the actual execution venue has no actionable sides.
    eligible = raw.loc[raw.time_to_expiry_days.gt(0)].copy()
    eligible["option_bid"] = eligible.option_bid.fillna((eligible.settlement_price-half).clip(.001))
    eligible["option_ask"] = eligible.option_ask.fillna((eligible.settlement_price+half).clip(.002))
    spot = pd.DataFrame(underlying, columns=["date", "ticker", "settlement", "bid", "ask"]
                        ).set_index(["date", "ticker"])
    return (dates, args, spot, smiles, eligible), dict(
        sofr=sofr, payment_date=end, marking_quotes=raw, calibration_quotes=eligible), caps, start, roll


