"""Read the pinned strategy and reconstruct market states from its own inputs."""
from dataclasses import dataclass, replace
from functools import cached_property, lru_cache
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .market_risk import HeldOption, Portfolio


ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "output" / "robustness_audit"
SOURCE_COMMIT = "c23884c502d7ee558b8b136a13aad366b7d1ec15"
ARCHIVE = AUDIT / "c23884c"
if not (ARCHIVE / "main.py").is_file():
    AUDIT.mkdir(exist_ok=True, parents=True)
    source = AUDIT / "c23884c.zip"
    if not source.exists():
        subprocess.run(["git", "archive", "--format=zip", "-o", str(source), SOURCE_COMMIT],
                       cwd=ROOT, check=True)
    with ZipFile(source) as bundle:
        if bundle.comment.decode().strip() != SOURCE_COMMIT:
            raise ValueError(f"{source} is not the pinned Git archive")
        bundle.extractall(ARCHIVE)
sys.path.insert(0, str(ARCHIVE))

from backtest.backtesting import check_accounting, prepare_day
from backtest.hedge import rebalance_future
from backtest.option_marks import mark_option
from config import TRAIN
from main import load_market
from models.black76 import black_76, implied_volatility
from models.estimate_delta_beta import estimate_delta_beta
from models.estimate_rho import estimate_rho
from models.extract_smile import smile_nodes
from preprocessing.build_calendar import build_calendar
from preprocessing.market_inputs import market_inputs
from preprocessing.read_fixings import read_fixings
from pricing.calculate_collar_strike_mm import calculate_collar_strike_mm
from pricing.make_collar_pricer_mm import make_collar_pricer_mm
from pricing.price_collar import price_collar
from pricing.select_vols import select_vols


@dataclass(frozen=True)
class CollarMarket:
    today: pd.Timestamp
    observed: np.ndarray
    fixing_dates: pd.DatetimeIndex
    mask: np.ndarray
    curves: tuple
    forwards: np.ndarray
    settings: dict
    barrels: int

    def pricers(self, sticky, level, skew, rho, days):
        total = len(self.observed) + len(self.mask)
        settings = dict(self.settings)
        settings["correlation"] = np.clip(settings["correlation"] + rho, -.9999, .9999) if rho else settings["correlation"]
        if not len(self.mask):
            p = price_collar(self.observed, np.empty((1, 0)), settings["Kp"], settings["Kc"], settings["DF"])
            return lambda _f: self.barrels * p
        times = np.maximum(0, (self.fixing_dates - self.today).days.to_numpy() + days) / 365
        steps = np.diff(times, prepend=0.)
        markets = []
        for reference, curve in self.curves:
            k, vol = np.asarray(curve["K"]), np.asarray(curve["IV"])
            if level or skew:
                z = np.clip(np.log(k / reference) / .15, -1., 1.)
                vol = np.maximum(.005, vol + level + skew * z)
            markets.append((reference, {"K": k, "IV": vol}))
        if sticky:
            mm = make_collar_pricer_mm(self.observed, self.mask, steps, *markets, settings)
            return lambda f: self.barrels * mm(*f)

        # Freeze the two MM leg IVs at their separate unshocked equivalent strikes.
        # Put-call parity converts a call at Kp into the put without changing the pricing model.
        spot_average = np.where(self.mask, *self.forwards).mean()
        observed_sum = self.observed.sum()
        flat_calls = []
        for key in ("Kp", "Kc"):
            k = (total * settings[key] - observed_sum) / len(self.mask)
            if k > 0:
                vol = select_vols(k, markets[0][0], markets[1][0], spot_average,
                                  markets[0][1], markets[1][1])
            else:
                vol = (0., 0.)
            flat = [(m[0], {"K": [m[0]], "IV": [v]}) for m, v in zip(markets, vol)]
            flat_calls.append(make_collar_pricer_mm(self.observed, self.mask, steps, *flat,
                                                   dict(settings, Kp=0., Kc=settings[key])))

        def fixed(f):
            price_average = (observed_sum + np.where(self.mask, *f).sum()) / total
            parity = settings["DF"] * (settings["Kp"] - price_average)
            return self.barrels * (parity + flat_calls[1](*f) - flat_calls[0](*f))
        return fixed

    @cached_property
    def base_pricers(self):
        return {sticky: self.pricers(sticky, 0., 0., 0., 0) for sticky in (True, False)}

    def value(self, moves, sticky=True, level=0., skew=0., rho=0., days=0):
        price = self.forwards + moves
        if not np.isfinite(price).all() or np.any(price <= 0):
            raise ValueError("Non-positive shocked collar future")
        pricer = (self.pricers(sticky, level, skew, rho, days)
                  if level or skew or rho or days else self.base_pricers[sticky])
        return pricer(price)


class TrainingMarket:
    def __init__(self):
        cfg = replace(TRAIN, excel=ROOT.parent / "COJ21_COZ22_historical_series.xlsx",
                      parquet=ROOT.parent / "unpivoted_bid_offer_train_clean.parquet",
                      sofr=ROOT / "data" / "SOFR.csv")
        (self.dates, settings, self.spot, self.smiles, self.trading), self.kw = load_market(cfg)
        self.contracts = cfg.contracts
        self.lot = self.kw["lot_size"]
        self.barrels = self.kw["barrels"]
        assert self.dates.max() < pd.Timestamp("2021-04-06")
        schedule = settings["schedule"].copy()
        before_expiry = schedule.loc[schedule.date.lt(cfg.front_expiry), "date"]
        schedule["future_ticker"] = np.where(schedule.date.le(before_expiry.iloc[-2]), *cfg.contracts)
        assert schedule.future_ticker.value_counts().to_dict() == {"COJ21": 18, "COK21": 2}
        _, future, time = build_calendar(self.dates[0], cfg.contracts, schedule)
        kp = calculate_collar_strike_mm(
            *(self.spot.at[(self.dates[0], c), "settlement"] for c in self.contracts),
            self.smiles, self.dates[0], cfg.contracts, future, time, cfg.call_strike,
            correlation=estimate_rho(self.dates[0], self.spot, self.contracts))
        self.settings = dict(settings, Kp=kp, schedule=schedule)
        self.raw = self.kw["marking_quotes"]
        self.calibration = self.kw["calibration_quotes"]
        self.market_days = dict(tuple(self.raw.groupby("date", sort=False)))
        self.cal_days = dict(tuple(self.calibration.groupby("date", sort=False)))
        self.option_rows = dict(tuple(self.raw.groupby("option_ticker", sort=False)))
        self.weights = {}

    def collar(self, today):
        _, settings, _ = prepare_day(today, self.settings, self.spot, None,
                                     self.kw["sofr"], self.kw["payment_date"])
        observed, future, _ = build_calendar(today, self.contracts, settings["schedule"])
        mask = future.future_ticker.eq(self.contracts[0]).to_numpy()
        curves = (market_inputs(today, self.contracts[0], mask.any(), self.spot, self.smiles),
                  market_inputs(today, self.contracts[1], (~mask).any(), self.spot, self.smiles))
        forwards = np.array([self.spot.at[(today, c), "settlement"] for c in self.contracts])
        return CollarMarket(today, read_fixings(observed, self.spot), pd.DatetimeIndex(future.date),
                            mask, curves, forwards, settings, self.barrels)

    @lru_cache(maxsize=32)
    def mark(self, today, ticker):
        hist = self.option_rows[ticker]
        metadata = hist.loc[hist.date.le(today)].iloc[-1]
        quotes = self.cal_days.get(today, self.calibration.iloc[:0])
        mark, quote = mark_option(today, metadata, quotes, self.market_days.get(today, self.raw.iloc[:0]), self.spot)
        underlying, kind = quote.actual_underlying_ticker, quote.option_type
        forward = (self.spot.at[(today, underlying), "settlement"] if (today, underlying) in self.spot.index
                   else self.raw.loc[self.raw.date.le(today) & self.raw.actual_underlying_ticker.eq(underlying)]
                   .sort_values("date").underlying_settlement.iloc[-1])
        time = (quote.expiration - today).days / 365
        iv = quote.get("mark_iv")
        if iv is None:
            iv = implied_volatility(quote.underlying_settlement, quote.strike, quote.time_to_expiry_days / 365,
                                    quote.settlement_price, kind)
        if not (np.isfinite([forward, time, iv]).all() and min(forward, time, iv) > 0):
            raise ValueError(f"Invalid option inputs for {ticker} on {today}")
        return mark, quote, forward, time, iv

    @lru_cache(maxsize=32)
    def option_curve(self, today, underlying, expiry):
        quotes = self.cal_days.get(today, self.calibration.iloc[:0])
        peers = quotes.loc[quotes.actual_underlying_ticker.eq(underlying) & quotes.expiration.eq(expiry)]
        nodes = smile_nodes(peers, time=(expiry - today).days / 365, skip_invalid=True)
        return nodes.index.to_numpy(), nodes.to_numpy()

    def option(self, today, ticker, lots):
        mark, quote, forward, time, iv = self.mark(today, ticker)
        underlying = quote.actual_underlying_ticker
        weights = estimate_delta_beta(today, underlying, self.contracts, self.spot, self.raw)
        if weights is None:
            weights = self.weights.get(underlying)
        if weights is None:
            raise ValueError(f"No causal proxy delta weights for {ticker} on {today}")
        self.weights[underlying] = weights
        strikes, vols = self.option_curve(today, underlying, quote.expiration)
        return HeldOption(lots, self.lot, float(mark.settlement_price), forward, np.asarray(weights),
                          quote.strike, time, iv, quote.option_type, strikes, vols, black_76,
                          proxy=underlying not in self.contracts)

    def portfolio(self, state, book):
        return Portfolio(state.forwards, tuple(self.option(state.today, ticker, lots)
                         for ticker, lots in book), state.value)



