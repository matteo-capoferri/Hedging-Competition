"""Read-only, sequential full-revaluation attribution for the MM backtest."""
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
import pandas as pd

from backtest.option_marks import model_option_quote
from models.black76 import black_76, black_greeks
from models.estimate_delta_beta import estimate_delta_beta
from models.estimate_iv_beta import estimate_iv_beta
from preprocessing.build_calendar import build_calendar
from preprocessing.read_fixings import read_fixings
from pricing.make_collar_pricer_mm import make_collar_pricer_mm
from pricing.price_collar import price_collar


MARKET_FACTORS = ("time", "fixings", "future_april", "future_may", "future_other",
                  "smile_level", "smile_shape", "correlation", "discount")
COMPONENTS = ("issuance", *MARKET_FACTORS, "expiry_delivery", "observed_mark_basis",
              "model_mark_basis", "futures_execution", "options_execution", "funding", "unexplained")
PREFIX = "pnl_attr_"


@dataclass(frozen=True)
class Smile:
    moneyness: np.ndarray
    iv: np.ndarray

    @property
    def level(self):
        return float(np.interp(1., self.moneyness, self.iv))

    def market(self, forward):
        return forward, {"K": self.moneyness * forward, "IV": self.iv}


@dataclass(frozen=True)
class CollarState:
    date: pd.Timestamp
    observed: np.ndarray
    fixing_dates: pd.DatetimeIndex
    first_contract: np.ndarray
    forwards: tuple
    smiles: tuple
    rho: float
    df: float

    def pricer(self, settings):
        args = dict(Kp=settings["Kp"], Kc=settings["Kc"], DF=self.df, correlation=self.rho)
        if self.fixing_dates.empty:
            payoff = price_collar(self.observed, np.empty((1, 0)), args["Kp"], args["Kc"], self.df)
            return lambda *_: payoff
        # After the clock rolls, elapsed fixings are provisionally at zero time until replaced.
        times = np.maximum(0, (self.fixing_dates - self.date).days.to_numpy()) / 365
        steps = np.diff(times, prepend=0.)
        markets = [
            smile.market(forward) if smile is not None else (1., {"K": [1.], "IV": [0.]})
            for smile, forward in zip(self.smiles, self.forwards)
        ]
        return make_collar_pricer_mm(self.observed, self.first_contract, steps, *markets, args)

    def value(self, settings):
        return self.pricer(settings)(*self.forwards)


def collar_snapshot(today, settings, spot, supported):
    if not supported:
        return None
    contracts = settings["contracts"]
    observed, future, _ = build_calendar(today, contracts, settings.get("schedule"))
    forwards = tuple(float(spot.at[(today, c), "settlement"]) for c in contracts)
    curves = []
    for c in contracts:
        decision = settings["smile_decisions"].get((today, c))
        if decision is None:
            raise ValueError(f"{today:%Y-%m-%d} missing collar smile diagnostics for {c}")
        if decision.source == "inactive":
            curves.append(None)
        else:
            curves.append(Smile(np.asarray(decision.smile["K"]) / decision.price,
                                np.asarray(decision.smile["IV"], dtype=float)))
    return CollarState(today, read_fixings(observed, spot), pd.DatetimeIndex(future.date),
                       future.future_ticker.eq(contracts[0]).to_numpy(), forwards, tuple(curves),
                       settings.get("correlation", .8), settings["DF"])


def collar_steps(previous, current, settings):
    """Return increments from the frozen old state to the actual new state."""
    clock = replace(previous, date=current.date)
    fixed = replace(clock, observed=current.observed, fixing_dates=current.fixing_dates,
                    first_contract=current.first_contract)
    april = replace(fixed, forwards=(current.forwards[0], previous.forwards[1]))
    may = replace(april, forwards=current.forwards)
    level_curves = tuple(
        replace(old, iv=old.iv * (new.level / old.level))
        if old is not None and new is not None and old.level else new
        for old, new in zip(previous.smiles, current.smiles)
    )
    level = replace(may, smiles=level_curves)
    shape = replace(level, smiles=current.smiles)
    correlation = replace(shape, rho=current.rho)
    states = (previous, clock, fixed, april, may, level, shape, correlation, current)
    steps = ("time", "fixings", "future_april", "future_may", "smile_level", "smile_shape",
             "correlation", "discount")
    return dict(zip(steps, np.diff([state.value(settings) for state in states])))


@dataclass(frozen=True)
class OptionState:
    underlying: str
    expiration: pd.Timestamp
    strike: float
    kind: str
    mark: float
    mark_source: str
    quote_date: pd.Timestamp
    forward: float = np.nan
    iv: float = np.nan
    atm: float = np.nan
    risk_iv: float = np.nan
    theory_source: str = "unsupported"
    extrapolated: bool = False

    def price(self, forward, time, iv):
        return black_76(forward, self.strike, time, iv, self.kind)

    def time(self, day):
        return max(0, (self.expiration - day).days) / 365.


def option_snapshot(today, mark, greek_quote, daily, spot):
    mark_state = OptionState(mark.actual_underlying_ticker, mark.expiration, float(mark.strike),
                             mark.option_type, float(mark.settlement_price), mark.mark_source,
                             mark.quote_date)
    if mark.expiration <= today:
        return replace(mark_state, forward=mark.expiry_future_settlement, theory_source="expiry_intrinsic")
    try:
        theory = model_option_quote(today, mark, daily, spot, include_atm=True)
        source = "same_expiry_peers"
    except ValueError:
        theory, source = greek_quote, "own_or_operational_iv"
    if theory is None:
        return mark_state
    forward = (spot.at[(today, mark_state.underlying), "settlement"]
               if (today, mark_state.underlying) in spot.index else theory.underlying_settlement)
    iv = theory.mark_iv
    if not 0 < forward < np.inf or not 0 < iv < np.inf:
        return mark_state
    atm = theory.get("atm_iv")
    risk_iv = greek_quote.mark_iv if greek_quote is not None else iv
    return replace(mark_state, forward=forward, iv=iv, atm=atm if atm is not None else np.nan,
                   risk_iv=risk_iv, theory_source=source, extrapolated=bool(theory.get("iv_extrapolated", False)))


def option_steps(previous, current, previous_day, today, contracts):
    """One barrel of a frozen option position, anchored to its initial booked mark."""
    actual = current.mark - previous.mark
    t0, t1 = previous.time(previous_day), previous.time(today)
    if not (np.isfinite([previous.forward, previous.iv, current.forward]).all()
            and (t1 == 0 or np.isfinite(current.iv))):
        return {"unexplained": actual}, np.nan, np.nan, "unsupported"
    initial = previous.price(previous.forward, t0, previous.iv)
    rolled = previous.price(previous.forward, t1, previous.iv)
    moved = previous.price(current.forward, t1, previous.iv)
    split = "expired"
    leveled = end = moved
    if t1 > 0:
        split = "atm_and_shape" if np.isfinite([previous.atm, current.atm]).all() else "local_iv_only"
        level_iv = previous.iv * current.atm / previous.atm if split == "atm_and_shape" else current.iv
        leveled = previous.price(current.forward, t1, level_iv)
        end = previous.price(current.forward, t1, current.iv)
    future_factor = dict(zip(contracts, ("future_april", "future_may"))).get(previous.underlying, "future_other")
    observed = current.mark_source in ("settlement", "expiry_settlement", "expiry_worthless_min_tick")
    basis = "observed_mark_basis" if observed else "model_mark_basis"
    anchored_end = previous.mark + (end - initial)
    return ({"time": rolled - initial, future_factor: moved - rolled, "smile_level": leveled - moved,
             "smile_shape": end - leveled, basis: current.mark - anchored_end},
            initial, anchored_end, split)


def finite_future_risk(value, forwards):
    """Central spot-space differences. Deltas per USD/bbl, gamma per (USD/bbl)^2."""
    forwards = np.array(forwards, dtype=float)
    bumps = np.diag(forwards * .001)
    base = value(*forwards)
    plus = np.array([value(*(forwards + h)) for h in bumps])
    minus = np.array([value(*(forwards - h)) for h in bumps])
    delta = (plus - minus) / (2 * bumps.diagonal())
    main_gamma = (plus - 2*base + minus) / bumps.diagonal()**2
    h, k = bumps
    cross = (value(*(forwards+h+k)) - value(*(forwards+h-k))
             - value(*(forwards-h+k)) + value(*(forwards-h-k))) / (4*h[0]*k[1])
    return delta, np.array([[main_gamma[0], cross], [cross, main_gamma[1]]])


def collar_risk(state, settings, barrels):
    if state is None:
        return np.full(2, np.nan), np.full((2, 2), np.nan), np.full(2, np.nan)
    value = state.pricer(settings)
    delta, gamma = finite_future_risk(value, state.forwards)
    vegas = np.zeros(2)
    for i, smile in enumerate(state.smiles):
        if smile is None or smile.iv.min() <= 0.:
            continue
        bump = min(1e-4, float(smile.iv.min()) / 2)
        shifted = list(state.smiles)
        shifted[i] = replace(smile, iv=smile.iv + bump)
        up = replace(state, smiles=tuple(shifted)).value(settings)
        shifted[i] = replace(smile, iv=smile.iv - bump)
        down = replace(state, smiles=tuple(shifted)).value(settings)
        vegas[i] = (up - down) / (2*bump)
    return barrels * delta, barrels * gamma, barrels * vegas


class RiskAttribution:
    """Collect diagnostics after execution. No result from this class enters an order."""
    def __init__(self, contracts, spot, quotes, barrels, lot_size):
        self.contracts = contracts
        self.spot = spot
        self.quotes = quotes
        self.barrels = barrels
        self.lot_size = lot_size
        self.previous_state = None
        self.previous_day = None
        self.previous_options = {}
        self.option_rows = []
        self.seconds = 0.

    def movements(self, today, entry, state, old_book, options, futures_moves, delivery_pnl):
        amounts = dict.fromkeys(COMPONENTS, 0.)
        amounts.update(futures_execution=entry["execution_pnl"], options_execution=entry["option_execution_pnl"],
                       funding=entry["interest_pnl"], expiry_delivery=delivery_pnl)
        for factor, move in zip(("future_april", "future_may", "future_other"), futures_moves):
            amounts[factor] += move
        status = "complete"
        if self.previous_day is None:
            amounts["issuance"] = entry["collar_pnl"]
            status = "issuance" if state is not None else "unsupported_collar_interval"
        elif self.previous_state is None or state is None:
            status = "unsupported_collar_interval"
            for factor in MARKET_FACTORS:
                amounts[factor] = np.nan
        else:
            steps = collar_steps(self.previous_state, state, entry["settings"])
            if not np.isclose(sum(steps.values()) * self.barrels, entry["collar_pnl"], atol=1e-6, rtol=0.):
                raise ValueError(f"{today:%Y-%m-%d} MM attribution endpoints do not match booked collar P&L")
            for factor, move in steps.items():
                amounts[factor] += self.barrels * move

        unsupported = 0
        option_pnl = 0.
        for name, (ticker, quantity) in old_book.items():
            previous, current = self.previous_options[ticker], options[ticker]
            steps, initial, anchored, split = option_steps(previous, current, self.previous_day, today, self.contracts)
            exposure = quantity * self.lot_size
            unsupported += split == "unsupported"
            option_pnl += exposure * (current.mark - previous.mark)
            for factor, move in steps.items():
                amounts[factor] += exposure * move
            self.option_rows.append(dict(date=today, leg=name, ticker=ticker, lots_t_minus_1=quantity,
                underlying=current.underlying, expiration=current.expiration,
                previous_mark=previous.mark, current_mark=current.mark, initial_theory=initial,
                anchored_theory=anchored, smile_split=split, previous_mark_source=previous.mark_source,
                current_mark_source=current.mark_source, previous_quote_date=previous.quote_date,
                current_quote_date=current.quote_date, previous_theory_source=previous.theory_source,
                current_theory_source=current.theory_source, previous_iv_extrapolated=previous.extrapolated,
                current_iv_extrapolated=current.extrapolated, current_quote_stale=current.quote_date != today,
                **{PREFIX + key: exposure * move for key, move in steps.items()}))
        if not (np.isclose(option_pnl, entry["options_pnl"], atol=1e-6, rtol=0.)
                and np.isclose(sum(futures_moves) + delivery_pnl, entry["futures_pnl"], atol=1e-6, rtol=0.)):
            raise ValueError(f"{today:%Y-%m-%d} actual hedge movements do not match accounting")
        if unsupported and status == "complete":
            status = "unattributed_option_mark"
        error = sum(amounts.values()) - entry["hedged_pnl"]
        if np.isfinite(entry["hedged_pnl"]) and not np.isclose(error, 0., atol=1e-6, rtol=0.):
            raise ValueError(f"{today:%Y-%m-%d} attributed P&L does not reconcile to accounting")
        return {**{PREFIX + key: move for key, move in amounts.items()},
                "attribution_error": error, "attribution_status": status,
                "attribution_options_unsupported": int(unsupported)}

    def exposure(self, today, old_book, new_book, options, old_futures, new_futures,
                 state, settings, last_weights):
        collar = collar_risk(state, settings, self.barrels)
        identity = {c: weights for c, weights in zip(self.contracts, np.eye(2))}
        delta_map = dict(identity)
        vega_map = dict(identity)
        underlyings = {option.underlying for option in options.values()}
        underlyings.update(c for holdings in (old_futures, new_futures) for c, lots in holdings.items() if lots)
        for underlying in underlyings - set(self.contracts):
            w = estimate_delta_beta(today, underlying, self.contracts, self.spot, self.quotes)
            if w is None:
                w = last_weights.get(underlying)
            delta_map[underlying] = np.asarray(w if w is not None else (np.nan, np.nan))
            if any(option.underlying == underlying and option.expiration > today for option in options.values()):
                beta, _ = estimate_iv_beta(today, self.contracts[1], underlying, self.quotes)
                if beta is not None and beta > 0:
                    vega_map[underlying] = np.array([0., 1 / beta])
                else:
                    vega_map[underlying] = np.full(2, np.nan)

        def risk(book, futures):
            delta, gamma, vega = (values.copy() for values in collar)
            for underlying, lots in futures.items():
                if lots:
                    delta += delta_map.get(underlying, np.full(2, np.nan)) * (lots * self.lot_size)
            for ticker, lots in book.values():
                option = options[ticker]
                t = option.time(today)
                if t == 0:
                    continue
                if not 0 < option.risk_iv < np.inf:
                    delta[:], gamma[:], vega[:] = np.nan, np.nan, np.nan
                    continue
                f, iv = option.forward, option.risk_iv
                d, v = black_greeks(f, option.strike, t, iv, option.kind)
                h = .001 * f
                g = (option.price(f+h, t, iv) - 2*option.price(f, t, iv) + option.price(f-h, t, iv)) / h**2
                w = delta_map[option.underlying]
                exposure = lots * self.lot_size
                delta += exposure * d * w
                gamma += exposure * g * np.outer(w, w)
                vega += exposure * v * vega_map[option.underlying]
            return delta, gamma, vega

        result = {}
        for label, book, futures in (("pre", old_book, old_futures), ("post", new_book, new_futures)):
            delta, gamma, vega = risk(book, futures)
            for i, leg in enumerate(("april", "may")):
                result[f"risk_{label}_delta_{leg}"] = delta[i]
                result[f"risk_{label}_vega_{leg}"] = vega[i]
                result[f"risk_{label}_gamma_{leg}"] = gamma[i, i]
            result[f"risk_{label}_cross_gamma"] = gamma[0, 1]
        return result

    def record(self, today, entry, settings, *, old_book, new_book, marks, greek_quotes, daily,
               old_futures, new_futures, futures_moves, delivery_pnl, last_weights):
        start = perf_counter()
        state = collar_snapshot(today, settings, self.spot, not entry["collar_valuation_unsupported"])
        if state is not None and not np.isclose(state.value(settings), entry["collar_value_per_barrel"],
                                                atol=1e-12, rtol=0.):
            raise ValueError(f"{today:%Y-%m-%d} MM snapshot differs from booked collar value")
        options = {ticker: option_snapshot(today, marks[ticker], greek_quotes.get(ticker), daily, self.spot)
                   for ticker in {t for t, _ in (*old_book.values(), *new_book.values())}}
        amounts = self.movements(today, dict(entry, settings=settings), state, old_book, options,
                                 futures_moves, delivery_pnl)
        risks = self.exposure(today, old_book, new_book, options, old_futures, new_futures,
                              state, settings, last_weights)
        self.previous_options = {ticker: options[ticker] for ticker, _ in new_book.values()}
        self.previous_state, self.previous_day = state, today
        elapsed = perf_counter() - start
        self.seconds += elapsed
        return dict(amounts, **risks, attribution_seconds=elapsed)
