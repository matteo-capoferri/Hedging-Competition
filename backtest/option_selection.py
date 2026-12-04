"""Executable front-option ranking with explicit transition cost and liquidity history."""
from dataclasses import dataclass
from math import exp, isfinite, log
from numbers import Integral

import numpy as np
import pandas as pd

from backtest.hedge import option_order, target_option
from preprocessing.options import filter_option_quotes


MODES = ("legacy", "vega_spread", "combined", "liquidity")
MIN_NEW_DAYS = 30
MIN_HELD_DAYS = 15
LIQUIDITY_WINDOW = 20


@dataclass(frozen=True)
class OptionSelectionPolicy:
    mode: str = "legacy"
    alpha: float = log(2.) / log(1.05)
    spread_floor: float = .01
    min_vega: float = .01
    max_lots: int = 2_500

    def __post_init__(self):
        if (self.mode not in MODES or not isfinite(self.alpha) or self.alpha < 0
                or not isfinite(self.spread_floor) or self.spread_floor <= 0
                or not isfinite(self.min_vega) or self.min_vega <= 0
                or not isinstance(self.max_lots, Integral) or isinstance(self.max_lots, bool) or self.max_lots < 1):
            raise ValueError("Invalid option selection mode, alpha, spread floor, minimum vega or lot limit")


class QuoteHistory:
    """Count prior executable two-sided observations on a common exchange calendar."""

    def __init__(self, sessions, market):
        self.sessions = pd.DatetimeIndex(sessions)
        if market.empty:
            self.days = {}
            return
        live = market.loc[market.expiration.gt(market.date)
                          & market.underlying_settlement.between(0, np.inf, inclusive="neither")]
        valid = filter_option_quotes(live)
        valid = valid.loc[valid.date.isin(self.sessions)]
        self.days = {ticker: pd.DatetimeIndex(rows.date.unique()).sort_values()
                     for ticker, rows in valid.groupby("option_ticker", sort=False)}

    def frequency(self, today, ticker):
        end = self.sessions.searchsorted(today)
        start = max(0, end - LIQUIDITY_WINDOW)
        total = end - start
        # The opening session has no historical denominator.
        if not total:
            return 1., 0, 0
        days = self.days.get(ticker)
        count = 0 if days is None else int(days.searchsorted(today) - days.searchsorted(self.sessions[start]))
        return count / total, count, total


@dataclass(frozen=True)
class CandidateScore:
    score: float
    raw_rank: float
    lots: int
    distance: float
    days: int
    delta: float
    vega: float
    spread: float
    frequency: float
    quoted_sessions: int
    market_sessions: int
    close_cost: float
    option_trade_cost: float
    futures_cost: float
    residual_vega: float


@dataclass(frozen=True)
class Selection:
    option: pd.Series | None
    status: str
    ranking: CandidateScore | None = None
    freeze: bool = False
    blocked_reason: str | None = None


def half_spread(bid, ask):
    return (ask - bid) / 2 if pd.notna(bid) and pd.notna(ask) and 0 <= bid <= ask < np.inf else None


def score_candidate(policy, option, mark, greeks, *, today, target, target_vega,
                    current_lots, old_lots, old_greeks, close_cost, futures_half_spread,
                    quote_frequency, barrels, lot_size, tolerance):
    if mark is None or greeks is None:
        return None
    delta, vega = greeks
    if not (-1 <= delta <= 1 and policy.min_vega <= vega < np.inf):
        return None
    spread_half = half_spread(mark.option_bid, mark.option_ask)
    if spread_half is None:
        return None
    exposure = target_vega * barrels
    theoretical_lots = -exposure / (lot_size * vega)
    if not isfinite(theoretical_lots) or abs(round(theoretical_lots)) > policy.max_lots:
        return None
    lots = target_option(current_lots, target_vega, vega, beta=1., barrels=barrels,
                         lot_size=lot_size, tolerance=tolerance)
    if not lots or abs(lots) > policy.max_lots or exposure == 0:
        return None
    filled, _, _ = option_order(current_lots, lots, mark.option_bid, mark.option_ask,
                                 mark.settlement_price, lot_size)
    if filled != lots:
        return None

    # Estimate the extra futures lots induced by this option decision alone.
    if old_greeks is None and old_lots:
        # Without the old delta, its absolute magnitude is bounded by one.
        delta_lots = abs(lots * delta) + abs(old_lots)
    else:
        old_delta_lots = old_lots * old_greeks[0] if old_lots else 0.
        delta_lots = abs(lots * delta - old_delta_lots)
    delta_lots = round(delta_lots)
    if delta_lots and futures_half_spread is None:
        return None
    fut_cost = delta_lots * lot_size * (futures_half_spread or 0.)
    trade_cost = abs(lots - current_lots) * lot_size * spread_half
    total_cost = close_cost + trade_cost + fut_cost

    distance = abs(log(option.strike / target))
    distance_weight = exp(-policy.alpha * distance) if policy.mode in ("combined", "liquidity") else 1.
    frequency, valid_days, market_days = quote_frequency
    liquidity_weight = .25 + .75 * frequency if policy.mode == "liquidity" else 1.
    raw_spread = 2 * spread_half
    spread = max(raw_spread, policy.spread_floor)
    raw_rank = vega / spread * distance_weight * liquidity_weight

    # Compare the per-contract transition cost with the same spread units as the raw rank.
    spread_with_transition = spread + 2 * total_cost / (lot_size * abs(lots))
    residual = exposure + lots * lot_size * vega
    coverage = max(0., 1 - abs(residual) / abs(exposure))
    score = vega / spread_with_transition * distance_weight * liquidity_weight * coverage
    if not 0 < score < np.inf:
        return None
    return CandidateScore(score, raw_rank, lots, distance, (option.expiration-today).days, delta, vega,
                          raw_spread, frequency, valid_days, market_days, close_cost, trade_cost, fut_cost,
                          residual)


class FrontOptionSelector:
    def __init__(self, policy, history, *, barrels, lot_size, tolerance):
        self.policy = policy
        self.history = history
        self.barrels = barrels
        self.lot_size = lot_size
        self.tolerance = tolerance

    def select(self, today, target, target_vega, trading, held, held_lots, future, quote_for):
        if held is not None and held.expiration <= today:
            held, held_lots = None, 0  # Expiry belongs to the existing settlement/delivery path.
        if target is None or target_vega == 0:
            return Selection(None, "close_without_target")
        if not (0 < target < np.inf and isfinite(target_vega)):
            return Selection(held, "invalid_target", freeze=held is not None)

        candidates = trading
        if not trading.empty:
            candidates = trading.loc[((trading.expiration-today).dt.days >= MIN_NEW_DAYS)
                                     & (trading.strike/target).between(.95, 1.05)]
        held_ticker = held.option_ticker if held is not None else None
        keep_eligible = (held is not None and (held.expiration-today).days >= MIN_HELD_DAYS
                         and .95 <= held.strike/target <= 1.05)
        old_greeks = None
        close_cost = 0.
        blocked = None
        if held is not None:
            mark, old_greeks = quote_for(held)
            if mark is None:
                blocked = "missing_close_mark"
            else:
                closed, _, reason = option_order(held_lots, 0, mark.option_bid, mark.option_ask,
                                                 mark.settlement_price, self.lot_size)
                half = half_spread(mark.option_bid, mark.option_ask)
                if closed:
                    blocked = reason or "missing_closing_quote"
                elif half is None:
                    blocked = "missing_close_spread"
                else:
                    close_cost = abs(held_lots) * self.lot_size * half

        choices = {row.option_ticker: row for _, row in candidates.iterrows()
                   if row.option_ticker != held_ticker}
        if keep_eligible:
            choices[held_ticker] = held
        scored = []
        fut_half = half_spread(future.get("bid", np.nan), future.get("ask", np.nan))
        for ticker, option in choices.items():
            same = ticker == held_ticker
            if blocked and not same:
                continue
            mark, greeks = quote_for(option)
            ranking = score_candidate(
                self.policy, option, mark, greeks, today=today, target=target, target_vega=target_vega,
                current_lots=held_lots if same else 0, old_lots=held_lots, old_greeks=old_greeks,
                close_cost=0. if same else close_cost, futures_half_spread=fut_half,
                quote_frequency=self.history.frequency(today, ticker), barrels=self.barrels,
                lot_size=self.lot_size, tolerance=self.tolerance,
            )
            if ranking is not None:
                scored.append((ticker, option, ranking))
        if scored:
            ticker, option, rank = min(scored, key=lambda x: (-x[2].score, x[0] != held_ticker,
                                                              -x[2].days, x[2].distance, x[0]))
            return Selection(option, "maintain" if ticker == held_ticker else
                             ("switch" if held is not None else "open"), rank, blocked_reason=blocked)
        if keep_eligible and old_greeks is not None and old_greeks[1] >= self.policy.min_vega:
            lots = target_option(held_lots, target_vega, old_greeks[1], beta=1., barrels=self.barrels,
                                 lot_size=self.lot_size, tolerance=self.tolerance)
            if lots == 0:
                return Selection(None, "close_zero_lots")
        if keep_eligible or (held is not None and blocked and blocked != "missing_close_spread"):
            status = "blocked_switch" if blocked else "retain_without_rank"
            return Selection(held, status, freeze=True, blocked_reason=blocked)
        # Liquidation may still use the required side alone. A switch needs a priced close.
        return Selection(None, "close_without_candidate" if held is not None else "no_candidate",
                         blocked_reason=blocked)
