"""Causal recovery of missing option risk. No correction on a matched book."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from backtest.hedge import rebalance_future
from models.black76 import black_76, implied_volatility
from preprocessing.build_calendar import build_calendar
from preprocessing.market_inputs import market_inputs
from preprocessing.read_fixings import read_fixings

from .protection import economic_grid
from experiments.futures_overlay.archive import CollarMarket


@dataclass(frozen=True)
class OptionRisk:
    ticker: str
    lots: int
    forward: float
    strike: float
    time: float
    iv: float
    kind: str
    weights: np.ndarray
    iv_weights: np.ndarray

    def changes(self, moves, iv_moves, lot):
        forwards = self.forward + moves @ self.weights
        vol = self.iv + iv_moves
        if (min(forwards) <= 0 or min(vol) <= 0
                or not np.isfinite(forwards).all() or not np.isfinite(vol).all()):
            raise ValueError(f"{self.ticker}: inadmissible shock")
        base = black_76(self.forward, self.strike, self.time, self.iv, self.kind)
        shocked = [black_76(f, self.strike, self.time, v, self.kind)
                   for f, v in zip(forwards, vol)]
        return self.lots * lot * (np.asarray(shocked) - base)


def option_risk(today, quote, lots, weights, spot, market, iv_weights):
    ticker, underlying = quote.option_ticker, quote.actual_underlying_ticker
    from .lifecycle import future_market
    forward, _, _ = future_market(today, underlying, spot, market)
    time = (quote.expiration - today).days / 365
    iv = quote.get("mark_iv")
    if iv is None:
        iv = implied_volatility(quote.underlying_settlement, quote.strike,
                                quote.time_to_expiry_days / 365, quote.settlement_price,
                                quote.option_type)
    weights = np.asarray(weights, dtype=float)
    if (weights.shape != (2,) or not np.isfinite(weights).all()
            or not np.isfinite([time, iv, forward]).all() or min(time, iv, forward) <= 0):
        raise ValueError(f"{ticker}: unsupported option risk")
    return OptionRisk(ticker, lots, forward, quote.strike, time, iv, quote.option_type,
                      weights, np.asarray(iv_weights, dtype=float))


def option_vectors(book, forwards, lot):
    bump = np.diag(np.asarray(forwards) * .001)
    delta = np.zeros(2)
    vega = np.zeros(2)
    for instrument in book:
        # Same fixed-strike IV convention for the actual and target book.
        pm = instrument.changes(np.vstack([bump, -bump]), np.zeros(4), lot)
        dv = instrument.changes(np.zeros((2, 2)), np.array([.0001, -.0001]), lot)
        delta += (pm[:2] - pm[2:]) / (2 * bump.diagonal())
        vega += (dv[0] - dv[1]) / .0002 * instrument.iv_weights
    return delta, vega


def collar_reprice(today, settings, spot, smiles, forwards, barrels, moves, vols, *, sticky=False):
    observed, future, _ = build_calendar(today, settings["contracts"], settings["schedule"])
    mask = future.future_ticker.eq(settings["contracts"][0]).to_numpy()
    curves = tuple(market_inputs(today, ticker, active, spot, smiles)
                   for ticker, active in zip(settings["contracts"], (mask.any(), (~mask).any())))
    market = CollarMarket(today, read_fixings(observed, spot), pd.DatetimeIndex(future.date), mask, curves,
                          np.asarray(forwards), settings, barrels)
    base = market.value(np.zeros(2), sticky)
    return np.array([market.value(move, sticky, level=vol) - base for move, vol in zip(moves, vols)])


def recovery(forwards, actual, missing_delta, current, baseline, bp, ap, lot, barrels,
             *, known, limit=None, fallback=None):
    """Reprice a small deterministic set around the lost-delta target.

    The correction is economically capped by the collar notional, and candidates
    pass a stress-risk and executable round-trip cost gate.
    """
    moves, _, probabilities = economic_grid(forwards)
    max_lots = int(barrels // lot if limit is None else min(barrels // lot, limit))
    origin = np.asarray(baseline, dtype=int)
    current = np.asarray(current, dtype=int)
    bp, ap = np.asarray(bp), np.asarray(ap)
    live = np.isfinite(bp) & np.isfinite(ap) & (bp > 0) & (bp <= ap)
    spread = np.where(live, ap - bp, 0.) * lot
    need = np.clip(-np.asarray(missing_delta) / lot, -max_lots, max_lots)

    def attainable(target):
        return np.where(live, target, current)

    base = attainable(origin if fallback is None else np.asarray(fallback, dtype=int))

    def rms(pos):
        pnl = actual + moves @ (lot * pos)
        return np.sqrt(probabilities @ pnl**2)

    base_risk = rms(base)
    best_cost = float(base_risk.max() + spread @ abs(base - current) / 2)
    winner = base
    # Fractions approximate a substantial correction without estimating a covariance.
    for scale in (0., .25, .5, 1.) if known else (.25, .5):
        for axes in ((1, 0), (0, 1), (1, 1)):
            q = attainable(origin + np.rint(scale * need * axes).astype(int))
            entry = spread @ abs(q - current) / 2
            unwind = spread @ abs(q - base) / 2
            risk = rms(q)
            saving = base_risk.max() - risk.max()
            cost = risk.max() + entry + unwind
            if (np.max(abs(q[live] - origin[live]), initial=0) <= max_lots
                    and np.max(abs(q[live] - base[live]), initial=0) <= max_lots
                    and np.all(risk <= base_risk + 1e-8)
                    and saving > entry + unwind and cost < best_cost):
                winner, best_cost = q, cost
    return winner, float(base_risk.max()), float(rms(winner).max())


def substitute(reference, target_qty, target_greeks, pool, today, spot, raw, mark_greeks,
               lot, limit, *, held_greeks=None, held_qty=0):
    """Same put/call and actual future. Rank dollar profile error plus spread."""
    f = reference.underlying_settlement
    if not np.isfinite(f) or f <= 0 or not np.isfinite(target_greeks).all():
        return None
    scale = lot * np.array([.02 * f, .01])
    target = target_qty * np.asarray(target_greeks) * scale
    loss = np.linalg.norm(target if held_greeks is None
                          else target - held_qty * np.asarray(held_greeks) * scale)
    pick = None
    subset = pool.loc[pool.option_type.eq(reference.option_type)
                      & pool.actual_underlying_ticker.eq(reference.actual_underlying_ticker)
                      & pool.option_ticker.ne(reference.option_ticker)
                      & (pool.expiration - today).dt.days.ge(15)]
    for row in subset.sort_values("option_ticker").itertuples(index=False):
        if not (0 < row.option_bid <= row.option_ask < np.inf
                and np.isfinite(row.settlement_price)):
            continue
        try:
            quote = pool.loc[pool.option_ticker.eq(row.option_ticker)].iloc[0]
            mark, greeks = mark_greeks(quote)
        except (ValueError, KeyError, ArithmeticError):
            continue
        vector = np.array(greeks) * scale
        if not np.isfinite(vector).all() or vector[1] <= 0:
            continue
        q = int(np.clip(np.rint(target @ vector / (vector @ vector)), -limit, limit))
        if not q or np.sign(q) != np.sign(target_qty):
            continue
        _, pnl = rebalance_future(0, q, mark.option_bid, mark.option_ask, mark.settlement_price, lot)
        cost = max(0., -pnl) + abs(q) * (mark.option_ask - mark.option_bid) * lot / 2
        score = np.linalg.norm(target - q * vector) + cost
        if score < loss:
            loss, pick = score, (row.option_ticker, q)
    return pick
