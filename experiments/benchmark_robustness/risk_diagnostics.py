"""Option risk diagnostics shared by the audited normal replay."""
from dataclasses import dataclass

import numpy as np

from models.black76 import black_76, implied_volatility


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
