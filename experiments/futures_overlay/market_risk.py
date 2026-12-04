"""Frozen-book futures revaluation. Prices at zero shock are booked marks."""
from dataclasses import dataclass
from typing import Callable

import numpy as np


CONVENTIONS = ("sticky_moneyness", "sticky_strike", "legacy")
ALPHAS = (0., .25, .50, .75, 1.)


@dataclass(frozen=True)
class HeldOption:
    lots: int
    lot_size: int
    mark: float
    forward: float
    weights: np.ndarray
    strike: float
    time: float
    iv: float
    kind: str
    strikes: np.ndarray
    vols: np.ndarray
    price: Callable
    proxy: bool = False

    def shocked_value(self, moves, sticky, level, skew, days):
        forward = self.forward + self.weights @ moves
        if not np.isfinite(forward) or forward <= 0:
            raise ValueError("Non-positive shocked option future")
        strikes = self.strikes
        query = self.strike * self.forward / forward if sticky else self.strike
        shock_coordinate = np.clip(np.log(query / self.forward) / .15, -1., 1.)
        transport = 0.
        if sticky and len(strikes) >= 2:
            transport = (np.interp(query, strikes, self.vols)
                         - np.interp(self.strike, strikes, self.vols))
        iv = max(.005, self.iv + transport + level + skew * shock_coordinate)
        base = self.price(self.forward, self.strike, self.time, self.iv, self.kind)
        price = self.price(forward, self.strike, self.time + days / 365, iv, self.kind)
        return self.lots * self.lot_size * (self.mark + (price - base))


@dataclass(frozen=True)
class Portfolio:
    forwards: np.ndarray
    options: tuple[HeldOption, ...]
    collar_value: Callable

    def values(self, moves, convention, *, level=0., skew=0., rho=0., days=0):
        if convention not in CONVENTIONS:
            raise ValueError("Unknown futures sensitivity convention")
        return np.array([
            self.collar_value(moves, convention != "sticky_strike", level, skew, rho, days),
            *(o.shocked_value(moves, convention == "sticky_moneyness", level, skew, days)
              for o in self.options),
        ])

    def delta(self, convention, bump=.001):
        """Central delta of the total and its independently differenced components."""
        direct, components = [], []
        for axis in np.diag(self.forwards * bump):
            up, down = self.values(axis, convention), self.values(-axis, convention)
            width = 2 * axis.sum()
            direct.append((up.sum() - down.sum()) / width)
            components.append((up - down) / width)
        direct = np.array(direct)
        components = np.column_stack(components)
        np.testing.assert_allclose(direct, components.sum(axis=0), rtol=0., atol=3e-7)
        return direct, components


def futures_targets(baseline, net_delta, alpha, lot_size):
    """Resize the front only. Missing risk estimates use the zero-front fallback."""
    if alpha not in ALPHAS or lot_size <= 0:
        raise ValueError("Invalid overlay parameters")
    result = np.asarray(baseline, dtype=int).copy()
    if np.any(result[:, 0]):
        raise ValueError("The benchmark must have zero front lots")
    supported = np.isfinite(net_delta)
    result[supported, 0] = np.rint(-alpha * net_delta[supported] / lot_size).astype(int)
    result[-1, 0] = 0
    return result



def blended_second_targets(baseline, net_delta, alpha, lot_size):
    """Blend the old second-future book and the coherent delta target."""
    if alpha not in ALPHAS or lot_size <= 0:
        raise ValueError("Invalid overlay parameters")
    result = np.asarray(baseline, dtype=int).copy()
    if np.any(result[:, 0]):
        raise ValueError("The benchmark must have zero front lots")
    supported = np.isfinite(net_delta)
    result[supported, 1] = np.rint((1-alpha)*result[supported, 1]
                                  - alpha*net_delta[supported]/lot_size).astype(int)
    result[-1, 1] = 0
    return result
