"""Training attribution for the pinned futures-only experiment."""
from dataclasses import replace

import numpy as np

from .archive import black_76


FACTORS = ("issuance", "time", "fixings", "curve_level", "calendar_spread", "option_future_basis",
           "collar_iv_level", "collar_iv_shape", "option_iv", "correlation", "discount",
           "mark_basis_observed", "mark_basis_model", "options_execution")


def collar_steps(previous, current):
    clock = replace(previous, today=current.today)
    fixed = replace(clock, observed=current.observed, fixing_dates=current.fixing_dates, mask=current.mask)
    difference = current.forwards - previous.forwards
    parallel = np.full(2, difference.mean())
    moved = replace(fixed, forwards=current.forwards)
    level_curves = []
    for (old_f, old), (new_f, new) in zip(previous.curves, current.curves):
        old_iv = np.interp(old_f, old["K"], old["IV"])
        new_iv = np.interp(new_f, new["K"], new["IV"])
        if old_iv > 0 and new_iv > 0:
            level_curves.append((old_f, {"K": old["K"], "IV": np.asarray(old["IV"]) * new_iv / old_iv}))
        else:
            level_curves.append((old_f, old))
    leveled = replace(moved, curves=tuple(level_curves))
    shaped = replace(leveled, curves=current.curves)
    correlated = replace(shaped, settings=dict(shaped.settings, correlation=current.settings["correlation"]))
    zero = np.zeros(2)
    values = [previous.value(zero), clock.value(zero), fixed.value(zero),
              fixed.value(parallel), moved.value(zero), leveled.value(zero), shaped.value(zero),
              correlated.value(zero), current.value(zero)]
    return dict(zip(("time", "fixings", "curve_level", "calendar_spread", "collar_iv_level",
                     "collar_iv_shape", "correlation", "discount"), np.diff(values)))


def allocate(market, previous, current, previous_book, options_execution, collar_pnl, options_pnl):
    result = dict.fromkeys(FACTORS, 0.)
    result["options_execution"] = options_execution
    if previous is None:
        result["issuance"] = collar_pnl
        return result
    changes = collar_steps(previous, current)
    np.testing.assert_allclose(sum(changes.values()), collar_pnl, rtol=0., atol=1e-6)
    result.update(changes)
    df = current.forwards - previous.forwards
    level = np.full(2, df.mean())
    realized = 0.
    for ticker, option in previous_book:
        mark, _, forward, time, iv = market.mark(current.today, ticker)
        old_model = black_76(option.forward, option.strike, option.time, option.iv, option.kind)
        p = lambda f, t, v: black_76(f, option.strike, t, v, option.kind)
        rolled = p(option.forward, time, option.iv)
        moved_level = p(option.forward + option.weights @ level, time, option.iv)
        moved_both = p(option.forward + option.weights @ df, time, option.iv)
        moved_proxy = p(forward, time, option.iv)
        current_model = p(forward, time, iv)
        booked_change = float(mark.settlement_price) - option.mark
        amount = option.lots * option.lot_size
        realized += amount * booked_change
        result["time"] += amount * (rolled - old_model)
        result["curve_level"] += amount * (moved_level - rolled)
        result["calendar_spread"] += amount * (moved_both - moved_level)
        result["option_future_basis"] += amount * (moved_proxy - moved_both)
        result["option_iv"] += amount * (current_model - moved_proxy)
        key = "mark_basis_observed" if mark.mark_source == "settlement" else "mark_basis_model"
        result[key] += amount * (booked_change - (current_model - old_model))
    np.testing.assert_allclose(realized, options_pnl, rtol=0., atol=1e-6)
    return result

