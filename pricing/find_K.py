import warnings

import numpy as np
from scipy.optimize import brentq

from pricing.issue_inputs import check_put_monotonicity


def solve_zero_cost(objective, upper, call_strike, *, smile_knots=None, max_expansions=12):
    """Solve put(K) - call(Kc) = 0. All prices are USD per barrel."""
    if not (0 < upper < np.inf and 0 <= call_strike < np.inf):
        raise ValueError(f"Invalid initial bracket [0, {upper}] or call strike {call_strike}")
    if not isinstance(max_expansions, int) or max_expansions < 0:
        raise ValueError("max_expansions must be a non-negative integer")

    def value(k):
        try:
            with np.errstate(over='raise', invalid='raise', divide='raise'):
                result = objective(k)
        except (FloatingPointError, OverflowError) as error:
            raise ValueError(f'Non-finite valuation at K={k:g}') from error
        if not np.isfinite(result):
            raise ValueError(f"Non-finite valuation at K={k:g}")
        return result

    if value(0.) > 0:
        raise ValueError("Invalid bracket: put(0) exceeds the call price")
    for attempt in range(max_expansions + 1):
        gap = value(upper)
        if gap >= 0:
            break
        if attempt == max_expansions or upper > np.finfo(float).max / 2:
            raise ValueError(f"No zero-cost bracket on [0, {upper:g}]: residual {gap:g} USD/bbl")
        upper *= 2

    if smile_knots is not None:
        check_put_monotonicity(value, upper, smile_knots)
    strike = brentq(value, 0., upper)
    residual = value(strike)
    if abs(residual) >= 1e-8:  # one cent on one million barrels
        raise ValueError(f"Zero-cost residual/continuity check failed at K={strike:g}: {residual:g} USD/bbl")
    if strike > call_strike:
        warnings.warn(f"Kput={strike:g} > Kcall={call_strike:g}. Annex A prescribes zero cost.", stacklevel=2)
    return strike


def find_K(simulate_average, Kc):
    """Monte Carlo strike, using the same paths for each candidate."""
    averages = simulate_average(Kc)
    call = np.maximum(averages - Kc, 0).mean()

    def objective(k):
        put = np.maximum(k - simulate_average(k), 0).mean() if k else 0.
        return put - call

    return solve_zero_cost(objective, Kc or averages.mean(), Kc)
