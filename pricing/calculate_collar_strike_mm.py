import numpy as np

from pricing.find_K import solve_zero_cost
from pricing.issue_inputs import issue_inputs
from pricing.make_collar_pricer_mm import make_collar_pricer_mm


def calculate_collar_strike_mm(price_april, price_may, smiles, issue_date, contracts, future,
                              time_steps, call_strike, correlation=0.8, *, max_expansions=12):
    mask, steps, markets = issue_inputs(price_april, price_may, smiles, issue_date, contracts,
                                        future, time_steps, call_strike, correlation)
    forward = np.where(mask, price_april, price_may).mean()
    knots = np.concatenate([np.asarray(smile["K"]) / price * forward for price, smile in markets])

    def objective(k):
        settings = dict(Kp=k, Kc=call_strike, DF=1., correlation=correlation)
        collar = make_collar_pricer_mm([], mask, steps, *markets, settings)
        return collar(price_april, price_may)

    return solve_zero_cost(objective, forward, call_strike,
                           smile_knots=knots, max_expansions=max_expansions)
