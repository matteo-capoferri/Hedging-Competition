import numpy as np
import pandas as pd

from models.estimate_rho import estimate_rho
from models.simulate_paths import prepare_brownians
from preprocessing.build_calendar import build_calendar
from preprocessing.market_inputs import market_inputs
from preprocessing.read_fixings import read_fixings
from sensitivities.central_delta import central_delta
from pricing.make_collar_pricer import make_collar_pricer
from pricing.make_collar_pricer_mm import make_collar_pricer_mm
from pricing.price_collar import price_collar


def price_deltas_vegas(today, method, pricing_arguments, spot, smiles, bump=0.0001):
    """Return (value, delta_april, delta_may, vega_april, vega_may) per barrel.

    pricing_arguments richiede Kp, Kc, DF e contracts; gli altri parametri
    hanno i default indicati sotto. La valutazione avviene dopo il fixing
    di oggi. Strike, fixing osservati e DF restano fissi nei bump; le IV
    cambiano secondo sticky moneyness, usando lo strike residuo equivalente.
    method: "MonteCarlo" or "mm"; both use the same central-difference deltas.
    Vegas use a parallel IV increase of bump (default one basis point), one
    smile at a time, and are quoted per unit decimal volatility. Base price,
    deltas and vegas share market inputs and, for MC, the same brownians.
    """
    if method not in ("MonteCarlo", "mm"):
        raise NotImplementedError("Choose MonteCarlo or mm")
    if not np.isfinite(bump) or bump <= 0:
        raise ValueError("The volatility bump must be positive and finite")

    today = pd.Timestamp(today)
    contracts = pricing_arguments["contracts"]
    put_strike = pricing_arguments["Kp"]
    call_strike = pricing_arguments["Kc"]
    discount_factor = pricing_arguments["DF"]
    eps = pricing_arguments.get("eps", 1e-4)
    if not 0 < eps < 1:
        raise ValueError("eps must be between zero and one")

    observed, future, time_steps = build_calendar(today, contracts, pricing_arguments.get("schedule"))
    observed_prices = read_fixings(observed, spot)
    if future.empty:
        value = price_collar(
            observed_prices, np.empty((1, 0)), put_strike, call_strike, discount_factor
        )
        return value, 0.0, 0.0, 0.0, 0.0

    april, may = contracts
    uses_april = future["future_ticker"].eq(april).to_numpy()
    has_april_fixings = uses_april.any()
    has_may_fixings = (~uses_april).any()

    april_market = market_inputs(today, april, has_april_fixings, spot, smiles)
    may_market = market_inputs(today, may, has_may_fixings, spot, smiles)
    price_april, price_may = april_market[0], may_market[0]

    if "correlation" not in pricing_arguments:
        rho = estimate_rho(today, spot, contracts)
        pricing_arguments = dict(pricing_arguments, correlation=rho)

    make_pricer = make_collar_pricer_mm if method == "mm" else make_collar_pricer
    simulation = {}
    if method == "MonteCarlo":
        simulation["brownians"] = prepare_brownians(
            time_steps, pricing_arguments.get("n_paths", 100_000),
            pricing_arguments["correlation"], pricing_arguments.get("seed", 42),
            antithetic=pricing_arguments.get("antithetic", True))
    collar_value = make_pricer(
        observed_prices, uses_april, time_steps, april_market, may_market, pricing_arguments,
        **simulation,
    )

    delta_april, delta_may = 0.0, 0.0
    if has_april_fixings:
        delta_april = central_delta(lambda price: collar_value(price, price_may), price_april, eps)
    if has_may_fixings:
        delta_may = central_delta(lambda price: collar_value(price_april, price), price_may, eps)

    value = collar_value(price_april, price_may)
    vegas = [0.0, 0.0]
    for index, active in enumerate((has_april_fixings, has_may_fixings)):
        if not active:
            continue
        markets = [april_market, may_market]
        price, smile = markets[index]
        markets[index] = (price, {"K": smile["K"], "IV": np.asarray(smile["IV"]) + bump})
        shifted_pricer = make_pricer(
            observed_prices, uses_april, time_steps, markets[0], markets[1],
            pricing_arguments, **simulation,
        )
        vegas[index] = (shifted_pricer(price_april, price_may) - value) / bump
    return value, delta_april, delta_may, *vegas


