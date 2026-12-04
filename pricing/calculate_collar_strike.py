import numpy as np

from models.simulate_paths import simulate_paths
from pricing.find_K import find_K
from pricing.issue_inputs import issue_inputs
from pricing.select_vols import select_vols

def calculate_collar_strike(price_april, price_may, smiles, date, contracts, future, time_steps, call_strike,
                            n_paths=100_000, correlation=0.8, seed=42):
    """
    INPUT:
        price_april = April futures settlement on the valuation date.
        price_may = May futures settlement on the valuation date.
        smiles = dictionary organized as smiles[contract][date], with K and IV lists.
        date = market date used for initial futures prices and smiles.
        contracts = April and May futures tickers, in this order.
        time_steps = simulation intervals in years, starting from date.
                     The calendar assigns each fixing to its contract.
        call_strike = fixed strike of the collar call.
        n_paths = number of simulated paths; default is 100000.
        correlation = correlation between futures shocks; default is 0.8.
        seed = random seed for repeatable results; default is 42.

    OUTPUT:
        collar_strike = put strike that matches the simulated call value.

    Select daily market inputs, simulate both futures, and calculate the put strike.
    """

    uses_april, time_steps, markets = issue_inputs(
        price_april, price_may, smiles, date, contracts, future, time_steps, call_strike, correlation)
    (_, smile_april), (_, smile_may) = markets
    forward_avg = np.where(uses_april, price_april, price_may).mean()
    rng = np.random.default_rng(seed)
    shocks = rng.standard_normal((n_paths, len(time_steps), 2))

    def simulate_average(basket_strike):
        vol_april, vol_may = select_vols(
            basket_strike, price_april, price_may, forward_avg,
            smile_april, smile_may,
        )

        paths_april, paths_may = simulate_paths(
            price_april,
            price_may,
            vol_april,
            vol_may,
            time_steps=time_steps,
            n_paths=n_paths,
            correlation=correlation,
            shocks=shocks,
        )

        return np.where(uses_april, paths_april, paths_may).mean(axis=1)

    return find_K(simulate_average, call_strike)
