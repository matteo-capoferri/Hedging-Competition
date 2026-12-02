import numpy as np


def prepare_brownians(time_steps, n_paths=100_000, correlation=0.8,
                      seed=42, shocks=None, antithetic=True):
    """Return (times, W_april, W_may), reusable across strikes and price/IV bumps.

    n_paths is the total count, including antithetic paths. For odd counts,
    one draw is unpaired. Explicit independent shocks are used unchanged.
    Rebuild when the time grid or correlation changes.
    """
    steps = np.asarray(time_steps, dtype=float)
    if steps.ndim != 1 or not np.isfinite(steps).all() or np.any(steps < 0):
        raise ValueError("time_steps must be finite non-negative intervals")
    if not -1 <= correlation <= 1:
        raise ValueError("Correlation must be between -1 and 1")
    if not isinstance(n_paths, (int, np.integer)) or n_paths <= 0:
        raise ValueError("n_paths must be a positive integer")
    if shocks is None:
        rng = np.random.default_rng(seed)
        count = (n_paths + 1) // 2 if antithetic else n_paths
        shocks = rng.standard_normal((count, len(steps), 2))
        if antithetic:
            shocks = np.concatenate((shocks, -shocks[:n_paths // 2]), axis=0)
    else:
        shocks = np.asarray(shocks, dtype=float)
        if shocks.shape != (n_paths, len(steps), 2) or not np.isfinite(shocks).all():
            raise ValueError("shocks must have finite shape (n_paths, len(time_steps), 2)")
    root_steps = np.sqrt(steps)
    april = np.cumsum(root_steps * shocks[:, :, 0], axis=1)
    may = np.cumsum(root_steps * (
        correlation * shocks[:, :, 0]
        + np.sqrt(1 - correlation**2) * shocks[:, :, 1]), axis=1)
    return np.cumsum(steps), april, may


def simulate_paths(initial_price_apr21, initial_price_may21,
                   volatility_apr21, volatility_may21, time_steps,
                   n_paths=100_000, correlation=0.8, seed=42, shocks=None,
                   *, antithetic=True, brownians=None):
    """
    INPUT:
        initial_price_apr21 = April futures price at the start of the simulation.
        initial_price_may21 = May futures price at the start of the simulation.
        volatility_apr21 = annualized April volatility, as a decimal.
        volatility_may21 = annualized May volatility, as a decimal.
        time_steps = array of time intervals between dates, in years.
        n_paths = number of simulated paths for each contract; default is 100000.
        correlation = correlation between the two random shocks; default is 0.8.
        seed = random generator seed for repeatable results; default is 42.
        shocks = optional independent normal draws of shape (n_paths, len(time_steps), 2).
                 When supplied, these replace random generation.
        antithetic = pair generated shocks with their negatives (default True).
        brownians = optional output of prepare_brownians for this grid/correlation.
                    When supplied, bypasses generation and cumulative sums.

    OUTPUT:
        paths_apr21 = matrix of simulated April futures prices.
        paths_may21 = matrix of simulated May futures prices.
        Rows represent paths; columns represent future fixing dates.
        The initial prices are not included as a separate column.

    Simulate two futures price processes with constant volatilities and correlated shocks.
    """
    if brownians is not None and shocks is not None:
        raise ValueError("Provide either shocks or brownians, not both")
    if brownians is None:
        brownians = prepare_brownians(time_steps, n_paths, correlation, seed, shocks, antithetic)
    times, april, may = brownians
    log_returns_apr21 = -0.5 * volatility_apr21**2 * times + volatility_apr21 * april
    log_returns_may21 = -0.5 * volatility_may21**2 * times + volatility_may21 * may
    paths_apr21 = initial_price_apr21 * np.exp(log_returns_apr21)
    paths_may21 = initial_price_may21 * np.exp(log_returns_may21)
    return paths_apr21, paths_may21
