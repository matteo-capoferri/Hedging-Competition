import numpy as np


def issue_inputs(first, second, smiles, date, contracts, future, time_steps, call_strike, correlation):
    """Validate issue-day inputs before interpolating IV or searching for a strike."""
    prices = np.asarray([first, second])
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Issue futures must be finite and positive")
    if not np.isfinite(call_strike) or call_strike < 0 or not -1 <= correlation <= 1:
        raise ValueError("Invalid call strike or correlation at issue")
    steps = np.asarray(time_steps, dtype=float)
    if (steps.shape != (len(future),) or not steps.size or not np.isfinite(steps).all()
            or (steps <= 0).any() or not np.isfinite(np.cumsum(steps)).all()):
        raise ValueError("Each future fixing needs a positive finite time step")
    if len(contracts) != 2 or contracts[0] == contracts[1] or not future.future_ticker.isin(contracts).all():
        raise ValueError("Invalid fixing contract at issue")

    markets = []
    for price, ticker in zip(prices, contracts):
        smile = smiles[ticker][date]
        strikes, iv = (np.asarray(smile[key], dtype=float) for key in ("K", "IV"))
        if (strikes.ndim != 1 or not strikes.size or strikes.shape != iv.shape
                or not np.isfinite(strikes).all() or not np.isfinite(iv).all()
                or (strikes <= 0).any() or (np.diff(strikes) <= 0).any() or (iv < 0).any()):
            raise ValueError(f"Invalid smile for {ticker}: require increasing positive strikes and finite non-negative IVs")
        markets.append((price, smile))
    mask = future.future_ticker.eq(contracts[0]).to_numpy()
    return mask, steps, markets


def check_put_monotonicity(value, upper, knots):
    """Check the smile knots and intermediate strikes inside the final bracket."""
    knots = np.asarray(knots)
    edges = np.unique(np.r_[0., knots[(knots > 0) & (knots < upper)], upper])
    previous_k, previous_value = 0., value(0.)
    for left, right in zip(edges[:-1], edges[1:]):
        for k in np.linspace(left, right, 17)[1:]:
            current = value(k)
            if current < previous_value - 1e-10:
                raise ValueError(f"Non-monotone put between {previous_k:g} and {k:g}: "
                                 f"change {current - previous_value:g} USD/bbl")
            previous_k, previous_value = k, current
