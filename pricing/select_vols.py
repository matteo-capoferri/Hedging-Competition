import numpy as np
from scipy.interpolate import PchipInterpolator


def _smile_vol(strike, smile):
    """Shape-preserving cubic interpolation with flat endpoint extension."""
    strikes = np.asarray(smile["K"], dtype=float)
    vols = np.asarray(smile["IV"], dtype=float)
    if (strikes.ndim != 1 or vols.ndim != 1 or strikes.size == 0
            or strikes.shape != vols.shape
            or not np.all(np.isfinite(strikes)) or not np.all(np.isfinite(vols))
            or np.any(np.diff(strikes) <= 0) or np.any(vols < 0)):
        raise ValueError("Smile requires increasing finite strikes and matching non-negative finite IVs")
    # Inactive contracts and single-node smiles have constant volatility.
    if strikes.size == 1:
        return float(vols[0])
    bounded_strike = np.clip(strike, strikes[0], strikes[-1])
    return float(PchipInterpolator(strikes, vols, extrapolate=False)(bounded_strike))


def select_vols(strike, price_april, price_may, forward_avg,
                smile_april, smile_may):
    """Return April and May IVs at the basket option's relative strike.

    At issue, forward_avg is the expected fixing average and strike is Kp
    or Kc. During averaging use the residual average's forward and effective
    strike (N * K - observed_sum) / n_remaining, when positive.

    Each smile contains increasing strikes in 'K' and volatilities in 'IV',
    as returned by extract_smile. IV is interpolated with a shape-preserving
    PCHIP cubic spline; outside its strike range the nearest endpoint IV is
    used. This interpolation does not impose no-arbitrage constraints.

    For sticky moneyness, price_april and price_may are the UNBUMPED smile
    reference futures, while forward_avg is recalculated after each bump.
    Thus interpolation is equivalent to using fixed K / F_reference nodes.
    A non-positive effective strike gives a zero put / linear call under
    positive futures and should be handled directly by the caller.
    """
    if not np.isfinite(strike) or strike < 0:
        raise ValueError("strike must be finite and non-negative")
    prices = np.asarray([price_april, price_may, forward_avg], dtype=float)
    if not np.all(np.isfinite(prices)) or np.any(prices <= 0):
        raise ValueError("Futures prices and forward_avg must be finite and positive")

    relative_strike = strike / forward_avg
    vol_april = _smile_vol(price_april * relative_strike, smile_april)
    vol_may = _smile_vol(price_may * relative_strike, smile_may)
    return float(vol_april), float(vol_may)
