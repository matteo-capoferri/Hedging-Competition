from math import isfinite

from preprocessing.options import MAX_OPTION_SPREAD, MIN_OPTION_MID


def rebalance_option(position, collar_vega, option_vega, bid, ask, settlement,
                     *, beta, barrels=1_000_000, lot_size=1_000, tolerance=0.0):
    """
    INPUT:
        position = contracts currently held in this specific option.
        collar_vega = collar vega per barrel, per unit decimal volatility.
        option_vega = option vega in the same units.
        bid, ask, settlement = current executable quotes and settlement per barrel.
        beta = 1 for the same underlying; historical IV beta for a substitute.
        barrels = collar notional in barrels.
        lot_size = barrels per option contract.
        tolerance = relative quantity band; zero preserves exact rebalancing.
    OUTPUT:
        position = actual number of contracts after trading.
        execution_pnl = execution P&L relative to settlement, in USD.

    Rebalance one futures-style option: no upfront premium is paid.
    Previous holdings earn their daily settlement P&L separately, before trading.
    """
    target = target_option(position, collar_vega, option_vega, beta=beta,
                           barrels=barrels, lot_size=lot_size, tolerance=tolerance)
    actual, cost, _ = option_order(position, target, bid, ask, settlement, lot_size)
    return actual, cost


def target_option(position, collar_vega, option_vega, *, beta, barrels, lot_size, tolerance):
    if not 0 <= tolerance < 1:
        raise ValueError("Tolerance must be in [0, 1)")
    if not isfinite(collar_vega) or not isfinite(beta):
        raise ValueError("Collar vega and IV beta must be finite")
    exposure = barrels * collar_vega * beta
    target = 0
    if exposure != 0:
        if not isfinite(option_vega) or option_vega <= 0:
            raise ValueError("A positive option vega is required to hedge the exposure")
        target = round(-exposure / (lot_size * option_vega))

    # Mantieni la posizione dentro la banda; fuori, raggiungi il bordo vicino.
    # Un target nullo ha banda nulla: la chiusura rimane completa.
    band = int(tolerance * abs(target))
    return min(max(position, target - band), target + band)


def valid_option_side(price):
    return isfinite(price) and price >= 0


def option_order(position, target, bid, ask, settlement, lot_size):
    """Apply executable quotes; a failed flip can still close existing risk."""
    if target == position:
        return position, 0., None
    bid_ok, ask_ok = valid_option_side(bid), valid_option_side(ask)
    if bid_ok and ask_ok and ask < bid:
        return position, 0., "crossed_quote"
    if not (ask_ok if target > position else bid_ok):
        return position, 0., "missing_quote"
    if not valid_option_side(settlement):
        return position, 0., "missing_mark"

    mid = (bid + ask) / 2
    reason = None
    if position * target < 0 or abs(target) > abs(position):
        if not (bid_ok and ask_ok):
            reason = "missing_quote"
        elif ask - bid > MAX_OPTION_SPREAD * mid:
            reason = "wide_spread"
        elif mid < MIN_OPTION_MID:
            reason = "low_premium"
    if reason:
        if position * target >= 0:
            return position, 0., reason
        target = 0

    # Ignore an unusable opposite side when reducing. The traded side is real.
    bid = bid if bid_ok else float("nan")
    ask = ask if ask_ok else float("nan")
    actual, cost = rebalance_future(position, target, bid, ask, settlement, lot_size)
    return actual, cost, reason


def rebalance_future(position, target, bid, ask, settlement, lot_size=1_000):
    """Restituisce posizione effettiva e P&L di esecuzione al settlement, in USD."""
    trade = target - position
    if trade == 0:
        return position, 0.0

    execution_price = ask if trade > 0 else bid
    if not isfinite(execution_price) or not isfinite(settlement):
        return position, 0.0
    if isfinite(bid) and isfinite(ask) and ask < bid:
        return position, 0.0

    execution_pnl = trade * lot_size * (settlement - execution_price)
    return target, execution_pnl


def target_futures(delta_per_barrel, barrels=1_000_000, lot_size=1_000):
    """Posizione in contratti futures che compensa il delta del collar."""
    exposure = barrels * delta_per_barrel
    return round(-exposure / lot_size)


