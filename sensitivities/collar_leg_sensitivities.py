import numpy as np

from backtest.backtesting import evaluate_collar
from preprocessing.build_calendar import build_calendar
from preprocessing.read_fixings import read_fixings


def collar_leg_sensitivities(today, arguments, spot, smiles):
    """
    INPUT:
        today = valuation date after today's fixing.
        arguments = Kp, Kc, contracts, DF and pricing settings.
        spot, smiles = futures prices and daily smiles.
    OUTPUT:
        legs = put/call value, deltas, vegas and equivalent strikes on both futures.
            strike refers to the first future; strike_may to the second.
            Values are per barrel; sensitivities are ordered April, May.
            Signs include the collar position: long put, SHORT call.

    Use arguments['method'] (default 'mm'). A zero-strike put has zero value, so Kp=0 isolates
    the short call; subtracting it from the collar gives the long put.
    """
    method = arguments.get("method", "mm")
    net = evaluate_collar(today, method, arguments, spot, smiles)
    call = evaluate_collar(today, method, dict(arguments, Kp=0.0), spot, smiles)
    legs = {
        "put": dict(value=net[0]-call[0], deltas=np.subtract(net[1], call[1]),
                    vegas=np.subtract(net[2], call[2]), strike=None, strike_may=None),
        "call": dict(value=call[0], deltas=np.array(call[1]), vegas=np.array(call[2]),
                     strike=None, strike_may=None),
    }
    observed, future, _ = build_calendar(today, arguments["contracts"], arguments.get("schedule"))
    if future.empty:
        return legs
    observed_sum = read_fixings(observed, spot).sum()
    remaining_forward = np.mean([spot.at[(today, ticker), "settlement"]
                                 for ticker in future["future_ticker"]])
    for name, key in (("put", "Kp"), ("call", "Kc")):
        residual_strike = ((len(observed)+len(future))*arguments[key]-observed_sum)/len(future)
        if residual_strike > 0:
            for contract, field in zip(arguments["contracts"], ("strike", "strike_may")):
                if future["future_ticker"].eq(contract).any():
                    legs[name][field] = spot.at[(today, contract), "settlement"]*residual_strike/remaining_forward
    return legs
