import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from config import TRAIN
from backtest.operational import run_pchip
from preprocessing.build_calendar import fixing_schedule
from sensitivities.collar_leg_sensitivities import collar_leg_sensitivities, price_deltas_vegas


class CollarLegTests(unittest.TestCase):
    def test_four_hedges_even_when_second_future_net_vega_is_zero(self):
        dates = pd.date_range("2021-01-04", periods=2)
        spot = pd.DataFrame(dict(settlement=60., bid=60., ask=60.),
                            index=pd.MultiIndex.from_product([dates, ("A", "B")]))
        quotes = pd.DataFrame([
            dict(date=day, option_ticker=contract + kind, actual_underlying_ticker=contract,
                 expiration=pd.Timestamp("2021-04-01"), strike=strike, option_type=kind,
                 time_to_expiry_days=87 - i, underlying_settlement=60.,
                 settlement_price=4. + i, option_bid=3.9 + i, option_ask=4.1 + i)
            for i, day in enumerate(dates) for contract in ("A", "B")
            for kind, strike in (("Put", 50.), ("Call", 70.))])
        quotes.loc[quotes.date.eq(dates[1]) & quotes.option_ticker.eq("BPut"), "option_ask"] = np.nan
        first = dict(put=dict(value=0., deltas=np.zeros(2), vegas=np.array([2., 3.]),
                              strike=50., strike_may=50.),
                     call=dict(value=0., deltas=np.zeros(2), vegas=np.array([-1., -3.]),
                               strike=70., strike_may=70.))
        second = {name: leg.copy() for name, leg in first.items()}
        second["put"]["strike_may"] = None  # The close is blocked by the missing ask.
        module = "backtest.operational"
        with (patch(f"{module}.collar_leg_sensitivities", side_effect=[first, second]),
              patch(f"{module}.evaluate_option",
                    side_effect=lambda day, q, spot, quotes: (-.5 if q.option_type == "Put" else .5, 10.))):
            result = run_pchip(dates, dict(contracts=("A", "B")), spot, {}, quotes, liquidate=False)
        for name, expected in (("put", -200), ("call", 100), ("may_put", -300), ("may_call", 300)):
            self.assertEqual(result[f"held_{name}_quantity"].tolist(), [expected, expected])
        self.assertEqual(result.may_put_status.iloc[1], "missing_closing_quote")
        self.assertEqual(result.second.tolist(), [-300, -300])
        self.assertEqual(result.front.tolist(), [0, 0])
        self.assertEqual(result.options_pnl.tolist(), [0., -100000.])
        self.assertLess(result.accounting_error.abs().max(), 1e-6)

    def test_signed_legs_sum_to_the_collar(self):
        day = pd.Timestamp("2021-01-15")
        spot = pd.DataFrame({"settlement": [60., 64.]},
                            index=pd.MultiIndex.from_product([[day], TRAIN.contracts]))
        smiles = {c: {day: {"K": [20., 100.], "IV": [.3, .3]}} for c in TRAIN.contracts}
        args = dict(Kp=50., Kc=78., contracts=TRAIN.contracts, schedule=fixing_schedule(TRAIN),
                    DF=.99, correlation=.8)
        legs = collar_leg_sensitivities(day, args, spot, smiles)
        value, delta_front, delta_second, vega_front, vega_second = price_deltas_vegas(day, args, spot, smiles)
        self.assertGreater(legs["put"]["value"], 0)
        self.assertLess(legs["call"]["value"], 0)
        self.assertGreater(legs["put"]["vegas"][0], 0)
        self.assertLess(legs["call"]["vegas"][0], 0)
        self.assertAlmostEqual(sum(leg["value"] for leg in legs.values()), value)
        np.testing.assert_allclose(legs["put"]["deltas"] + legs["call"]["deltas"], [delta_front, delta_second])
        np.testing.assert_allclose(legs["put"]["vegas"] + legs["call"]["vegas"], [vega_front, vega_second])
        expected_forward = (19 * 60 + 64) / 20
        self.assertAlmostEqual(legs["put"]["strike"], 60 * 50 / expected_forward)
        self.assertAlmostEqual(legs["put"]["strike_may"], 64 * 50 / expected_forward)
