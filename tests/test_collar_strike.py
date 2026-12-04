import unittest

import numpy as np
import pandas as pd

from pricing.calculate_collar_strike import calculate_collar_strike
from pricing.calculate_collar_strike_mm import calculate_collar_strike_mm
from pricing.find_K import solve_zero_cost
from pricing.make_collar_pricer_mm import make_collar_pricer_mm


class CollarStrikeTests(unittest.TestCase):
    def setUp(self):
        self.date = pd.Timestamp("2020-01-06")
        self.contracts = ("A", "B")
        self.calendar = pd.DataFrame({"future_ticker": self.contracts})
        self.steps = np.array([.5, .5])
        self.smile = {"K": [40., 100., 160.], "IV": [.2, .2, .2]}
        self.smiles = {c: {self.date: self.smile} for c in self.contracts}

    def inputs(self, call):
        return (100., 100., self.smiles, self.date, self.contracts, self.calendar, self.steps, call)

    def verify_price(self, put, call):
        market = (100., self.smile)
        collar = make_collar_pricer_mm([], np.array([True, False]), self.steps, market, market,
                                       dict(Kp=put, Kc=call, DF=1., correlation=.8))
        self.assertLess(abs(1_000_000 * collar(100., 100.)), .01)

    def test_otm_and_atm(self):
        put = calculate_collar_strike_mm(*self.inputs(125.))
        self.assertLess(put, 100.)
        self.verify_price(put, 125.)
        atm = calculate_collar_strike_mm(*self.inputs(100.))
        self.assertAlmostEqual(atm, 100.)
        self.verify_price(atm, 100.)

    def test_itm_requires_expansion_and_warns(self):
        with self.assertRaisesRegex(ValueError, "No zero-cost bracket"):
            calculate_collar_strike_mm(*self.inputs(70.), max_expansions=0)
        with self.assertWarnsRegex(UserWarning, "Kput=.* > Kcall"):
            put = calculate_collar_strike_mm(*self.inputs(70.))
        self.assertGreater(put, 100.)
        self.verify_price(put, 70.)

    def test_zero_volatility(self):
        self.smile["IV"] = [0.] * 3
        self.assertEqual(calculate_collar_strike_mm(*self.inputs(120.)), 0.)
        for solver, kwargs in [(calculate_collar_strike_mm, {}),
                               (calculate_collar_strike, {"n_paths": 128})]:
            with self.assertWarnsRegex(UserWarning, "Kput="):
                put = solver(*self.inputs(70.), **kwargs)
            self.assertAlmostEqual(put, 130.)
            self.verify_price(put, 70.)

    def test_invalid_bracket_discontinuity_and_nonfinite_evaluation(self):
        for upper in [0., -1., np.nan, np.inf]:
            with self.subTest(upper=upper), self.assertRaisesRegex(ValueError, "Invalid initial bracket"):
                solve_zero_cost(lambda k: k - 1, upper, 78.)
        with self.assertRaisesRegex(ValueError, "continuity"):
            solve_zero_cost(lambda k: -1. if k < .5 else 1., 1., 78.)
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            solve_zero_cost(lambda k: np.nan if k == .5 else k-.5, 1., 78.)

    def test_nonfinite_inputs_and_duplicate_smile_knots(self):
        for i in [0, 1, 6, 7, 8]:
            args = list(self.inputs(78.)) + [.8]
            args[i] = [np.nan, .5] if i == 6 else np.inf
            with self.subTest(index=i), self.assertRaises(ValueError):
                calculate_collar_strike_mm(*args)
        for key, values in [("IV", [.2, np.nan, .3]), ("K", [40., 40., 70.])]:
            original = self.smile[key]
            self.smile[key] = values
            with self.assertRaisesRegex(ValueError, "Invalid smile"):
                calculate_collar_strike_mm(*self.inputs(78.))
            self.smile[key] = original

    def test_nonmonotone_smile_is_reported(self):
        self.smile.update(K=[40., 80., 80.001, 150.], IV=[.2, 1., .01, .01])
        with self.assertRaisesRegex(ValueError, "Non-monotone put"):
            calculate_collar_strike_mm(*self.inputs(120.))
