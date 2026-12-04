import unittest

import numpy as np
import pandas as pd

from backtest.run_backtest_leg_hedging import run_backtest_leg_hedging
from models.black76 import black_76
from models.extract_smile import extract_smile
from preprocessing.market_inputs import SmilePolicy, SmileResolver, UnsupportedSmile, market_inputs


def quote(day, contract, expiry, strike, iv, *, future=100., kind="Call", published=True):
    days = (expiry - day).days
    mid = black_76(future, strike, days / 365, iv, kind)
    return dict(date=day, option_ticker=f"{contract}-{kind}-{strike}-{expiry:%Y%m%d}",
                actual_underlying_ticker=contract, expiration=expiry, strike=strike,
                time_to_expiry_days=days, underlying_settlement=future, option_type=kind,
                settlement_price=mid if published else np.nan, option_bid=mid * .99, option_ask=mid * 1.01)


class SmileFallbackTests(unittest.TestCase):
    def setUp(self):
        self.days = pd.bdate_range("2020-01-03", periods=35)
        self.expiry = pd.Timestamp("2020-06-01")
        self.spot = pd.DataFrame(dict(settlement=100., bid=100., ask=100.),
                                 index=pd.MultiIndex.from_product([self.days, ("A", "B")]))
        self.first = self.days[0]
        self.shape = self.smile(.30)
        self.smiles = {"A": {self.first: self.shape}}

    def smile(self, atm, expiry=None):
        return {"K": [96., 100., 104.], "IV": [atm + .02, atm, atm - .02],
                "expiration": self.expiry if expiry is None else expiry}

    def resolver(self, cap=3, adjusted=10, *, proxy=False, quotes=None, smiles=None):
        return SmileResolver(self.spot, smiles if smiles is not None else self.smiles,
                             sessions=self.days, contracts=("A", "B"), quotes=quotes,
                             policy=SmilePolicy(cap, adjusted, proxy))

    def test_consecutive_gaps_age_in_sessions_and_sticky_moneyness(self):
        # Friday source, Monday/Tuesday gaps, Wednesday recovery.
        self.spot.at[(self.days[1], "A"), "settlement"] = 110.
        self.spot.at[(self.days[2], "A"), "settlement"] = 90.
        self.smiles["A"][self.days[3]] = self.smile(.55)
        resolver = self.resolver()
        for age, future in [(1, 110.), (2, 90.)]:
            result = resolver.resolve(self.days[age], "A", True)
            self.assertEqual((result.source, result.source_date, result.age_sessions),
                             ("carried", self.first, age))
            np.testing.assert_allclose(result.smile["K"] / future, np.array(self.shape["K"]) / 100.)
            np.testing.assert_array_equal(result.smile["IV"], self.shape["IV"])
        self.assertEqual(resolver.resolve(self.days[3], "A", True).source, "current")

    def test_limits_1_3_5_are_inclusive_and_do_not_reuse_carried_shapes(self):
        for cap in (1, 3, 5):
            with self.subTest(cap=cap):
                resolver = self.resolver(cap, cap)
                self.assertEqual(resolver.resolve(self.days[cap], "A", True).source, "carried")
                stale = resolver.resolve(self.days[cap + 1], "A", True)
                self.assertEqual((stale.source, stale.quality, stale.age_sessions),
                                 ("degraded", "shape_too_stale", cap + 1))
                with self.assertRaises(UnsupportedSmile):
                    market_inputs(self.days[cap + 1], "A", True, self.spot, self.smiles, resolver=resolver)
                self.assertEqual(resolver.resolve(self.days[cap + 1], "A", False).source, "inactive")

    def test_atm_adjustment_uses_current_mid_and_preserves_shape_and_priority(self):
        day = self.days[2]
        self.spot.at[(day, "A"), "settlement"] = 110.
        tape = pd.DataFrame([quote(day, "A", self.expiry, strike, vol, published=False, future=110.)
                             for strike, vol in [(108., .39), (110., .40), (112., .41)]])
        for rows, location in [(tape, "observed"), (tape.loc[tape.strike != 110.], "interpolated")]:
            result = self.resolver(1, quotes=rows).resolve(day, "A", True)
            self.assertEqual((result.source, result.atm_location), ("atm_updated", location))
            self.assertAlmostEqual(result.atm_shift, .10)
            np.testing.assert_allclose(result.smile["IV"], np.array(self.shape["IV"]) + .10)
            np.testing.assert_allclose(result.smile["K"] / 110., np.array(self.shape["K"]) / 100.)
        self.assertEqual(self.resolver(2, quotes=tape).resolve(day, "A", True).source, "carried")
        self.assertEqual(self.resolver(1, quotes=tape.loc[tape.strike > 110.]).resolve(day, "A", True).source,
                         "degraded")
        self.smiles["A"][day] = self.smile(.33)
        self.assertEqual(self.resolver(1, quotes=tape).resolve(day, "A", True).source, "current")

    def test_rejects_mismatched_maturity_bad_iv_and_bad_future(self):
        day = self.days[2]
        wrong_expiry = self.expiry + pd.Timedelta(days=30)
        tape = pd.DataFrame([quote(day, "A", wrong_expiry, 100., .4)])
        self.assertEqual(self.resolver(quotes=tape).resolve(day, "A", True).quality, "no_compatible_live_smile")
        self.smiles["A"] = {self.first: self.smile(.30, day)}
        self.assertEqual(self.resolver().resolve(day, "A", True).quality, "no_compatible_live_smile")
        self.smiles["A"] = {self.first: self.shape, day: {"K": [100.], "IV": [np.inf]}}
        self.assertEqual(self.resolver().resolve(day, "A", True).source, "carried")
        self.spot.at[(day, "A"), "settlement"] = 0.
        self.assertEqual(self.resolver().resolve(day, "A", True).quality, "invalid_future")

    def test_atm_can_use_the_source_tape_and_rejects_a_wide_strike_bracket(self):
        day = self.days[2]
        self.smiles["A"][self.first] = {"K": [105., 110.], "IV": [.30, .27],
                                       "expiration": self.expiry}
        old = quote(self.first, "A", self.expiry, 100., .31, published=False)
        current = quote(day, "A", self.expiry, 100., .37, published=False)
        result = self.resolver(1, quotes=pd.DataFrame([old, current])).resolve(day, "A", True)
        self.assertEqual(result.source, "atm_updated")
        self.assertAlmostEqual(result.atm_shift, .06)
        wide = [quote(day, "A", self.expiry, strike, .37, published=False) for strike in (90., 110.)]
        result = self.resolver(1, quotes=pd.DataFrame([old, *wide])).resolve(day, "A", True)
        self.assertEqual((result.source, result.quality), ("degraded", "missing_reliable_atm"))

    def test_rejects_parallel_shift_that_produces_a_nonpositive_iv(self):
        day = self.days[2]
        self.smiles["A"][self.first] = {"K": [96., 100., 104.], "IV": [.32, .30, .05],
                                       "expiration": self.expiry}
        tape = pd.DataFrame([quote(day, "A", self.expiry, 100., .10)])
        self.assertEqual(self.resolver(1, quotes=tape).resolve(day, "A", True).quality, "invalid_atm_shift")

    def test_current_smile_does_not_mix_expiries(self):
        day = self.days[2]
        rows = [quote(day, "A", expiry, strike, vol) for strike in (96., 100., 104.)
                for expiry, vol in [(self.expiry, .30), (self.expiry + pd.Timedelta(days=30), .45)]]
        history = extract_smile(pd.DataFrame(rows), include_expiries=True)
        result = self.resolver(smiles=history).resolve(day, "A", True)
        self.assertEqual((result.source, result.expiration), ("current", self.expiry))
        np.testing.assert_allclose(result.smile["IV"], [.30] * 3)
        np.testing.assert_allclose(history["A"][day]["IV"], [.375] * 3)

    def test_proxy_insufficient_history_degrades(self):
        today = self.days[3]
        self.smiles["B"] = {day: self.smile(.32 + i * .01) for i, day in enumerate(self.days[:4])}
        result = self.resolver(1, proxy=True).resolve(today, "A", True)
        self.assertEqual((result.source, result.quality, result.proxy_obs),
                         ("degraded", "insufficient_proxy_support", 0))

    def test_proxy_is_anchored_and_has_no_lookahead(self):
        last_observed, today = self.days[26], self.days[29]
        proxy_expiry = self.expiry + pd.Timedelta(days=30)
        proxy_levels = .30 + np.arange(len(self.days)) * .001 + np.sin(np.arange(len(self.days))) * .007
        self.smiles = {
            "A": {d: self.smile(.15 + 1.5 * iv) for d, iv in zip(self.days[:27], proxy_levels)},
            "B": {d: self.smile(iv, proxy_expiry) for d, iv in zip(self.days, proxy_levels)},
        }
        result = self.resolver(1, proxy=True).resolve(today, "A", True)
        self.assertEqual((result.source, result.source_date, result.age_sessions, result.proxy_obs),
                         ("proxy_updated", last_observed, 3, 26))
        self.assertAlmostEqual(result.proxy_beta, 1.5)
        self.assertAlmostEqual(result.proxy_r2, 1.)
        self.assertAlmostEqual(result.atm_shift, 1.5 * (proxy_levels[29] - proxy_levels[26]))
        for day in self.days[self.days > today]:
            self.smiles["A"][day] = self.smile(2.)
            self.smiles["B"][day] = self.smile(3., proxy_expiry)
            self.spot.loc[(day, slice(None)), "settlement"] = 999.
        future_tape = pd.DataFrame([quote(self.days[30], "A", self.expiry, 100., 1.)])
        mutated = self.resolver(1, proxy=True, quotes=future_tape).resolve(today, "A", True)
        self.assertEqual((result.source, result.proxy_obs, result.atm_shift),
                         (mutated.source, mutated.proxy_obs, mutated.atm_shift))
        np.testing.assert_array_equal(result.smile["IV"], mutated.smile["IV"])


class DegradedBacktestTests(unittest.TestCase):
    def test_existing_positions_hold_and_mark_to_market_through_gaps_then_resume(self):
        dates = pd.bdate_range("2020-01-06", periods=5)
        contracts = ("A", "B")
        spot = pd.DataFrame(dict(settlement=60., bid=60., ask=60.),
                            index=pd.MultiIndex.from_product([dates, contracts]))
        expiry = pd.Timestamp("2020-04-01")
        tape = pd.DataFrame([quote(day, "A", expiry, 60., .25 + .02*i, future=60., kind="Put")
                             for i, day in enumerate(dates)])
        smiles = {"A": {day: {"K": [55., 60., 65.], "IV": [.30, .28, .26], "expiration": expiry}
                        for day in dates[[0, 3]]}}
        schedule = pd.DataFrame({"date": dates[-1:], "future_ticker": "A"})
        args = dict(contracts=contracts, Kp=60., Kc=75., DF=1., schedule=schedule)
        result = run_backtest_leg_hedging(dates, args, spot, smiles, tape, payment_date=dates[-1],
                                          barrels=10_000, lot_size=1_000,
                                          smile_policy=SmilePolicy(0, 0), market_quotes=tape)
        self.assertEqual(result.collar_valuation_unsupported.tolist(), [False, True, True, False, False])
        self.assertEqual(result.hedged_pnl.isna().tolist(), [False, True, True, True, False])
        self.assertEqual(result.futures_rebalance_blocked.tolist(), [False, True, True, False, False])
        self.assertNotEqual(result.held_put_quantity.iloc[0], 0)
        self.assertNotEqual(result.position_april.iloc[0], 0)
        self.assertEqual(result.held_put_quantity.iloc[:3].nunique(), 1)
        self.assertEqual(result.position_april.iloc[:3].nunique(), 1)
        self.assertEqual(result.put_status.iloc[1:3].tolist(), ["degraded_hold"] * 2)
        self.assertEqual(result.held_put_mark_source.iloc[:3].tolist(), ["settlement"] * 3)
        expected = 1_000 * result.held_put_quantity.iloc[0] * tape.settlement_price.diff().iloc[1:3]
        np.testing.assert_allclose(result.options_pnl.iloc[1:3], expected)
        self.assertLess(result.accounting_error.abs().max(), 1e-6)
        self.assertEqual(result.held_put_quantity.iloc[-1], 0)
        self.assertEqual(result.position_april.iloc[-1], 0)

