import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from backtest.pnl_attribution import (COMPONENTS, PREFIX, CollarState, OptionState, Smile,
                                     collar_steps, finite_future_risk, option_steps)
from backtest.run_backtest_leg_hedging import run_backtest_leg_hedging
from preprocessing.market_inputs import SmilePolicy
from reporting.backtest_report import lagged_risk_moves, save_attribution_report
from reporting.performance import paired_report, pnl_metrics, volatility_regime
from tests.test_smile_fallbacks import quote


class RevaluationTests(unittest.TestCase):
    def test_theta_then_actual_fixing_without_double_counting_the_future_move(self):
        day0, day1 = pd.to_datetime(["2020-01-02", "2020-01-03"])
        smile = Smile(np.array([1.]), np.array([.30]))
        previous = CollarState(day0, np.array([]), pd.DatetimeIndex([day1]), np.array([True]),
                               (100., 101.), (smile, None), .8, 1.)
        current = CollarState(day1, np.array([103.]), pd.DatetimeIndex([]), np.array([], dtype=bool),
                              (103., 102.), (None, None), .9, .99)
        args = dict(Kp=0., Kc=100.)
        steps = collar_steps(previous, current, args)
        self.assertAlmostEqual(steps["time"], -previous.value(args))
        self.assertAlmostEqual(steps["fixings"], -3.)
        self.assertAlmostEqual(steps["future_april"], 0.)
        self.assertAlmostEqual(steps["discount"], .03)
        self.assertAlmostEqual(sum(steps.values()), current.value(args) - previous.value(args))

    def test_option_movements_anchor_to_booked_mark_and_split_the_basis(self):
        d0, d1, expiry = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-04-03"])
        p = OptionState("A", expiry, 60., "Call", 4., "settlement", d0,
                        forward=60., iv=.30, atm=.32)
        c = OptionState("A", expiry, 60., "Call", 5., "settlement", d1,
                        forward=61., iv=.34, atm=.35)
        factors, initial, anchored, split = option_steps(p, c, d0, d1, ("A", "B"))
        self.assertNotAlmostEqual(initial, 4.)
        self.assertEqual(split, "atm_and_shape")
        self.assertAlmostEqual(factors["observed_mark_basis"], 5. - anchored)
        self.assertAlmostEqual(sum(factors.values()), 1.)
        self.assertNotEqual(factors["smile_shape"], 0.)

    def test_expiry_needs_only_previous_iv_and_current_future(self):
        d0, expiry = pd.to_datetime(["2020-01-02", "2020-01-03"])
        p = OptionState("X", expiry, 60., "Put", .50, "settlement", d0, forward=60., iv=.30)
        c = OptionState("X", expiry, 60., "Put", 5., "expiry_intrinsic", pd.NaT, forward=55.)
        factors, _, anchored, split = option_steps(p, c, d0, expiry, ("A", "B"))
        self.assertEqual(split, "expired")
        self.assertAlmostEqual(factors["future_other"], 5.)
        self.assertAlmostEqual(factors["model_mark_basis"], 5. - anchored)
        self.assertAlmostEqual(sum(factors.values()), 4.5)

    def test_booked_move_without_theoretical_inputs_is_explicitly_unexplained(self):
        d0, d1, expiry = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-04-03"])
        p = OptionState("A", expiry, 60., "Call", 4., "settlement", d0)
        c = OptionState("A", expiry, 60., "Call", 5., "settlement", d1, forward=61., iv=.34)
        factors, initial, anchored, split = option_steps(p, c, d0, d1, ("A", "B"))
        self.assertEqual(factors, {"unexplained": 1.})
        self.assertEqual(split, "unsupported")
        self.assertTrue(np.isnan([initial, anchored]).all())

    def test_centered_delta_gamma_and_cross_gamma(self):
        def price(a, b):
            return 2*a*a + 3*a*b + 4*b*b
        delta, gamma = finite_future_risk(price, [50., 60.])
        np.testing.assert_allclose(delta, [380., 630.], atol=1e-8, rtol=0.)
        np.testing.assert_allclose(gamma, [[4., 3.], [3., 8.]], atol=1e-8, rtol=0.)


class AttributionIntegrationTests(unittest.TestCase):
    def run_book(self, *, gap=False):
        dates = pd.bdate_range("2020-01-06", periods=5)
        contracts = ("A", "B")
        expires = pd.Timestamp("2020-04-01")
        fronts = [60., 61., 59., 60., 62.]
        index = pd.MultiIndex.from_product([dates, contracts])
        spot = pd.DataFrame(dict(settlement=np.repeat(fronts, 2), bid=np.repeat(fronts, 2) - .01,
                                 ask=np.repeat(fronts, 2) + .01), index=index)
        quotes = pd.DataFrame([quote(day, "A", expires, strike, iv, future=front, kind=kind)
                               for i, (day, front) in enumerate(zip(dates, fronts))
                               for strike, iv, kind in ((60., .28 + .02*i, "Put"),
                                                        (57., .28, "Call"), (63., .30, "Call"))])
        history = {"A": {d: {"K": [55., 60., 65.], "IV": [.30, .28, .26], "expiration": expires}
                         for d in dates if not (gap and d == dates[1])}}
        schedule = pd.DataFrame({"date": dates[-1:], "future_ticker": "A"})
        settings = dict(contracts=contracts, Kp=60., Kc=75., DF=1., schedule=schedule)
        parameters = dict(barrels=10_000, lot_size=1_000, payment_date=dates[-1],
                          smile_policy=SmilePolicy(0, 0))
        control = run_backtest_leg_hedging(dates, settings, spot, history, quotes, **parameters)
        enabled = run_backtest_leg_hedging(dates, settings, spot, history, quotes, **parameters, attribution=True)
        pd.testing.assert_frame_equal(control, enabled.loc[:, control.columns], check_exact=True)
        return enabled

    def test_actual_prior_holdings_moves_and_turnover(self):
        result = self.run_book()
        detail = pd.DataFrame(result.attrs["attribution_options"])
        self.assertEqual(detail.date.min(), result.index[1])
        put = detail.loc[detail.leg == "put"].iloc[0]
        self.assertEqual(put.lots_t_minus_1, result.held_put_quantity.iloc[0])
        self.assertEqual(put.ticker, result.held_put_ticker.iloc[0])
        self.assertTrue(result.options_turnover_lots.sum() > 0)
        self.assertTrue(result.futures_turnover_lots.sum() > 0)
        self.assertLess(result.attribution_error.abs().max(), 1e-6)
        self.assertNotEqual(result.risk_pre_delta_april.iloc[0], result.risk_post_delta_april.iloc[0])
        self.assertTrue(np.isfinite(result.risk_pre_gamma_april).all())

    def test_missing_collar_intervals_are_excluded_and_mark_attribution_is_still_available(self):
        result = self.run_book(gap=True)
        self.assertEqual(result.attribution_status.iloc[1:3].tolist(), ["unsupported_collar_interval"]*2)
        self.assertTrue(result.attribution_error.iloc[1:3].isna().all())
        detail = pd.DataFrame(result.attrs["attribution_options"])
        self.assertTrue((detail.date == result.index[1]).any())
        with TemporaryDirectory() as temp:
            path = Path(temp)
            summary = save_attribution_report(result, path)
            matrix = pd.read_csv(path / "attribution_second_moments.csv", index_col="component")
        self.assertEqual(summary["paired_intervals"], 3)
        self.assertEqual(tuple(matrix.index), COMPONENTS)
        self.assertAlmostEqual(matrix.to_numpy().sum(), result.hedged_pnl.pow(2).mean(), delta=1e-6)
        self.assertTrue(result[PREFIX + "time"].iloc[1:3].isna().all())


class PerformanceTests(unittest.TestCase):
    def test_paired_metrics_compare_support_matched_dates(self):
        index = pd.date_range("2020-03-30", periods=3)
        baseline = pd.DataFrame(dict(hedged_pnl=[3., np.nan, -4.], collar_pnl=[6., 6., 8.],
                                     collar_value_per_barrel=[.02, .03, .04]), index=index)
        candidate = baseline.assign(hedged_pnl=[1., 9., -5.])
        rows, summary = paired_report(baseline, candidate)
        self.assertEqual(rows.paired.tolist(), [True, False, True])
        self.assertEqual(summary["overall"]["mse_difference_usd2"], .5)
        self.assertEqual(summary["overall"]["candidate_wins"], 1)
        self.assertEqual(set(summary["by_quarter"]), {"2020Q1", "2020Q2"})
        metrics = pnl_metrics(baseline.hedged_pnl, baseline.collar_pnl)
        self.assertAlmostEqual(metrics["mse_usd2"], metrics["variance_usd2"] + metrics["bias_usd"]**2)
        with self.assertRaisesRegex(ValueError, "valuation basis"):
            paired_report(baseline, candidate.assign(collar_value_per_barrel=0.))

    def test_regime_ignores_the_current_and_future_settlements(self):
        days = pd.bdate_range("2020-01-01", periods=27)
        current = days[-3]
        price = pd.Series(60. * np.exp(.01*np.sin(np.arange(len(days)))), index=days)
        vols, regimes = volatility_regime(price)
        revised_vols, revised_regimes = volatility_regime(price.mask(price.index >= current, 1000.))
        pd.testing.assert_series_equal(vols.loc[:current], revised_vols.loc[:current])
        pd.testing.assert_series_equal(regimes.loc[:current], revised_regimes.loc[:current])

    def test_lagged_delta_and_gamma_use_yesterday_exposures(self):
        frame = pd.DataFrame(dict(front_future_settlement=[60., 62.], second_future_settlement=[65., 64.],
                                  risk_post_delta_april=[2., 1000.], risk_post_delta_may=[3., 1000.],
                                  risk_post_gamma_april=[4., 1000.], risk_post_gamma_may=[5., 1000.],
                                  risk_post_cross_gamma=[6., 1000.]))
        moves = lagged_risk_moves(frame)
        self.assertEqual(moves["lagged_delta_pnl_approx_usd"].iloc[1], 1.)
        self.assertEqual(moves["lagged_gamma_pnl_approx_usd"].iloc[1], -1.5)
