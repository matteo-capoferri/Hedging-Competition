import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from backtest.hedge import option_order
from backtest.option_marks import mark_option
from backtest.run_backtest_leg_hedging import run_backtest_leg_hedging
from models.black76 import black_76


class OptionUniverseTests(unittest.TestCase):
    def setUp(self):
        self.dates = pd.date_range("2020-01-06", periods=4)
        self.contracts = ("A", "B")
        self.spot = pd.DataFrame(dict(settlement=60., bid=60., ask=60.),
                                 index=pd.MultiIndex.from_product([self.dates, self.contracts]))
        self.expiry = pd.Timestamp("2020-04-06")
        self.open = self.quote(self.dates[0])

    def quote(self, day, *, ticker="C60", strike=60., settle=None, bid=3.9, ask=4.1):
        days = (self.expiry - day).days
        return dict(date=day, option_ticker=ticker, strike=strike, option_type="Call",
                    expiration=self.expiry, actual_underlying_ticker="A",
                    underlying_settlement=60., time_to_expiry_days=days,
                    settlement_price=black_76(60., strike, days/365, .3, "Call") if settle is None else settle,
                    option_bid=bid, option_ask=ask)

    def test_execution_reduces_at_one_side_or_wide_spread(self):
        for old, target, bid, ask in [(2, 1, 3.9, np.nan), (-2, -1, np.nan, 4.1),
                                      (2, 1, 3.9, 8.), (2, 1, 3.9, -1.)]:
            with self.subTest(old=old, bid=bid, ask=ask):
                self.assertEqual(option_order(old, target, bid, ask, 4., 1000)[0], target)
        for bid, ask, reason in [(3.9, np.nan, "missing_quote"), (np.nan, 4.1, "missing_quote"),
                                 (3.9, 8., "wide_spread"), (4.1, 3.9, "crossed_quote")]:
            self.assertEqual(option_order(1, 2, bid, ask, 4., 1000), (1, 0., reason))
        self.assertEqual(option_order(1, 0, np.nan, 4.1, 4., 1000), (1, 0., "missing_quote"))
        self.assertEqual(option_order(1, 0, 4.1, 3.9, 4., 1000), (1, 0., "crossed_quote"))
        qty, cost, reason = option_order(1, -2, 3.9, np.nan, 4., 1000)
        self.assertEqual((qty, reason), (0, "missing_quote"))
        self.assertAlmostEqual(cost, -100.)

    def test_observed_mark_with_no_invertible_iv_or_peers(self):
        raw = pd.DataFrame([dict(self.open, settlement_price=0.)])
        mark, greek = mark_option(self.dates[0], raw.iloc[0], raw.iloc[:0], raw, self.spot)
        self.assertEqual(mark.settlement_price, 0.)
        self.assertEqual(mark.mark_source, "settlement")
        self.assertIsNone(greek)
        self.assertTrue(pd.isna(mark.iv_date))

    def run_market(self, calibration, market, keep):
        def legs(today, *args):
            call = dict(value=0., deltas=np.array([1. if today == self.dates[0] else -2., 0.]),
                        vegas=np.array([-1., 0.]), strike=60. if today in keep else None)
            put = dict(value=0., deltas=np.zeros(2), vegas=np.zeros(2), strike=None)
            return dict(put=put, call=call)

        module = "backtest.run_backtest_leg_hedging"
        with patch(f"{module}.collar_leg_sensitivities", side_effect=legs), \
             patch(f"{module}.evaluate_option", return_value=(.2, 1.)), \
             patch(f"{module}.select_option", return_value=None):
            result = run_backtest_leg_hedging(self.dates, dict(contracts=self.contracts), self.spot, {},
                pd.DataFrame(calibration), market_quotes=pd.DataFrame(market), barrels=1000)
        np.testing.assert_allclose(result.accounting_error, 0.)
        return result

    def test_invalid_iv_keeps_mark_and_blocks_delta_until_bid_only_close(self):
        invalid = self.quote(self.dates[1], settle=0.)
        closing = self.quote(self.dates[2], settle=2., bid=1.8, ask=np.nan)
        result = self.run_market([self.open], [self.open, invalid, closing], self.dates[:2])
        self.assertEqual(result.held_call_quantity.tolist(), [1, 1, 0, 0])
        self.assertEqual(result.held_call_mark_source.iloc[1], "settlement")
        self.assertTrue(result.call_calibration_rejected.iloc[1])
        self.assertTrue(result.call_missing_greeks.iloc[1])
        self.assertTrue(result.futures_rebalance_blocked.iloc[1])
        self.assertEqual(result.position_april.iloc[:2].tolist(), [-1, -1])
        self.assertEqual(result.options_pnl.iloc[1], -1000. * self.open["settlement_price"])
        self.assertEqual(result.options_pnl.iloc[2], 2000.)
        self.assertAlmostEqual(result.option_execution_pnl.iloc[2], -200.)

    def test_missing_current_quotes_keep_position_and_accumulate_stale_sessions(self):
        peers = [self.quote(day, ticker=f"C{strike}", strike=strike)
                 for day in self.dates[1:3] for strike in (55., 65.)]
        last = self.quote(self.dates[-1])
        result = self.run_market([self.open, *peers, last], [self.open, *peers, last], self.dates[:1])
        self.assertEqual(result.held_call_quantity.tolist(), [1, 1, 1, 0])
        self.assertEqual(result.call_stale_sessions.tolist(), [0, 1, 2, 0])
        self.assertEqual(result.call_missing_quote.tolist(), [False, True, True, False])
        self.assertEqual(result.theoretical_mark.tolist(), [False, True, True, False])
        self.assertEqual(result.option_execution_pnl.iloc[1:3].tolist(), [0., 0.])

    def test_entry_can_use_quote_outside_calibration_with_supported_peer_iv(self):
        peers = [self.quote(self.dates[0], ticker=f"C{strike}", strike=strike) for strike in (55., 65.)]
        outside_iv_bounds = dict(self.open, settlement_price=0.)
        final_quote = self.quote(self.dates[1])
        result = self.run_market(peers, [*peers, outside_iv_bounds, final_quote], self.dates[:1])
        self.assertEqual(result.held_call_quantity.tolist(), [1, 0, 0, 0])
        self.assertTrue(result.call_calibration_rejected.iloc[0])
        self.assertEqual(result.held_call_mark_source.iloc[0], "settlement")
        self.assertAlmostEqual(result.option_execution_pnl.iloc[0], -4100.)
