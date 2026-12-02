import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from config import TRAIN
from preprocessing.market_data import load_market_data
from preprocessing.options import filter_option_quotes, filter_smile_quotes
from backtest.run_backtest_leg_hedging import run_backtest_leg_hedging
from models.black76 import black_76


class MarketDatasetTests(unittest.TestCase):
    def setUp(self):
        self.day = pd.Timestamp("2021-01-04")
        self.raw = pd.DataFrame([
            dict(date=self.day, option_ticker=f"C{k}", actual_underlying_ticker="A",
                 expiration=self.day + pd.Timedelta(days=90), option_type="Call", strike=k,
                 underlying_settlement=60., time_to_expiry_days=90,
                 settlement_price=black_76(60., k, 90/365, .3, "Call"),
                 option_bid=1., option_ask=1.1) for k in (50., 60., 70., 80.)])
        self.raw.loc[1, "settlement_price"] = 0.  # Executable but not invertible.
        self.raw.loc[3, "option_ask"] = np.nan  # Markable but not executable.
        self.futures = pd.DataFrame(dict(date=[self.day]*2, future_ticker=["A", "B"],
                                        settlement=[60., 64.], bid=[59.9, 63.9], ask=[60.1, 64.1]))

    def market(self):
        with patch("preprocessing.market_data.pd.read_parquet", return_value=self.raw.copy()), \
             patch("preprocessing.market_data.load_futures", return_value=self.futures):
            return load_market_data(TRAIN)

    def test_dataset_membership_and_calibration_unchanged(self):
        market = self.market()
        self.assertEqual(set(market.calibration_quotes.option_ticker), {"C50.0", "C70.0"})
        self.assertEqual(set(market.trading_quotes.option_ticker), {"C50.0", "C60.0", "C70.0"})
        self.assertEqual(len(market.marking_quotes), 4)
        pd.testing.assert_frame_equal(market.calibration_quotes,
                                      filter_smile_quotes(filter_option_quotes(self.raw)))
        market.trading_quotes.loc[0, "option_bid"] = 999.
        self.assertEqual(market.marking_quotes.loc[0, "option_bid"], 1.)
        self.assertEqual(market.calibration_quotes.loc[0, "option_bid"], 1.)

    def test_trading_only_option_uses_calibration_greeks_and_mark_for_execution(self):
        for settlement in (0., np.nan):
            with self.subTest(settlement=settlement):
                self.raw.loc[1, "settlement_price"] = settlement
                market = self.market()
                legs = dict(put=dict(value=0., deltas=np.zeros(2), vegas=np.zeros(2), strike=None),
                            call=dict(value=0., deltas=np.zeros(2), vegas=np.array([-0.01, 0.]), strike=60.))
                with patch("backtest.run_backtest_leg_hedging.collar_leg_sensitivities", return_value=legs), \
                     patch("backtest.run_backtest_leg_hedging.select_option", return_value=None):
                    result = run_backtest_leg_hedging(
                        [self.day], dict(contracts=("A", "B"), DF=1.), market.spot, {},
                        market.trading_quotes, calibration_quotes=market.calibration_quotes,
                        marking_quotes=market.marking_quotes)
                row = result.iloc[0]
                self.assertEqual(row.held_call_ticker, "C60.0")
                self.assertGreater(row.held_call_quantity, 0)
                expected_mark = (black_76(60., 60., 90/365, .3, "Call")
                                 if np.isnan(settlement) else settlement)
                self.assertAlmostEqual(row.option_execution_pnl,
                                       row.held_call_quantity * 1000 * (expected_mark - 1.1))
                self.assertEqual(row.held_call_mark_source, "model" if np.isnan(settlement) else "settlement")
                self.assertAlmostEqual(row.accounting_error, 0.)
