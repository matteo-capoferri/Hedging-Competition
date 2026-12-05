import unittest

import pandas as pd

from preprocessing.options import filter_option_quotes, filter_smile_quotes
from backtest.backtesting import select_option


class QuoteFilterTests(unittest.TestCase):
    def test_selection_respects_leg_type_and_equivalent_strike(self):
        today = pd.Timestamp("2021-01-04")
        quotes = pd.DataFrame([dict(date=today, actual_underlying_ticker="A",
            option_ticker=kind, option_type=kind, expiration=today + pd.Timedelta(days=20),
            strike=120., underlying_settlement=100., option_bid=1., option_ask=1.1)
            for kind in ("Put", "Call")])
        chosen = select_option(today, "A", quotes, quotes.iloc[0],
                               option_type="Call", target_moneyness=1.2)
        self.assertEqual(chosen.option_type, "Call")
        self.assertEqual(chosen.strike, 120.)

    def test_selection_allows_five_days_and_ten_percent_band(self):
        today = pd.Timestamp("2021-01-04")
        quote = pd.DataFrame([dict(date=today, actual_underlying_ticker="A",
            option_ticker="call", option_type="Call", expiration=today + pd.Timedelta(days=5),
            strike=109., underlying_settlement=100., option_bid=1., option_ask=1.1)])
        self.assertEqual(select_option(today, "A", quote, option_type="Call").option_ticker, "call")
        self.assertEqual(select_option(today, "A", quote, quote.iloc[0], option_type="Call").option_ticker, "call")
        for invalid in (quote.assign(strike=111.),
                        quote.assign(expiration=today + pd.Timedelta(days=4))):
            self.assertIsNone(select_option(today, "A", invalid, option_type="Call"))

    def test_prices_at_intrinsic_value_are_excluded(self):
        quotes = pd.DataFrame({
            "strike": [75, 75, 75, 75],
            "underlying_settlement": [65.24] * 4,
            "option_type": ["Put"] * 4,
            "settlement_price": [9.75, 9.76, 9.76 + 5e-11, 9.77],
        })
        self.assertEqual(filter_smile_quotes(quotes).index.tolist(), [3])

    def test_liquidity_and_expiration(self):
        quotes = pd.DataFrame({
            "time_to_expiry_days": [1, 1, 1, 1, 1, 0, float("inf")],
            "option_bid": [0.75, float("nan"), 2, 0.02, 0.5, 1, 1],
            "option_ask": [1.25, 1, 1, 0.02, 1.5, 1, 1],
        })
        original = quotes.copy()

        result = filter_option_quotes(quotes)

        self.assertEqual(result.index.tolist(), [0])
        pd.testing.assert_frame_equal(quotes, original)

    def test_settlement_bounds_and_black_inputs(self):
        quotes = pd.DataFrame({
            "strike": [50, 70, 50, 50, 50, 50, 0, 50],
            "underlying_settlement": [60, 60, 60, 60, 60, 60, 60, float("inf")],
            "option_type": ["Call", "Put", "Call", "Call", "Call", "Other", "Call", "Call"],
            "settlement_price": [10, 11, 9, 60, float("nan"), 11, 11, 11],
        })

        self.assertEqual(filter_smile_quotes(quotes).index.tolist(), [1])


if __name__ == "__main__":
    unittest.main()
