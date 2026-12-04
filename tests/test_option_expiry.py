import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from backtest.option_marks import mark_option
from backtest.run_backtest_leg_hedging import run_backtest_leg_hedging


class OptionExpiryTests(unittest.TestCase):
    def setUp(self):
        self.open_day = pd.Timestamp("2020-01-06")
        self.expiry = pd.Timestamp("2020-02-10")
        self.next_day = self.expiry + pd.Timedelta(days=1)
        self.contracts = ("A", "B")

    def option(self, kind, underlying="A"):
        return dict(date=self.open_day, option_ticker="Hedge", actual_underlying_ticker=underlying,
                    option_type=kind, strike=60., expiration=self.expiry, time_to_expiry_days=35,
                    settlement_price=8., option_bid=8., option_ask=8., underlying_settlement=60.)

    def run_expiry(self, kind, qty, *, reference, published, gap=False, proxy=False, missing_bid=False,
                   terminal_expiry=False, terminal_before_expiry=False):
        dates = [self.open_day]
        if terminal_before_expiry:
            dates.append(self.expiry - pd.Timedelta(days=1))
        elif not gap:
            dates.append(self.expiry)
        if not (terminal_expiry or terminal_before_expiry):
            dates.extend([self.next_day, self.next_day + pd.Timedelta(days=1)])
        underlying = "P" if proxy else "A"
        spot_rows = [(day, ticker, 60., 60., 60.) for day in dates for ticker in self.contracts
                     if ticker != underlying]
        for day, price in [(self.open_day, 60.), (self.expiry, reference),
                           (self.next_day, reference + 2.), (self.next_day + pd.Timedelta(days=1), reference + 3.)]:
            if not proxy:
                bid = np.nan if missing_bid and day == self.next_day else price - .25
                spot_rows.append((day, underlying, price, bid, price + .25))
        if terminal_before_expiry:
            spot_rows.append((dates[-1], underlying, reference, reference, reference))
        spot = pd.DataFrame(spot_rows, columns=["date", "ticker", "settlement", "bid", "ask"])
        spot = spot.set_index(["date", "ticker"])
        option = self.option(kind, underlying)
        quotes = pd.DataFrame([option])
        expiry_row = dict(option, date=self.expiry, settlement_price=published,
                          underlying_settlement=reference, option_bid=0., option_ask=0.)
        rows = [option, expiry_row]
        if terminal_before_expiry:
            rows.append(dict(option, date=dates[-1], settlement_price=6., option_bid=5.75, option_ask=6.25))
        if proxy:
            for day, move in [(self.next_day, 2.), (self.next_day + pd.Timedelta(days=1), 3.)]:
                price = reference + move
                rows.append(dict(option, date=day, option_ticker="Other", underlying_settlement=price,
                                 underlying_bid=np.nan if missing_bid and move == 2 else price - .25,
                                 underlying_ask=price + .25))
        raw = pd.DataFrame(rows)

        def sensitivities(today, *args):
            legs = {leg: dict(value=0., deltas=np.zeros(2), vegas=np.zeros(2), strike=None)
                    for leg in ("put", "call")}
            if today == self.open_day:
                leg = legs["put" if proxy else kind.lower()]
                leg["vegas"][int(proxy)] = -qty
                if not proxy:
                    leg["strike"] = 60.
            return legs

        module = "backtest.run_backtest_leg_hedging"
        with patch(f"{module}.collar_leg_sensitivities", side_effect=sensitivities), \
             patch(f"{module}.evaluate_option", return_value=(0., 1.)) as greeks, \
             patch(f"{module}.select_option", side_effect=lambda day, *args: quotes.iloc[0]
                   if proxy and day == self.open_day else None), \
             patch(f"{module}.estimate_iv_beta", return_value=(1., None)), \
             patch(f"{module}.estimate_delta_beta", return_value=(1., 0.)):
            result = run_backtest_leg_hedging(dates, dict(contracts=self.contracts), spot, {}, quotes,
                                              market_quotes=raw, barrels=1000, payment_date=dates[-1])
        self.assertEqual(greeks.call_count, 1)
        np.testing.assert_allclose(result.accounting_error, 0)
        self.assertAlmostEqual(result.hedged_pnl.sum(), result.portfolio_value.iloc[-1])
        return result

    def test_itm_exercises_and_assigns_with_correct_futures_sign(self):
        for kind, direction in [("Call", 1), ("Put", -1)]:
            for qty in [-2, 2]:
                with self.subTest(kind=kind, qty=qty):
                    result = self.run_expiry(kind, qty, reference=60. + 5. * direction, published=5.)
                    leg = kind.lower()
                    lots = direction * qty
                    expiry = result.loc[self.expiry]
                    self.assertEqual(expiry[f"{leg}_expiry_source"], "expiry_settlement")
                    self.assertEqual(expiry[f"{leg}_expiry_action"], "exercise" if qty > 0 else "assignment")
                    self.assertEqual(expiry[f"{leg}_exercise_lots"], lots)
                    self.assertEqual(expiry[f"held_{leg}_quantity"], 0)
                    self.assertEqual(expiry.options_pnl, qty * 1000 * (5. - 8.))
                    self.assertEqual(expiry.futures_pnl, 0.)
                    self.assertEqual(expiry.option_execution_pnl, 0.)
                    self.assertEqual(expiry.position_april, lots)
                    self.assertEqual(result.at[self.next_day, "futures_pnl"], lots * 2000.)
                    self.assertEqual(result.at[self.next_day, "execution_pnl"], -abs(lots) * 250.)
                    self.assertEqual(result.options_pnl.iloc[-2:].sum(), 0.)
                    self.assertEqual(result.position_april.iloc[-1], 0.)

    def test_atm_and_otm_lapse_with_no_payoff(self):
        for kind, otm in [("Call", 55.), ("Put", 65.)]:
            for reference in [60., otm]:
                for qty in [-1, 1]:
                    with self.subTest(kind=kind, reference=reference, qty=qty):
                        expiry = self.run_expiry(kind, qty, reference=reference, published=.01).loc[self.expiry]
                        self.assertEqual(expiry[f"{kind.lower()}_expiry_source"], "expiry_worthless_min_tick")
                        self.assertEqual(expiry[f"{kind.lower()}_expiry_action"], "lapse")
                        self.assertEqual(expiry.options_pnl, -qty * 8000.)
                        self.assertEqual(expiry.position_april, 0.)

    def test_expiry_between_sessions_uses_expiry_mark_then_next_futures_move(self):
        result = self.run_expiry("Call", 2, reference=65., published=np.nan, gap=True)
        booking = result.loc[self.next_day]
        self.assertEqual(booking.call_expiry_date, self.expiry)
        self.assertEqual(booking.call_expiry_source, "expiry_intrinsic")
        self.assertEqual(booking.options_pnl, -6000.)
        self.assertEqual(booking.futures_pnl, 4000.)
        self.assertEqual(booking.execution_pnl, -500.)
        self.assertEqual(booking.position_april, 0.)

    def test_proxy_delivery_stays_open_until_a_bid_is_available(self):
        result = self.run_expiry("Call", 1, reference=65., published=5., proxy=True, missing_bid=True)
        self.assertEqual(result.at[self.expiry, "may_exercise_future"], "P")
        self.assertEqual(result.at[self.next_day, "open_exercise_futures"], "{'P': 1}")
        self.assertEqual(result.at[self.next_day, "execution_pnl"], 0.)
        self.assertEqual(result.futures_pnl.iloc[-2:].tolist(), [2000., 1000.])
        self.assertEqual(result.execution_pnl.iloc[-1], -250.)
        self.assertTrue(pd.isna(result.open_exercise_futures.iloc[-1]))

    def test_expiry_on_terminal_day_reports_open_future(self):
        with self.assertWarnsRegex(RuntimeWarning, "Unliquidated hedges"):
            result = self.run_expiry("Call", 1, reference=65., published=5., terminal_expiry=True)
        self.assertEqual(result.position_april.iloc[-1], 1)
        self.assertEqual(result.execution_pnl.iloc[-1], 0.)
        self.assertIn("'A': 1", result.terminal_open_positions.iloc[-1])

    def test_terminal_live_option_closes_on_executable_quote_without_smile(self):
        day = self.run_expiry("Call", 1, reference=65., published=5., terminal_before_expiry=True).iloc[-1]
        self.assertEqual(day.held_call_quantity, 0)
        self.assertEqual(day.options_pnl, -2000.)
        self.assertEqual(day.option_execution_pnl, -250.)

    def test_exact_expiry_data_only_and_inconsistent_settlement(self):
        option = pd.Series(self.option("Call"))
        quotes = pd.DataFrame([dict(option, date=self.next_day, settlement_price=100.)])
        spot = pd.DataFrame({"settlement": [60., 60.01]},
                            index=pd.MultiIndex.from_tuples([(self.next_day, "A"), (self.expiry, "A")]))
        mark, greek = mark_option(self.next_day, option, quotes, quotes, spot)
        self.assertIsNone(greek)
        self.assertEqual(mark.exercise_direction, 1)
        self.assertAlmostEqual(mark.settlement_price, .01)
        with self.assertRaisesRegex(ValueError, "missing or ambiguous"):
            mark_option(self.next_day, option, quotes, quotes, spot.iloc[:1])
        inconsistent = quotes.assign(date=self.expiry, settlement_price=3.)
        with self.assertRaisesRegex(ValueError, "disagrees"):
            mark_option(self.next_day, option, inconsistent, inconsistent, spot)
