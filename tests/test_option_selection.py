import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from backtest.option_selection import FrontOptionSelector, OptionSelectionPolicy, QuoteHistory, score_candidate
from backtest.run_backtest_leg_hedging import run_backtest_leg_hedging
from tests.test_smile_fallbacks import quote


class FrontRankingTests(unittest.TestCase):
    def setUp(self):
        self.days = pd.bdate_range("2020-01-02", periods=24).delete(20)
        self.today = self.days[-1]
        self.expiry = self.today + pd.Timedelta(days=40)
        self.near = self.row("near", 100., .2)
        self.far = self.row("far", 105., .12)

    def row(self, ticker, strike, spread, *, day=None, expiry=None):
        day = self.today if day is None else day
        expiry = self.expiry if expiry is None else expiry
        return pd.Series(dict(option_ticker=ticker, strike=strike, date=day, expiration=expiry,
                              time_to_expiry_days=(expiry-day).days, underlying_settlement=100.,
                              option_bid=2.-spread/2, option_ask=2.+spread/2, settlement_price=2.))

    def select(self, mode, candidates, *, held=None, lots=0, history=None, greeks=None,
               future=None, target_vega=-10., max_lots=2500):
        policies = OptionSelectionPolicy(mode, max_lots=max_lots)
        history = QuoteHistory(self.days, pd.DataFrame(candidates if history is None else history))
        selector = FrontOptionSelector(policies, history, barrels=1000, lot_size=1000, tolerance=0.)
        greeks = {} if greeks is None else greeks
        future = dict(bid=100., ask=100.) if future is None else future
        return selector.select(self.today, 100., target_vega, pd.DataFrame(candidates), held, lots, future,
                               lambda row: (row, greeks.get(row.option_ticker, (.40, 10.))))

    def test_distance_and_history_change_the_raw_rank(self):
        candidates = [self.near, self.far]
        plain = self.select("vega_spread", candidates)
        combined = self.select("combined", candidates)
        history = [*candidates, *(self.row("far", 105., .12, day=d) for d in self.days[-21:-1])]
        liquid = self.select("liquidity", candidates, history=history)
        self.assertEqual(plain.option.option_ticker, "far")
        self.assertEqual(combined.option.option_ticker, "near")
        self.assertEqual(liquid.option.option_ticker, "far")
        self.assertAlmostEqual(combined.ranking.raw_rank, 10/.2)
        self.assertEqual(liquid.ranking.quoted_sessions, 20)

    def test_liquidity_counts_sessions_with_no_quotes_and_ignores_today_holidays_and_future(self):
        prior = self.days[-21:-1]
        observed = [self.row("near", 100., .2, day=d) for d in prior[:4]]
        invalid = self.row("near", 100., .2, day=prior[4])
        invalid["option_ask"] = np.nan
        closed = pd.bdate_range("2020-01-02", periods=24)[20]
        future = self.today + pd.Timedelta(days=1)
        tape = [*observed, observed[-1], invalid, self.near, self.row("near", 100., .2, day=closed),
                self.row("near", 100., .2, day=future)]
        history = QuoteHistory(self.days, pd.DataFrame(tape))
        self.assertEqual(history.frequency(self.today, "near"), (.2, 4, 20))
        self.assertEqual(history.frequency(self.today, "unknown"), (0., 0, 20))
        self.assertEqual(history.frequency(self.days[0], "near"), (1., 0, 0))

    def test_closing_cost_preserves_held_and_blocked_close_prevents_switch(self):
        held = self.row("held", 100., .2)
        candidate = self.row("new", 100., .10)
        keep = self.select("vega_spread", [candidate], held=held, lots=1)
        self.assertEqual(keep.option.option_ticker, "held")
        self.assertEqual(keep.ranking.option_trade_cost, 0.)
        held["option_bid"] = np.nan  # A long position needs bid to close.
        blocked = self.select("vega_spread", [candidate], held=held, lots=1)
        self.assertEqual(blocked.option.option_ticker, "held")
        self.assertTrue(blocked.freeze)
        self.assertEqual(blocked.blocked_reason, "missing_quote")

    def test_score_uses_delta_hedge_cost_and_supports_zero_spread(self):
        a = self.row("high_delta", 100., 0.)
        b = self.row("low_delta", 100., 0.)
        result = self.select("vega_spread", [a, b], target_vega=-100.,
                             greeks={"high_delta": (.8, 10.), "low_delta": (.1, 10.)},
                             future=dict(bid=99.9, ask=100.1))
        self.assertEqual(result.option.option_ticker, "low_delta")
        self.assertAlmostEqual(result.ranking.raw_rank, 1000.)
        self.assertAlmostEqual(result.ranking.futures_cost, 100.)
        self.assertEqual(result.ranking.option_trade_cost, 0.)

    def test_near_expiry_can_be_held_but_cannot_be_opened_and_small_vega_or_large_lots_rejected(self):
        short = self.row("short", 100., .2, expiry=self.today + pd.Timedelta(days=20))
        self.assertIsNone(self.select("vega_spread", [short]).option)
        self.assertEqual(self.select("vega_spread", [], held=short, lots=1).option.option_ticker, "short")
        self.assertIsNone(self.select("vega_spread", [self.near], greeks={"near": (.3, .001)}).option)
        self.assertIsNone(self.select("vega_spread", [self.near], target_vega=-30., max_lots=2).option)

    def test_switch_score_uses_exact_rounded_quantity_and_both_option_trade_costs(self):
        policy = OptionSelectionPolicy("combined")
        mark = self.near
        score = score_candidate(policy, self.near, mark, (.49, 3.), today=self.today, target=100.,
                                target_vega=-6.1, current_lots=0, old_lots=1, old_greeks=(.1, 6.),
                                close_cost=125., futures_half_spread=.01, quote_frequency=(.5, 10, 20),
                                barrels=1000, lot_size=1000, tolerance=0.)
        self.assertEqual(score.lots, 2)
        self.assertEqual(score.close_cost, 125.)
        self.assertAlmostEqual(score.option_trade_cost, 200.)
        self.assertAlmostEqual(score.futures_cost, 10.)
        self.assertAlmostEqual(score.residual_vega, -100.)


class RankedBacktestTests(unittest.TestCase):
    def test_blocked_switch_expiry_delivery_reused_greeks_and_settlement_accounting(self):
        dates = pd.to_datetime(["2020-01-06", "2020-02-03", "2020-02-10", "2020-02-11"])
        expiry = dates[2]
        later = pd.Timestamp("2020-06-01")
        contracts = ("A", "B")
        front = np.repeat([60., 60., 59., 60.], 2)
        spot = pd.DataFrame(dict(settlement=front, bid=front, ask=front),
                            index=pd.MultiIndex.from_product([dates, contracts]))
        opening = quote(dates[0], "A", expiry, 60., .3, future=60., kind="Put")
        opening.update(settlement_price=4.05, option_bid=3.90, option_ask=4.10)
        neighbours = [quote(dates[1], "A", expiry, k, .3, future=60., kind="Put") for k in (55., 65.)]
        replace_quotes = [quote(day, "A", later, 60., .3, future=f, kind="Put")
                          for day, f in zip(dates[1:], [60., 59., 60.])]
        raw = pd.DataFrame([opening, *neighbours, *replace_quotes])

        def legs(today, *args):
            put = dict(value=0., deltas=np.array([-.10, 0.]), vegas=np.array([1., 0.]),
                       strike=60. if today < dates[-1] else None)
            call = dict(value=0., deltas=np.zeros(2), vegas=np.zeros(2), strike=None)
            return dict(put=put, call=call)

        def greeks(today, option, *args):
            # One estimate per ticker/day even when ranking and execution both need it.
            seen.append((today, option.option_ticker))
            return -.40, 1.

        seen = []
        module = "backtest.run_backtest_leg_hedging"
        with patch(f"{module}.collar_leg_sensitivities", side_effect=legs), \
             patch(f"{module}.select_option", return_value=None), \
             patch(f"{module}.evaluate_option", side_effect=greeks):
            result = run_backtest_leg_hedging(dates, dict(contracts=contracts, DF=1.), spot, {}, raw,
                option_selection=OptionSelectionPolicy("liquidity"), barrels=1000, lot_size=1000)
        self.assertEqual(result.held_put_quantity.tolist(), [-1, -1, -1, 0])
        self.assertEqual(result.put_selection_status.iloc[1], "blocked_switch")
        self.assertEqual(result.held_put_ticker.iloc[1], opening["option_ticker"])
        self.assertEqual(result.put_stale_sessions.iloc[1], 1)
        self.assertEqual(result.put_expiry_action.iloc[2], "assignment")
        self.assertEqual(result.put_exercise_lots.iloc[2], 1)
        self.assertEqual(result.held_put_ticker.iloc[2], replace_quotes[1]["option_ticker"])
        self.assertEqual(len(seen), len(set(seen)))
        self.assertAlmostEqual(result.put_rank_option_trade_cost.iloc[0], 100.)
        self.assertAlmostEqual(result.option_execution_pnl.iloc[0], -150.)
        self.assertAlmostEqual(result.option_execution_pnl.iloc[1], 0.)
        np.testing.assert_array_equal(result.collar_value_per_barrel, np.zeros(len(dates)))
        self.assertLess(result.accounting_error.abs().max(), 1e-6)
