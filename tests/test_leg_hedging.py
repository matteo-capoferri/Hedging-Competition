import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from backtest.backtesting import evaluate_collar
from backtest.run_backtest_leg_hedging import run_backtest_leg_hedging
from sensitivities.collar_leg_sensitivities import collar_leg_sensitivities


class LegHedgingTests(unittest.TestCase):
    def test_four_hedges_even_when_may_net_vega_is_zero(self):
        dates = pd.date_range("2021-01-04", periods=2)
        spot = pd.DataFrame(dict(settlement=60., bid=60., ask=60.),
                            index=pd.MultiIndex.from_product([dates, ("A", "B")]))
        quotes = pd.DataFrame([
            dict(date=day, option_ticker=contract+kind, actual_underlying_ticker=contract,
                 expiration=pd.Timestamp("2021-04-01"), strike=strike, option_type=kind,
                 time_to_expiry_days=87-i, underlying_settlement=60.,
                 settlement_price=4.+i, option_bid=3.9+i, option_ask=4.1+i)
            for i, day in enumerate(dates) for contract in ("A", "B")
            for kind, strike in (("Put", 50.), ("Call", 70.))])
        # A failed close on the second future must preserve only that leg.
        quotes.loc[(quotes.date == dates[1]) & (quotes.option_ticker == "BPut"), "option_ask"] = np.nan
        first = dict(put=dict(value=0., deltas=np.zeros(2), vegas=np.array([2., 3.]),
                              strike=50., strike_may=50.),
                     call=dict(value=0., deltas=np.zeros(2), vegas=np.array([-1., -3.]),
                               strike=70., strike_may=70.))
        second = {name: leg.copy() for name, leg in first.items()}
        second["put"]["strike_may"] = None
        with patch("backtest.run_backtest_leg_hedging.collar_leg_sensitivities", side_effect=[first, second]), \
             patch("backtest.run_backtest_leg_hedging.evaluate_option",
                   side_effect=lambda day, q, spot, quotes: (-.5 if q.option_type == "Put" else .5, 10.)):
            result = run_backtest_leg_hedging(dates, dict(contracts=("A", "B"), DF=1.), spot, {}, quotes)
        for name, expected in (("put", -200), ("call", 100), ("may_put", -300), ("may_call", 300)):
            self.assertEqual(result[f"held_{name}_quantity"].tolist(), [expected, expected])
        self.assertEqual(result.may_put_status.iloc[1], "missing_closing_quote")
        self.assertEqual(result.position_may.tolist(), [-300, -300])
        self.assertEqual(result.options_pnl.tolist(), [0., -100000.])
        self.assertLess(result.accounting_error.abs().max(), 1e-6)

    def test_monte_carlo_legs_match_shared_pricing_and_greeks(self):
        day = pd.Timestamp("2021-01-15")
        contracts = ("COJ21", "COK21")
        spot = pd.DataFrame({'settlement': [60., 64.]},
                            index=pd.MultiIndex.from_product([[day], contracts]))
        smiles = {c: {day: {'K': [20., 100.], 'IV': [.3, .3]}} for c in contracts}
        args = dict(Kp=55., Kc=65., contracts=contracts, DF=.99, correlation=.8,
                    method='MonteCarlo', n_paths=2000, seed=7)
        legs = collar_leg_sensitivities(day, args, spot, smiles)
        value, deltas, vegas = evaluate_collar(day, 'MonteCarlo', args, spot, smiles)
        self.assertAlmostEqual(legs['put']['value']+legs['call']['value'], value)
        np.testing.assert_allclose(legs['put']['deltas']+legs['call']['deltas'], deltas, atol=1e-12)
        np.testing.assert_allclose(legs['put']['vegas']+legs['call']['vegas'], vegas, atol=1e-12)
        self.assertGreater(legs['put']['value'], 0.)
        self.assertLess(legs['call']['value'], 0.)

    def test_leg_signs_and_sum_match_original_collar(self):
        day = pd.Timestamp("2021-01-15")
        spot = pd.DataFrame({"settlement": [60., 64.]},
            index=pd.MultiIndex.from_tuples([(day, "COJ21"), (day, "COK21")]))
        smiles = {c: {day: {"K": [20., 100.], "IV": [.3, .3]}} for c in ("COJ21", "COK21")}
        args = dict(Kp=50., Kc=78., contracts=("COJ21", "COK21"), DF=.99, correlation=.8)
        legs = collar_leg_sensitivities(day, args, spot, smiles)
        value, deltas, vegas = evaluate_collar(day, "mm", args, spot, smiles)
        self.assertGreater(legs["put"]["value"], 0)
        self.assertLess(legs["call"]["value"], 0)
        self.assertGreater(legs["put"]["vegas"][0], 0)
        self.assertLess(legs["call"]["vegas"][0], 0)
        self.assertAlmostEqual(sum(leg["value"] for leg in legs.values()), value)
        np.testing.assert_allclose(legs["put"]["deltas"]+legs["call"]["deltas"], deltas)
        np.testing.assert_allclose(legs["put"]["vegas"]+legs["call"]["vegas"], vegas)
        self.assertAlmostEqual(legs["put"]["strike"], 60*50/60.2)
        self.assertAlmostEqual(legs["put"]["strike_may"], 64*50/60.2)

    def test_both_option_deltas_and_failed_close_are_included(self):
        dates = pd.date_range("2020-01-06", periods=2)
        spot = pd.DataFrame(dict(settlement=60., bid=60., ask=60.),
            index=pd.MultiIndex.from_product([dates, ["A", "B"]]))
        quotes = pd.DataFrame([dict(date=day, option_ticker=kind, actual_underlying_ticker="A",
            expiration=pd.Timestamp("2020-04-01"), strike=strike, option_type=kind,
            time_to_expiry_days=90, underlying_settlement=60., settlement_price=4., option_bid=3.9, option_ask=4.1)
            for day in dates for kind, strike in (("Put", 40.), ("Call", 80.))
            if not (day == dates[1] and kind == "Put")])
        neighbour = quotes.iloc[-1].copy()
        neighbour['option_ticker'] = 'neighbour'
        neighbour['strike'] = 90.
        quotes = pd.concat([quotes, pd.DataFrame([neighbour.to_dict()])], ignore_index=True)
        first = dict(put=dict(value=2., deltas=np.array([-.3, 0.]), vegas=np.array([2., 0.]), strike=40.),
                     call=dict(value=-2., deltas=np.array([.1, -.1]), vegas=np.array([-1., 0.]), strike=80.))
        second = {name: leg.copy() for name, leg in first.items()}
        second["put"]["strike"] = 60.  # Old put must close, but today's quote is missing.
        with patch("backtest.run_backtest_leg_hedging.collar_leg_sensitivities", side_effect=[first, second]) as sensitivities, \
             patch("backtest.run_backtest_leg_hedging.select_option", return_value=None), \
             patch("backtest.run_backtest_leg_hedging.evaluate_option",
                   side_effect=lambda day, q, spot, quotes: (-.5 if q.option_type == "Put" else .5, 10.)):
            result = run_backtest_leg_hedging(dates, dict(contracts=("A", "B"), DF=1.), spot, {}, quotes)
            # A quote excluded from IV filtering can still close the old position.
            raw = pd.concat([quotes, quotes.loc[quotes.option_type == "Put"].assign(date=dates[1])])
            sensitivities.side_effect = [first, second]
            closed = run_backtest_leg_hedging(dates, dict(contracts=("A", "B"), DF=1.),
                                              spot, {}, quotes, market_quotes=raw)
            # Today's missing ask must NEVER be completed from yesterday's row.
            raw.loc[(raw.date == dates[1]) & (raw.option_ticker == 'Put'), 'option_ask'] = np.nan
            sensitivities.side_effect = [first, second]
            blocked = run_backtest_leg_hedging(dates, dict(contracts=('A', 'B'), DF=1.),
                                              spot, {}, quotes, market_quotes=raw)
            sensitivities.side_effect = [first, second]
            banded = run_backtest_leg_hedging(dates,
                dict(contracts=('A', 'B'), DF=1., option_rebalance_tolerance=.1), spot, {}, quotes)
        # La delta futures segue le quantità effettive, anche se la put non si può chiudere.
        self.assertEqual(banded.held_put_quantity.tolist(), [-180, -180])
        self.assertEqual(banded.held_call_quantity.tolist(), [90, 90])
        self.assertEqual(banded.position_april.tolist(), [65, 65])
        self.assertEqual(banded.position_may.tolist(), [100, 100])
        self.assertLess(banded.accounting_error.abs().max(), 1e-6)
        self.assertEqual(blocked.held_put_quantity.tolist(), [-200, -200])
        self.assertEqual(blocked.put_status.iloc[1], 'missing_closing_quote')
        self.assertAlmostEqual(blocked.option_execution_pnl.iloc[1], 0.)
        self.assertEqual(result.model_option_marks.tolist(), [0, 1])
        self.assertEqual(closed.model_option_marks.tolist(), [0, 0])
        self.assertEqual(result.held_put_quantity.tolist(), [-200, -200])
        self.assertEqual(result.held_call_quantity.tolist(), [100, 100])
        self.assertEqual(result.position_april.tolist(), [50, 50])
        self.assertEqual(result.position_may.tolist(), [100, 100])
        self.assertAlmostEqual(result.option_execution_pnl.iloc[0], -30000)
        self.assertEqual(result.put_status.iloc[1], "missing_closing_quote")
        self.assertLess(result.accounting_error.abs().max(), 1e-6)
        self.assertEqual(closed.held_put_quantity.tolist(), [-200, 0])
        self.assertEqual(closed.position_april.tolist(), [50, 150])
        self.assertAlmostEqual(closed.option_execution_pnl.iloc[1], -20000)
        self.assertLess(closed.accounting_error.abs().max(), 1e-6)
