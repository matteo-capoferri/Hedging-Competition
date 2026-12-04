import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

# Activate the pinned namespaces in a standalone package. The normal discovery
# order can already have loaded the workspace modules for unrelated suites.
from experiments.benchmark_robustness import submission
from experiments.benchmark_robustness.emergency import recovery
from experiments.benchmark_robustness.lifecycle import UnsupportedSettlement, option_delivery
from experiments.benchmark_robustness.operational import run_pchip
from experiments.benchmark_robustness.protection import economic_grid


class OperationalTests(unittest.TestCase):
    issue, expiry, later, end = pd.to_datetime(["2020-01-02", "2020-02-13", "2020-02-14", "2020-02-17"])

    def tape(self, kind, qty, *, gap=False, future_blocked=False, proxy=False, terminal=False,
             worthless=False, missing_option_mark=False, incompatible=False, cash=False):
        days = [self.issue, self.expiry, self.later, self.end]
        if gap:
            days.remove(self.expiry)
        if terminal:
            days = days[:2]
        future = "Proxy" if proxy else "F1"
        expiry_spot = 60. if worthless else (65. if kind == "Call" else 55.)
        prices = {self.issue: 60., self.expiry: expiry_spot, self.later: expiry_spot+2.,
                  self.end: expiry_spot+3.}
        direction = qty * (1 if kind == "Call" else -1)
        rows = []
        for day in prices:
            if not proxy:
                bid = np.nan if future_blocked and day == self.later else prices[day]-.1
                ask = np.nan if future_blocked and day == self.later else prices[day]+.1
                rows.append((day, "F1", prices[day], bid, ask))
            else:
                rows.append((day, "F1", 60., 59.9, 60.1))
            rows.append((day, "F2", 61., 60.9, 61.1))
        spot = pd.DataFrame(rows, columns=["date", "ticker", "settlement", "bid", "ask"]
                            ).set_index(["date", "ticker"])
        contract = dict(option_ticker="H", expiration=self.expiry, option_type=kind, strike=60.,
                        actual_underlying_ticker=future)
        quotes = pd.DataFrame([dict(contract, date=self.issue, settlement_price=4.,
                                    underlying_settlement=60., time_to_expiry_days=42,
                                    option_bid=3.9, option_ask=4.1)])
        published = 2. if incompatible else (0.01 if worthless else 5.)
        option_rows = [] if missing_option_mark else [dict(contract, date=self.expiry,
                settlement_price=published, underlying_settlement=expiry_spot, option_bid=np.nan, option_ask=np.nan)]
        if proxy:
            option_rows += [dict(contract, option_ticker="reference", date=day, settlement_price=0.,
                underlying_settlement=price, underlying_bid=price-.1, underlying_ask=price+.1)
                            for day, price in prices.items() if day != self.issue]
        raw = pd.concat([quotes, pd.DataFrame(option_rows)], ignore_index=True)

        def greeks(today, *_):
            legs = {k: dict(value=0., deltas=np.zeros(2), vegas=np.zeros(2), strike=None,
                            strike_may=None) for k in ("put", "call")}
            if today == self.issue:
                leg = legs[kind.lower()]
                leg["vegas"][int(proxy)] = -qty
                leg["strike_may" if proxy else "strike"] = 60.
            return legs

        def picker(today, *args, **kwargs):
            return quotes.iloc[0] if proxy and today == self.issue else None

        def mark(today, row, *_):
            return pd.Series(dict(row, quote_date=today, iv_date=today, mark_source="settlement",
                                  iv_extrapolated=False)), row

        final = {}
        if cash:
            from types import SimpleNamespace
            final[future] = SimpleNamespace(last_trade_date=self.later,
                                            publication_date=self.end, cash_index=expiry_spot+4.)
        module = "experiments.benchmark_robustness.operational"
        with (
            patch(f"{module}.collar_leg_sensitivities", side_effect=greeks),
            patch(f"{module}.mark_option", side_effect=mark),
            patch(f"{module}.evaluate_option", return_value=(0., 1.)),
            patch(f"{module}.select_option", side_effect=picker),
            patch(f"{module}.estimate_iv_beta", return_value=(1., None)),
            patch(f"{module}.estimate_delta_beta", side_effect=lambda _, t, *a: (0., 1.) if t == "F2" else (1., 0.))
        ):
            result = run_pchip(days, dict(contracts=("F1", "F2")), spot, {}, quotes,
                               marking_quotes=raw, final_futures=final, barrels=1000)
        np.testing.assert_allclose(result.accounting_error, 0)
        self.assertAlmostEqual(result.hedged_pnl.sum(), result.portfolio_value.iloc[-1])
        return result, direction

    def test_delivery_signs_and_no_duplicate_intrinsic(self):
        for kind in ("Call", "Put"):
            for qty in (-2, 2):
                with self.subTest(kind=kind, qty=qty):
                    out, direction = self.tape(kind, qty)
                    self.assertEqual(out.at[self.expiry, f"{kind.lower()}_expiry_lots"], direction)
                    self.assertEqual(out.at[self.expiry, "front"], direction)
                    self.assertEqual(out.at[self.expiry, "options_pnl"], qty*1000)
                    self.assertEqual(out.at[self.expiry, "futures_pnl"], 0.)
                    self.assertEqual(out.at[self.later, "futures_pnl"], 2000*direction)
                    self.assertEqual(out.at[self.later, "front"], 0)
                    self.assertAlmostEqual(out.at[self.later, "execution_pnl"], -abs(direction)*100.)

    def test_gap_blocked_exit_and_later_executable_close(self):
        out, direction = self.tape("Call", 2, gap=True, future_blocked=True, missing_option_mark=True)
        self.assertEqual(out.at[self.later, "front"], direction)
        self.assertEqual(out.at[self.later, "futures_pnl"], direction*2000)
        self.assertEqual(out.at[self.end, "futures_pnl"], direction*1000)
        self.assertEqual(out.at[self.end, "front"], 0)

    def test_proxy_delivery_and_official_final_cash_index(self):
        out, direction = self.tape("Put", -2, proxy=True)
        self.assertIn(f"'Proxy': {direction}", out.at[self.expiry, "futures_positions"])
        self.assertEqual(out.at[self.later, "futures_pnl"], direction*2000)
        self.assertEqual(out.at[self.later, "futures_positions"], "{}")
        out, direction = self.tape("Call", 2, future_blocked=True, cash=True)
        self.assertEqual(out.at[self.end, "futures_pnl"], direction*2000)
        self.assertIn("final_cash_index", out.at[self.end, "clearing_events"])

    def test_atm_lapse_and_inconsistent_settlement(self):
        out, _ = self.tape("Put", -2, worthless=True)
        self.assertEqual(out.at[self.expiry, "options_pnl"], 8000)
        self.assertEqual(out.at[self.expiry, "put_expiry"], "lapse")
        self.assertEqual(out.at[self.expiry, "front"], 0)
        with self.assertRaises(UnsupportedSettlement):
            self.tape("Call", 1, incompatible=True)

    def test_terminal_delivery_is_disclosed_and_not_fictitiously_closed(self):
        out, direction = self.tape("Call", 1, terminal=True)
        self.assertEqual(out.at[self.expiry, "front"], direction)
        self.assertEqual(out.at[self.expiry, "execution_pnl"], 0.)

    def test_incremental_recovery_executable_and_economic(self):
        f = np.array([65., 66.])
        moves, _, _ = economic_grid(f)
        q, before, after = recovery(f, moves @ [100000., 10000.], [100000., 0.],
            [0, -10], [0, -10], [64.99, 65.99], [65.01, 66.01], 1000, 1000000, known=True)
        np.testing.assert_array_equal(q, [-100, -10])
        self.assertGreater(before, after)
        q, before, after = recovery(f, moves @ [100000., 10000.], [100000., 0.],
            [-7, -10], [0, -10], [np.nan, 65.99], [np.nan, 66.01], 1000, 1000000, known=True)
        np.testing.assert_array_equal(q, [-7, -10])
        self.assertEqual(before, after)

    def test_infeasible_option_target_does_not_force_futures_rebalance(self):
        f = np.array([65., 66.])
        moves, _, _ = economic_grid(f)
        q, before, after = recovery(f, moves[:, 1]*10_000, [0., 0.],
            [0, -10], [0, 350], [64.99, 65.99], [65.01, 66.01], 1000, 1000000,
            known=True, fallback=[0, -10])
        np.testing.assert_array_equal(q, [0, -10])
        self.assertAlmostEqual(before, 0.)
        self.assertAlmostEqual(after, 0.)


if __name__ == "__main__":
    unittest.main()
