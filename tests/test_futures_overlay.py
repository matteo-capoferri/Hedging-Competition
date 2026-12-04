import unittest

import numpy as np

from experiments.futures_overlay.market_risk import CONVENTIONS, HeldOption, Portfolio, blended_second_targets, futures_targets


class FuturesOverlayTests(unittest.TestCase):
    def test_zero_and_unavailable_delta_leave_the_baseline(self):
        benchmark = np.array([[0, -7], [0, 3], [0, 0]])
        delta = np.array([-.7501e3, np.nan, 1500.])
        np.testing.assert_array_equal(futures_targets(benchmark, delta, 0., 1000), benchmark)
        np.testing.assert_array_equal(futures_targets(benchmark, delta, 1., 1000), [[1, -7], [0, 3], [0, 0]])
        np.testing.assert_array_equal(benchmark[:, 0], np.zeros(3))

    def test_second_target_blends_executed_book_and_respects_fallback(self):
        benchmark = np.array([[0, -7], [0, 3], [0, 0]])
        delta = np.array([3_000., np.nan, -20_000.])
        np.testing.assert_array_equal(blended_second_targets(benchmark, delta, 0., 1000), benchmark)
        np.testing.assert_array_equal(blended_second_targets(benchmark, delta, .5, 1000), [[0, -5], [0, 3], [0, 0]])

    def test_portfolio_anchor_and_proxy_chain_rule(self):
        def price(forward, _strike, _time, iv, _kind):
            return forward*.2 + iv*5.

        option = HeldOption(-2, 1000, 6., 60., np.array([.25, .75]), 60., .2, .3, "Call",
                            np.array([50., 70.]), np.array([.4, .2]), price, proxy=True)

        def collar(move, sticky, _level, _skew, _rho, _days):
            return 5000. + np.dot(move, [300., 200.] if sticky else [100., 500.])

        book = Portfolio(np.array([50., 51.]), (option,), collar)
        for convention in CONVENTIONS:
            np.testing.assert_allclose(book.values(np.zeros(2), convention), [5000., -12000.])
        delta, individual = book.delta("legacy")
        np.testing.assert_allclose(delta, [200., -100.], atol=1e-8)
        np.testing.assert_allclose(delta, individual.sum(axis=0), atol=1e-8)
        self.assertFalse(np.allclose(book.delta("sticky_moneyness")[0], delta))
        np.testing.assert_allclose(book.delta("sticky_strike")[0], [0., 200.], atol=1e-8)


