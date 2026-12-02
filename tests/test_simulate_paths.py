import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from models.simulate_paths import prepare_brownians, simulate_paths
from pricing.calculate_collar_strike import calculate_collar_strike


class SimulationTests(unittest.TestCase):
    def test_explicit_shocks_match_original_increment_formula(self):
        steps = np.array([0.3, 0.01, 0.02])
        shocks = np.random.default_rng(17).standard_normal((11, 3, 2))
        original = shocks.copy()
        for rho in (-1., 0., 0.8, 1.):
            prepared = prepare_brownians(steps, 11, rho, shocks=shocks)
            noises = (shocks[:, :, 0], rho * shocks[:, :, 0]
                      + np.sqrt(1 - rho**2) * shocks[:, :, 1])
            for vols in ((0., 0.3), (0.25, 0.4)):
                expected = [price * np.exp(np.cumsum(
                    -0.5 * vol**2 * steps + vol * np.sqrt(steps) * noise, axis=1))
                    for price, vol, noise in zip((60., 64.), vols, noises)]
                actual = simulate_paths(60., 64., *vols, steps, brownians=prepared)
                direct = simulate_paths(60., 64., *vols, steps,
                                        n_paths=11, correlation=rho, shocks=shocks)
                np.testing.assert_allclose(actual, expected, rtol=1e-14)
                np.testing.assert_array_equal(actual, direct)
        np.testing.assert_array_equal(shocks, original)

    def test_antithetic_pairs_counts_and_reproducibility(self):
        for count in (1, 2, 5, 6):
            prepared = prepare_brownians([0.2, 0.03], count)
            again = prepare_brownians([0.2, 0.03], count)
            for brownian, repeated in zip(prepared[1:], again[1:]):
                self.assertEqual(brownian.shape, (count, 2))
                np.testing.assert_array_equal(brownian, repeated)
                np.testing.assert_allclose(brownian[(count + 1)//2:],
                                           -brownian[:count//2], atol=1e-15)

    def test_disabling_antithetics_preserves_independent_draws(self):
        shocks = np.random.default_rng(42).standard_normal((7, 2, 2))
        generated = prepare_brownians([0.2, 0.1], 7, antithetic=False)
        explicit = prepare_brownians([0.2, 0.1], 7, shocks=shocks)
        for actual, expected in zip(generated, explicit):
            np.testing.assert_array_equal(actual, expected)

    def test_invalid_inputs(self):
        for kwargs in (dict(n_paths=0), dict(correlation=1.1),
                       dict(n_paths=2, shocks=np.zeros((3, 1, 2)))):
            with self.assertRaises(ValueError):
                prepare_brownians([0.1], **kwargs)
        with self.assertRaises(ValueError):
            prepare_brownians([-0.1])

    def test_strike_solver_prepares_brownians_once(self):
        day = pd.Timestamp("2020-01-06")
        smile = {"K": [20., 100.], "IV": [0.3, 0.3]}
        smiles = {c: {day: smile} for c in ("A", "B")}
        future = pd.DataFrame({"future_ticker": ["A", "B"]})
        with patch("pricing.calculate_collar_strike.prepare_brownians",
                   wraps=prepare_brownians) as prepare:
            strike = calculate_collar_strike(60., 64., smiles, day, ("A", "B"),
                                             future, np.array([0.3, 0.1]), 70.,
                                             n_paths=1000)
        self.assertEqual(prepare.call_count, 1)
        self.assertTrue(0 < strike < 70)
