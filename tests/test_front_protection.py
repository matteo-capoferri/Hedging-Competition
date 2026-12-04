import unittest

import numpy as np

from experiments.benchmark_robustness.protection import choose_front, economic_grid, expiry_delivery


class FrontProtectionTests(unittest.TestCase):
    def test_scenario_covariances_are_psd_and_marginals_match(self):
        f,iv,weights=economic_grid(np.array([50.,52.]))
        shocks=np.column_stack([f,iv])
        for p in weights:
            np.testing.assert_allclose(p.sum(),1.)
            np.testing.assert_allclose(p@shocks,0.,atol=1e-14)
            sigma=(shocks*p[:,None]).T@shocks
            self.assertGreaterEqual(np.linalg.eigvalsh(sigma).min(),-1e-12)
        np.testing.assert_allclose(weights@(shocks**2),np.tile(weights[0]@(shocks**2),(3,1)))

    def test_flat_and_expensive_book_remain_at_zero(self):
        f,iv,w=economic_grid(np.array([50.,52.]))
        unit=1000*f[:,0]
        self.assertEqual(choose_front(np.zeros(6),unit,w,0,50.,50.02,1000,2,2.)[0],0)
        self.assertEqual(choose_front(unit,unit,w,0,49.,51.,1000,2,2.)[0],0)

    def test_direction_lot_cap_and_quote_unavailability(self):
        f,iv,w=economic_grid(np.array([50.,52.]))
        unit=1000*f[:,0]
        self.assertEqual(choose_front(5*unit,unit,w,0,49.99,50.01,1000,2,2.)[0],-2)
        self.assertEqual(choose_front(5*unit,unit,w,-2,np.nan,50.01,1000,2,2.)[0],-2)

    def test_exercise_transfers_signed_future_lots(self):
        self.assertEqual(expiry_delivery(7,"Call",50.,50.01),7)
        self.assertEqual(expiry_delivery(-7,"Put",50.,49.99),7)
        self.assertEqual(expiry_delivery(7,"Put",50.,49.999),0)

