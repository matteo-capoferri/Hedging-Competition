import unittest

import numpy as np
from experiments.incremental_hedging.optimization import integer_overlay, null_space, residual_asian_strike
from experiments.vega_overlay.coordinates import black_vega_delta


class IncrementalRiskTest(unittest.TestCase):
    def test_put_call_synthetic_has_identical_vega_and_one_delta(self):
        vc,dc=black_vega_delta(60.,62.,.6,.32,True)
        vp,dp=black_vega_delta(60.,62.,.6,.32,False)
        self.assertAlmostEqual(vc,vp)
        self.assertAlmostEqual(dc-dp,1.)

    def test_asian_reweighting_exact_for_both_sides(self):
        observed=np.array([32.,63.])
        future=np.array([52.,56.,68.])
        for k in (38.,51.,72.):
            r=residual_asian_strike(k,observed,len(future))
            mean=(observed.sum()+future.sum())/(len(observed)+len(future))
            for sign in (-1,1):
                direct=max(sign*(mean-k),0.)
                remaining=3/5*max(sign*(future.mean()-r),0.)
                self.assertAlmostEqual(direct,remaining)

    def test_integer_null_preserves_both_future_factors(self):
        a=np.array([[1000.,1000.,0.],[0.,0.,500.]])
        v=np.array([[50.,0.,0.],[0.,50.,50.]])
        q0=np.array([10,10,10])
        x,rank,ideal=integer_overlay(a,v,np.array([600.,-600.]),q0,q0,np.zeros(3),1e-6)
        np.testing.assert_array_equal(x,[-2,2,0])
        np.testing.assert_allclose(a@x,0.)
        self.assertEqual(rank,2)
        self.assertLess(ideal,1e-10)

    def test_continuous_null_does_not_imply_nonzero_integer_solution(self):
        a=np.array([[1000.,np.sqrt(2)*1000],[0.,0.]])
        basis,rank=null_space(a)
        np.testing.assert_allclose(a@basis,0.,atol=1e-9)
        self.assertEqual(rank,1)
        q=np.array([8,12])
        x,*_=integer_overlay(a,np.eye(2),np.array([100.,-100.]),q,q,np.zeros(2),1e-6)
        np.testing.assert_array_equal(x,[0,0])

    def test_cost_can_make_the_baseline_optimal(self):
        a=np.zeros((2,1))
        q=np.array([9])
        x,*_=integer_overlay(a,np.array([[100.]]),np.array([200.]),q,q,np.array([1000.]),0.)
        np.testing.assert_array_equal(x,[0])

