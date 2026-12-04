import unittest

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import ndtr

from experiments.vega_overlay.coordinates import black_vega_delta, quote_jacobian, smile_weights, vanilla_iv
from experiments.vega_overlay.policies import scale_to_budget


class VegaCoordinatesTests(unittest.TestCase):
    def test_linear_bucket_chain_and_flat_extrapolation(self):
        strikes=[40.,50.,70.]
        iv=[.35,.27,.25]
        np.testing.assert_allclose(smile_weights(strikes,iv,55.,"linear"),[0.,.75,.25])
        np.testing.assert_array_equal(smile_weights(strikes,iv,75.),[0.,0.,1.])

    def test_pchip_weights_match_price_bumps_and_parallel_vega(self):
        strikes=np.array([40.,50.,60.,70.,80.])
        iv=np.array([.35,.30,.28,.272,.289])
        k=54.
        w=smile_weights(strikes,iv,k)
        shift=np.array([2.,-3.,1.,-2.,4.])*1e-6
        price=lambda vols: PchipInterpolator(strikes,vols)(k)
        np.testing.assert_allclose(w@shift,(price(iv+shift)-price(iv-shift))/2,atol=1e-10)
        self.assertAlmostEqual(w.sum(),1.,places=7)

    def test_row_averaging_and_undiscounted_black_inverse(self):
        f=np.array([55.,55.]); k=np.array([50.,50.]); t=np.array([.7,.7]); iv=np.array([.3,.3])
        call=np.array([True,False])
        w=iv*np.sqrt(t); d=np.log(f/k)/w+w/2
        price=f*ndtr(d)-k*ndtr(d-w)-np.logical_not(call)*(f-k)
        np.testing.assert_allclose(vanilla_iv(f,k,t,price,call),iv,atol=1e-10)
        v,_=black_vega_delta(f,k,t,iv,call)
        q=quote_jacobian(np.array([1000.,1000.]),np.array([2,2]),v)
        np.testing.assert_allclose(q*v,[500.,500.])

    def test_size_cap_never_uses_more_than_the_current_baseline_budget(self):
        result=scale_to_budget({"a":16,"b":-22},11)
        self.assertLessEqual(sum(map(abs,result.values())),11)
        self.assertGreater(result["a"],0)
        self.assertLess(result["b"],0)

