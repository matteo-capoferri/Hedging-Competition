"""Test indipendenti dal dataset: python -m unittest experiments.nig.test_nig -v."""
from dataclasses import replace
from config import TRAIN
from preprocessing.build_calendar import fixing_schedule
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import norminvgauss

from experiments.nig.engine import NIGHedge, collar_samples, run_with_nig
from experiments.nig.model import (NIGFailure, Settings, brownian_correlation, calibrate,
    calibration_data, cumulant, mean_and_se, parameters, simulate_factors, vanilla_prices)
from models.black76 import black_76, implied_volatility


def encode(sigma=(.3, .32), theta=(-.15, -.12), kappa=.2):
    sigma, theta = np.array(sigma), np.array(theta)
    return np.r_[np.log(sigma), np.log(kappa), np.log(1-2*kappa*theta-kappa*sigma**2)]


def synthetic_data(x):
    data = []
    for i, future in enumerate((60., 62.)):
        strikes = np.linspace(.65*future, 1.4*future, 13)
        kinds = np.where(strikes < future, 'Put', 'Call')
        times = np.full(len(strikes), .8)
        prices = vanilla_prices(future, strikes, times, kinds, x, i, nodes=384, cutoff=320.)
        ivs = [implied_volatility(future, k, t, p, kind) for k, t, p, kind in zip(strikes, times, prices, kinds)]
        data.append(dict(future=future, strike=strikes, time=times, kind=kinds,
                         price=prices, spread=np.full(len(strikes), .1), iv=np.array(ivs)))
    return data


class NIGTests(unittest.TestCase):
    def setUp(self):
        self.x = encode()
        self.settings = Settings(paths=65536)
        self.today = pd.Timestamp('2021-01-15')
        self.args = dict(schedule=fixing_schedule(replace(TRAIN, contracts=('A','B'))),
                         contracts=('A', 'B'), Kp=55., Kc=65., correlation=.8, DF=.99)
        self.spot = pd.DataFrame({'settlement': [60., 62.]},
            index=pd.MultiIndex.from_product([[self.today], ['A', 'B']]))

    def test_fourier_matches_scipy_nig_tail_integrals(self):
        sigma, theta, kappa = parameters(self.x)
        t, f = .7, 60.
        beta = theta[0]/sigma[0]**2
        alpha = np.sqrt(beta**2 + 1/(kappa*sigma[0]**2))
        delta = sigma[0]*t/np.sqrt(kappa)
        loc = -t*cumulant(1., sigma[0], theta[0], kappa)
        original = norminvgauss(alpha*delta, beta*delta, loc=loc, scale=delta)
        tilted = norminvgauss(alpha*delta, (beta+1)*delta, loc=loc, scale=delta)
        strikes = np.array([40., 60., 85.])
        expected = f*tilted.sf(np.log(strikes/f))-strikes*original.sf(np.log(strikes/f))
        actual = vanilla_prices(f, strikes, np.full(3,t), 'Call', self.x, 0)
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=0)
        puts = vanilla_prices(f, strikes, np.full(3,t), 'Put', self.x, 0)
        np.testing.assert_allclose(actual-puts, f-strikes, atol=1e-12)

    def test_small_kappa_converges_to_black(self):
        x = encode(kappa=1e-6)
        actual = vanilla_prices(60., [60.], [.8], ['Call'], x, 0)[0]
        self.assertAlmostEqual(actual, black_76(60.,60.,.8,.3,'Call'), places=4)

    def test_calibration_recovers_synthetic_prices(self):
        data = synthetic_data(self.x)
        fitted, _ = calibrate(data, self.settings)
        for i,d in enumerate(data):
            np.testing.assert_allclose(vanilla_prices(d['future'],d['strike'],d['time'],d['kind'],fitted,i),
                                       d['price'], atol=1e-4, rtol=0)

    def test_simulation_martingale_and_vanilla(self):
        factors = simulate_factors(self.x, [.2,.3], .8, self.settings)
        means, se = mean_and_se(factors)
        self.assertTrue(np.all(abs(means-1) < 5*se))
        samples = np.maximum(60*factors[:,-1,0]-60,0)
        mean, error = mean_and_se(samples)
        exact = vanilla_prices(60.,[60.],[.5],['Call'],self.x,0)[0]
        self.assertLess(abs(mean-exact), 5*error)

    def test_pathwise_delta_matches_common_random_bump(self):
        payoffs, deltas = collar_samples(self.today,self.args,self.spot,self.x,self.settings)
        for i,c in enumerate(self.args['contracts']):
            bumped = self.spot.copy()
            bumped.loc[(self.today,c),'settlement'] += .0001
            other,_ = collar_samples(self.today,self.args,bumped,self.x,self.settings)
            np.testing.assert_allclose((other-payoffs).mean(axis=0)/.0001,
                                       deltas.mean(axis=0)[:,i], atol=1e-4)

    def test_rejects_incompatible_dependence_and_infinite_variance(self):
        with self.assertRaisesRegex(NIGFailure, 'incompatible_dependence'):
            brownian_correlation(encode(theta=(1.,-1.),kappa=.2), .99)
        with self.assertRaisesRegex(NIGFailure, 'infinite_second_moment'):
            collar_samples(self.today,self.args,self.spot,encode(sigma=(1.,1.),theta=(-.1,-.1),kappa=.8),self.settings)

    def test_current_quotes_only_and_invalid_spread(self):
        rows = [dict(date=self.today,actual_underlying_ticker=c,strike=k,option_type='Call',
                     expiration=self.today+pd.Timedelta(days=100),settlement_price=2.,option_bid=1.9,option_ask=2.1)
                for c in ('A','B') for k in (65.,70.,75.,80.,85.)]
        quotes = pd.DataFrame(rows)
        future = quotes.assign(date=self.today+pd.Timedelta(days=1),settlement_price=1e9)
        data = calibration_data(self.today,('A','B'),pd.concat([quotes,future]),self.spot,self.settings)
        self.assertEqual(len(data[0]['price']),5)
        quotes.loc[0,'option_ask'] = np.nan
        with self.assertRaisesRegex(NIGFailure,'invalid_calibration_quotes'):
            calibration_data(self.today,('A','B'),quotes,self.spot,self.settings)
        with self.assertRaisesRegex(NIGFailure,'insufficient_current_smile'):
            calibration_data(self.today,('A','B'),future,self.spot,self.settings)

    def test_failed_bump_falls_back_atomically_and_retries_next_day(self):
        baseline = {n:dict(value=0.,deltas=np.zeros(2),vegas=np.zeros(2),strike=60.) for n in ('put','call')}
        hedge = NIGHedge(pd.DataFrame(),self.settings)
        with patch('experiments.nig.engine.collar_leg_sensitivities',return_value=baseline), \
             patch('experiments.nig.engine.calibration_data',return_value=synthetic_data(self.x)), \
             patch('experiments.nig.engine.calibrate',side_effect=[(self.x,0.),NIGFailure('bump_failed')]):
            actual = hedge(self.today,self.args,self.spot,{})
        self.assertIs(actual,baseline)
        np.testing.assert_array_equal(actual['put']['deltas'],[0.,0.])
        self.assertIsNone(hedge.previous)
        self.assertEqual(hedge.records[-1]['reason'],'bump_failed')
        with patch('experiments.nig.engine.collar_leg_sensitivities',return_value=baseline), \
             patch('experiments.nig.engine.calibration_data',return_value=synthetic_data(self.x)), \
             patch('experiments.nig.engine.calibrate',return_value=(self.x,0.)):
            hedge(self.today,self.args,self.spot,{})
        self.assertEqual(hedge.records[-1]['model'],'NIG')

    def test_adapter_keeps_original_function_globals(self):
        from backtest.run_backtest_leg_hedging import run_backtest_leg_hedging
        original = run_backtest_leg_hedging.__globals__['collar_leg_sensitivities']
        with self.assertRaises(ValueError):
            run_with_nig(lambda *a: None, [], {}, None, None, None)
        self.assertIs(run_backtest_leg_hedging.__globals__['collar_leg_sensitivities'],original)

    def test_numerical_failure_falls_back_but_programming_error_propagates(self):
        baseline = {'put': {}, 'call': {}}
        for error in (NIGFailure('noisy_greeks'), FloatingPointError('overflow')):
            with self.subTest(error=error), \
                 patch('experiments.nig.engine.collar_leg_sensitivities',return_value=baseline), \
                 patch('experiments.nig.engine.calibration_data',side_effect=error):
                hedge = NIGHedge(pd.DataFrame())
                self.assertIs(hedge(self.today,self.args,self.spot,{}), baseline)
                self.assertEqual(hedge.records[-1]['model'],'GBM')
        with patch('experiments.nig.engine.collar_leg_sensitivities',return_value=baseline), \
             patch('experiments.nig.engine.calibration_data',side_effect=TypeError('bug')):
            with self.assertRaises(TypeError):
                NIGHedge(pd.DataFrame())(self.today,self.args,self.spot,{})

    def test_observed_fixings_and_settlement_do_not_require_calibration(self):
        day = pd.Timestamp('2021-02-25')
        observed = pd.bdate_range('2021-02-01','2021-02-24')
        index = [(t,'A') for t in observed] + [(day,'A'),(day,'B')]
        spot = pd.DataFrame({'settlement':60.}, index=pd.MultiIndex.from_tuples(index))
        _, deltas = collar_samples(day,self.args,spot,self.x,self.settings)
        np.testing.assert_array_equal(deltas[:,:,0],0.)
        baseline = {'put': {}, 'call': {}}
        with patch('experiments.nig.engine.collar_leg_sensitivities',return_value=baseline), \
             patch('experiments.nig.engine.calibration_data') as calibration:
            hedge = NIGHedge(pd.DataFrame())
            self.assertIs(hedge(pd.Timestamp('2021-02-26'),self.args,spot,{}),baseline)
            calibration.assert_not_called()
            self.assertEqual(hedge.records[-1]['reason'],'settled')

    def test_invalid_settings_fail_before_backtest(self):
        for settings in (dict(paths=3),dict(vol_bump=0),dict(vega_se_limit=np.nan)):
            with self.assertRaises(ValueError):
                Settings(**settings)


if __name__ == '__main__':
    unittest.main()
