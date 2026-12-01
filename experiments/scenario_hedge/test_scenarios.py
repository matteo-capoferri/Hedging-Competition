import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from backtest.run_backtest_leg_hedging import run_backtest_leg_hedging
from backtest.backtesting import evaluate_collar
from config import TRAIN
from dataclasses import replace
from preprocessing.build_calendar import build_calendar, fixing_schedule
from .experiment import (ScenarioFailure, ScenarioHedge, Settings, choose_quantities,
                         collar_changes, gaussian_grid, market_scenarios, run_experiment)


class ScenarioTests(unittest.TestCase):
    def test_quadrature_preserves_covariance(self):
        a = np.array([[1.,0.,0.,0.],[.6,.8,0.,0.],[.2,.1,.3,0.],[.2,0.,.1,.5]])
        covariance = a @ a.T
        shocks, weights = gaussian_grid(covariance)
        self.assertAlmostEqual(weights.sum(),1.)
        np.testing.assert_allclose(weights @ shocks, 0., atol=1e-14)
        np.testing.assert_allclose(shocks.T @ (weights[:,None]*shocks), covariance, atol=1e-14)

    def test_optimizer_respects_bounds_fixed_positions_and_integer_lots(self):
        base = np.array([10.,-7.])
        q = choose_quantities(base, np.array([8.,-7.]), np.array([12.,-7.]),
            lambda x: np.array([x[0]-20.,20.-x[0]]), lambda x: 0.,
            np.array([.5,.5]),np.ones(2),.1)
        np.testing.assert_array_equal(q,[12.,-7.])
        self.assertTrue(np.equal(q,np.round(q)).all())

    def test_cost_penalty_and_gbm_anchor_limit_trading(self):
        base = np.array([10.])
        def solve(penalty, spread):
            return choose_quantities(base, np.array([0.]), np.array([20.]),
                lambda q: np.array([q[0]-15.,15.-q[0]]), lambda q: spread*abs(q[0]-10.),
                np.array([.5,.5]), np.ones(1), penalty)[0]
        self.assertGreater(solve(.1,0.),10.)
        self.assertEqual(solve(100.,0.),10.)
        self.assertEqual(solve(.1,100.),10.)

    def market(self):
        dates = pd.bdate_range('2020-01-01',periods=30)
        rng = np.random.default_rng(3)
        spot = pd.DataFrame({'settlement': np.exp(rng.normal(0,.01,60).cumsum())*60},
            index=pd.MultiIndex.from_product([dates,('A','B')]))
        smiles = {c:{t:{'K':[10.,100.], 'IV':[v,v]} for t,v in
                    zip(dates,.3*np.exp(rng.normal(0,.03,30).cumsum()))} for c in ('A','B')}
        return dict(today=dates[24], settings=dict(schedule=fixing_schedule(replace(TRAIN, contracts=('A','B')))), contracts=('A','B'),spot=spot,smiles=smiles)

    def test_scenarios_ignore_future_observations(self):
        day = self.market()
        before = market_scenarios(day,Settings())
        day['spot'].loc[day['spot'].index.get_level_values(0)>day['today'],'settlement'] = 1e9
        for history in day['smiles'].values():
            for date in history:
                if date > day['today']:
                    history[date]['IV'] = [5.,5.]
        after = market_scenarios(day,Settings())
        for a,b in zip(before[1:],after[1:]):
            np.testing.assert_array_equal(a,b)

    def test_missing_current_smile_and_short_history_fall_back(self):
        day = self.market()
        with self.assertRaisesRegex(ScenarioFailure,'insufficient_history'):
            market_scenarios(day,Settings(min_observations=29))
        del day['smiles']['A'][day['today']]
        with self.assertRaisesRegex(ScenarioFailure,'missing_current_atm'):
            market_scenarios(day,Settings())
        hedge = ScenarioHedge()
        day['target_vegas'] = {'put':1.,'call':-1.,'may':0.}
        with patch.object(hedge,'size',side_effect=ScenarioFailure('insufficient_history')):
            self.assertEqual(hedge(day),day['target_vegas'])
        self.assertEqual(hedge.records[-1]['reason'],'insufficient_history')

    def test_adapter_identity_and_delta_on_actual_holdings(self):
        dates = pd.DatetimeIndex(['2020-01-06'])
        spot = pd.DataFrame(dict(settlement=60.,bid=60.,ask=60.),
                            index=pd.MultiIndex.from_product([dates,('A','B')]))
        quotes = pd.DataFrame([dict(date=dates[0],option_ticker='put',actual_underlying_ticker='A',
            expiration=pd.Timestamp('2020-04-01'),strike=40.,option_type='Put',
            time_to_expiry_days=86,underlying_settlement=60.,settlement_price=4.,option_bid=3.9,option_ask=4.1)])
        legs = dict(put=dict(value=0.,deltas=np.array([-.3,0.]),vegas=np.array([2.,0.]),strike=40.),
                    call=dict(value=0.,deltas=np.zeros(2),vegas=np.zeros(2),strike=None))
        args = (dates,dict(contracts=('A','B'),DF=1.),spot,{},quotes)
        with patch('backtest.run_backtest_leg_hedging.collar_leg_sensitivities',return_value=legs), \
             patch('backtest.run_backtest_leg_hedging.select_option',return_value=None), \
             patch('backtest.run_backtest_leg_hedging.evaluate_option',return_value=(-.5,10.)):
            baseline = run_backtest_leg_hedging(*args)
            identity = run_experiment(lambda d:d['target_vegas'],*args)
            changed = run_experiment(lambda d:dict(d['target_vegas'],put=1.5),*args)
        pd.testing.assert_frame_equal(identity,baseline)
        self.assertEqual(changed.held_put_quantity.iloc[0],-150)
        self.assertEqual(changed.position_april.iloc[0],225)
        self.assertLess(changed.accounting_error.abs().max(),1e-6)
        self.assertNotIn('scenario_targets',run_backtest_leg_hedging.__globals__)

    def test_invalid_settings(self):
        for args in (dict(penalty=0),dict(max_deviation=1),dict(correlation_shrinkage=0)):
            with self.assertRaises(ValueError):
                Settings(**args)

    def test_next_day_pricing_includes_fixings_and_time_decay(self):
        contracts = ('A','B')
        schedule = fixing_schedule(replace(TRAIN, contracts=contracts))
        for today in (pd.Timestamp('2021-01-29'),pd.Timestamp('2021-02-24')):
            with self.subTest(today=today):
                horizon = today + pd.offsets.BDay(1)
                observed,_,_ = build_calendar(today,contracts,schedule)
                values = {(r.date,r.future_ticker):60. for r in observed.itertuples()}
                values.update({(today,'A'):60.,(today,'B'):62.})
                spot = pd.DataFrame({'settlement':list(values.values())},index=pd.MultiIndex.from_tuples(values))
                smiles = {c:{today:{'K':[10.,100.],'IV':[v,v]}} for c,v in zip(contracts,(.3,.35))}
                args = dict(schedule=schedule,contracts=contracts,Kp=58.,Kc=65.,DF=.99,correlation=.8)
                base = evaluate_collar(today,'mm',args,spot,smiles)[0]
                payment = pd.Timestamp('2021-02-26')
                day = dict(today=today,contracts=contracts,spot=spot,smiles=smiles,settings=args,
                           barrels=1000000,payment_date=payment,value=base)
                actual = collar_changes(day,horizon,np.array([60.,62.]),np.array([[64.,65.]]),np.ones((1,2)))[0]
                for c,f in zip(contracts,(64.,65.)):
                    spot.loc[(horizon,c),'settlement'] = f
                    smiles[c][horizon] = smiles[c][today]
                next_args = dict(args,DF=.99**((payment-horizon).days/(payment-today).days))
                expected = evaluate_collar(horizon,'mm',next_args,spot,smiles)[0]
                self.assertAlmostEqual(actual,1000000*(expected-base),places=6)

    def test_nonfinite_scenario_risk_is_rejected(self):
        with self.assertRaisesRegex(ScenarioFailure,'nonfinite_scenario_risk'):
            choose_quantities(np.array([1.]),np.array([0.]),np.array([2.]),
                lambda q: np.array([np.nan]),lambda q:0.,np.ones(1),np.ones(1),1.)


if __name__ == '__main__':
    unittest.main()
