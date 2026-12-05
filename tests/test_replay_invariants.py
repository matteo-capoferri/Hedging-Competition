
"""Independent numerical checks and replay boundary cases."""
from math import erf, exp, log, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from backtest.hedge import rebalance_future
from config import TEST
from backtest.lifecycle import UnsupportedSettlement, contract_last_trade_dates, option_delivery
from backtest.operational import run_pchip
from models.black76 import black_76, implied_volatility
from models.estimate_delta_beta import estimate_delta_beta
from preprocessing.market_data import settlement_for
from preprocessing.sofr import prepare_sofr
from pricing.calculate_collar_strike_mm import calculate_collar_strike_mm
from pricing.make_collar_pricer_mm import make_collar_pricer_mm
from pricing.select_vols import select_vols, smile_vol
from reporting.smile_audit import audit_smiles
from sensitivities.collar_leg_sensitivities import price_deltas_vegas


class ReplayInvariantTests(unittest.TestCase):
    def test_last_trade_dates_from_listed_months(self):
        cases = pd.DataFrame({"actual_underlying_ticker": ["COZ22", "COF23", "COG23", "COH22", "COF22"]})
        expiry = contract_last_trade_dates(cases, TEST)
        self.assertEqual(expiry["COF23"],pd.Timestamp("2022-11-30"))
        self.assertEqual(expiry["COG23"],pd.Timestamp("2022-12-29"))
        self.assertEqual(expiry["COH22"],pd.Timestamp("2022-01-31"))
        self.assertEqual(expiry["COF22"],pd.Timestamp("2021-11-30"))

    def test_no_fixed_upper_bracket_for_valid_zero_cost(self):
        d=pd.Timestamp("2021-04-06")
        curves={c:{d:{"K":[100.],"IV":[0.]}} for c in TEST.contracts}
        future=pd.DataFrame({"future_ticker":list(TEST.contracts)})
        # Average is 115; call is worth 37, so the put strike must be 152.
        strike=calculate_collar_strike_mm(114.,116.,curves,d,TEST.contracts,future,
                                        np.array([1.3,.01]),78.,correlation=.9)
        self.assertAlmostEqual(strike,152.,places=9)

    def test_black_inversion_for_short_dated_high_annual_vol(self):
        normal=lambda x:(1.+erf(x/sqrt(2.)))/2.
        f,k,t,s=75.,75.,1./365,8.
        value=f*(2*normal(.5*s*sqrt(t))-1.)
        self.assertAlmostEqual(implied_volatility(f,k,t,value,"Call"),s,places=11)
        self.assertEqual(black_76(100.,0.,.5,.4,"Call"),100.)
        self.assertEqual(black_76(0.,100.,.5,.4,"Put"),100.)
        for inputs in ((75.,75.,float("nan"),.2,"Call"),(75.,75.,-.5,.2,"Call"),
                       (75.,75.,.5,.2,"Error")):
            with self.assertRaises(ValueError):
                black_76(*inputs)

    def test_moments_two_dates_two_correlated_futures(self):
        prices=np.array([80.,100.])
        rho, u, v, vol1, vol2=.8,.5,.75,.3,.45
        strike=90.
        variance=(80**2*(exp(vol1**2*u)-1) + 100**2*(exp(vol2**2*v)-1)
                  + 2*80*100*(exp(rho*vol1*vol2*u)-1))/4
        sd=sqrt(log(1+variance/90.**2))
        expected=.97*90.*erf(sd/(2*sqrt(2.)))
        value=make_collar_pricer_mm(np.array([]),np.array([True,False]),np.array([u,v-u]),
                                   (80.,{"K":[80.],"IV":[vol1]}),(100.,{"K":[100.],"IV":[vol2]}),
                                   dict(Kp=0.,Kc=strike,DF=.97,correlation=rho))
        self.assertAlmostEqual(value(*prices),-expected,places=12)

    def test_terminal_intrinsic_ignores_same_day_forwards_and_smiles(self):
        days=pd.to_datetime(["2022-10-28","2022-10-31"])
        future=("A","B")
        schedule=pd.DataFrame({"date":days,"future_ticker":future})
        spot=pd.DataFrame({"settlement":[91.,93.,400.]},
                  index=pd.MultiIndex.from_tuples([(days[0],"A"),(days[1],"B"),(days[1],"A")]))
        args=dict(contracts=future,schedule=schedule,Kp=70.,Kc=78.,DF=1.)
        self.assertEqual(price_deltas_vegas(days[-1], args, spot, {}), (-14., 0., 0., 0., 0.))

    def test_single_node_and_bad_smile(self):
        one={"K":[70.],"IV":[.27]}
        self.assertEqual(select_vols(1e40,70.,71.,72.,one,one),(.27,.27))
        with self.assertRaises(ValueError):
            select_vols(70.,70.,71.,72.,{"K":[66.,66.],"IV":[.2,.3]},one)

    def test_pchip_tails_extend_only_one_gap_and_preserve_interior(self):
        smile = {"K": [50., 60., 70.], "IV": [.2, .3, .4]}
        self.assertAlmostEqual(smile_vol(65., smile, "pchip"), smile_vol(65., smile, "flat"))
        self.assertAlmostEqual(smile_vol(45., smile, "pchip"), .15)
        self.assertAlmostEqual(smile_vol(75., smile, "pchip"), .45)
        self.assertAlmostEqual(smile_vol(200., smile, "pchip"), .50)
        self.assertAlmostEqual(smile_vol(1., {"K": [50., 60.], "IV": [.1, .4]}, "pchip"), .1)

    def test_edge_audit_scores_the_same_withheld_nodes_for_both_policies(self):
        day = pd.Timestamp("2020-01-06")
        smile = {"K": [50., 60., 70.], "IV": [.2, .3, .4]}
        audit = audit_smiles({"A": {day: smile}}, pd.DatetimeIndex([day]))
        self.assertEqual(audit["observations"], 2)
        self.assertAlmostEqual(audit["flat"]["mae_iv_points"], 10.)
        self.assertAlmostEqual(audit["pchip"]["rmse_iv_points"], 0.)

    def test_valid_side_and_crossed_sides(self):
        for bid,ask,change,pos,pnl in ((50.,np.nan,-2,-2,-2000.),(np.nan,52.,2,2,-2000.),
               (52.,50.,2,0,0.),(51.,51.,2,2,0.),(49.,80.,2,2,-58000.),
               (float("inf"),np.nan,-2,0,0.),(-1.,np.nan,-2,0,0.)):
            self.assertEqual(rebalance_future(0,change,bid,ask,51.),(pos,pnl))

    def test_sofr_last_observation_not_yet_published(self):
        days=pd.to_datetime(["2021-02-11","2021-02-12","2021-02-15","2021-02-16"])
        rates=pd.DataFrame({"observation_date":["2021-02-10","2021-02-11","2021-02-12"],
                            "SOFR":[1.23,1.8,2.1]})
        with TemporaryDirectory() as temp:
            path=Path(temp)/"sofr.csv"
            rates.to_csv(path,index=False)
            result=prepare_sofr(path,days)
            self.assertAlmostEqual(result.known_rate.iloc[-1],.021)
            self.assertAlmostEqual(result.known_rate.loc[days[2]],.018)
            self.assertAlmostEqual(result.cash_growth.loc[days[2]],1+.021*3/360)
            self.assertAlmostEqual(result.cash_growth.iloc[-1],(1+.021*4/360)/(1+.021*3/360))
            rates.iloc[[0,2]].to_csv(path,index=False)
            with self.assertRaisesRegex(ValueError,"missing SOFR observation"):
                prepare_sofr(path,days)

    def test_invalid_futures_data_and_regression(self):
        day=pd.Timestamp("2020-03-16")
        base=dict(date=day,future_ticker="A",bid=20.,ask=21.)
        conflicting=pd.DataFrame([dict(base,settlement=20.),dict(base,settlement=21.)])
        with self.assertRaisesRegex(ValueError,"conflicting settlement"):
            settlement_for(conflicting)
        dates=pd.bdate_range(end=day,periods=25)
        spot=pd.DataFrame({"settlement":np.repeat(np.arange(25),2)+30.},
                          index=pd.MultiIndex.from_product([dates,("A","B")]))
        proxy=pd.DataFrame({"date":dates,"underlying_settlement":np.arange(25)+80.,
                            "actual_underlying_ticker":"P"})
        self.assertIsNone(estimate_delta_beta(day,"P",("A","B"),spot,proxy))

    def test_reject_bad_dates_and_missing_expiry_settlement(self):
        dates=pd.to_datetime(["2020-03-16","2020-03-13"])
        with self.assertRaisesRegex(ValueError,"chronological"):
            run_pchip(dates,{},None,None,None)
        opt=pd.Series(dict(expiration=dates[-1],actual_underlying_ticker="A",option_ticker="C",
                           option_type="Call",strike=70.))
        rows=pd.DataFrame(columns=["date","actual_underlying_ticker","option_ticker","settlement_price"])
        with self.assertRaisesRegex(UnsupportedSettlement,"Missing A settlement"):
            option_delivery(opt,1,pd.DataFrame(),rows)

    def test_missing_smile_and_first_fixing(self):
        dates = pd.bdate_range("2020-01-06", periods=3)
        contracts = ("A", "B")
        schedule = pd.DataFrame({"date": dates[1:], "future_ticker": contracts})
        settings = dict(contracts=contracts, schedule=schedule, Kp=56., Kc=65.)
        spot = pd.DataFrame(dict(settlement=60., bid=59.9, ask=60.1),
                            index=pd.MultiIndex.from_product([dates[:1], contracts]))
        smiles = {contract: {dates[0]: {"K": [60.], "IV": [.3]}} for contract in contracts}
        quotes = pd.DataFrame([dict(date=dates[0], option_ticker=contract + "C", option_type="Call",
                                    actual_underlying_ticker=contract, expiration=pd.Timestamp("2020-04-01"),
                                    underlying_settlement=60., time_to_expiry_days=86, strike=65.,
                                    settlement_price=4., option_bid=3.9, option_ask=4.1)
                               for contract in contracts])
        with self.assertRaisesRegex(ValueError, "smile disponibile"):
            run_pchip(dates[:1], settings, spot, {}, quotes, liquidate=False)
        result = run_pchip(dates[:1], settings, spot, smiles, quotes, liquidate=False)
        self.assertEqual(len(result), 1)
        self.assertTrue(np.isfinite(result.hedged_pnl).all())

