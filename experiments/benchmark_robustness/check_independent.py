
"""Independent counterexamples and end-to-end invariants for the delivery."""
from dataclasses import replace
from math import erf, exp, log, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from . import submission
from .lifecycle import UnsupportedSettlement, contract_last_trade_dates, option_delivery
from .operational import run_pchip
from .audit_fixture import Scenario, build
from backtest.hedge import rebalance_future
from config import TEST, TRAIN
from models.black76 import black_76, implied_volatility
from models.estimate_delta_beta import estimate_delta_beta
from preprocessing.market_data import settlement_for
from preprocessing.sofr import prepare_sofr
from pricing.calculate_collar_strike_mm import calculate_collar_strike_mm
from pricing.make_collar_pricer_mm import make_collar_pricer_mm
from pricing.select_vols import select_vols
from sensitivities.price_deltas_vegas import price_deltas_vegas


class IndependentDelivery(unittest.TestCase):
    def test_calendar_from_listed_months(self):
        for config, first, roll, end, counts in (
            (TRAIN, "2021-02-01", "2021-02-25", "2021-02-26", [18, 2]),
            (TEST, "2022-10-03", "2022-10-28", "2022-10-31", [19, 2]),
        ):
            schedule = submission.annex_b(config)
            self.assertEqual(schedule.date.iloc[0], pd.Timestamp(first))
            self.assertEqual(schedule.date.iloc[-1], pd.Timestamp(end))
            self.assertEqual(schedule.date[schedule.future_ticker.eq(config.contracts[1])].iloc[0], pd.Timestamp(roll))
            self.assertEqual(schedule.future_ticker.value_counts().tolist(), counts)
        cases=pd.DataFrame({"actual_underlying_ticker":["COZ22","COF23","COG23","COH22","COF22"]})
        expiry=contract_last_trade_dates(None,{"marking_quotes":cases},TEST)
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
        self.assertEqual(price_deltas_vegas(days[-1],"mm",args,spot,{}),(-14.,0.,0.,0.,0.))

    def test_single_node_and_bad_smile(self):
        one={"K":[70.],"IV":[.27]}
        self.assertEqual(select_vols(1e40,70.,71.,72.,one,one),(.27,.27))
        with self.assertRaises(ValueError):
            select_vols(70.,70.,71.,72.,{"K":[66.,66.],"IV":[.2,.3]},one)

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
        self.assertRaises(ValueError,run_pchip,dates,{},None,None,None,mode="bad")
        opt=pd.Series(dict(expiration=dates[-1],actual_underlying_ticker="A",option_ticker="C",
                           option_type="Call",strike=70.))
        rows=pd.DataFrame(columns=["date","actual_underlying_ticker","option_ticker","settlement_price"])
        with self.assertRaisesRegex(UnsupportedSettlement,"Missing A settlement"):
            option_delivery(opt,1,pd.DataFrame(),rows)

    def test_missing_smile_and_first_fixing(self):
        args,kw,_,_,_=build(Scenario("minimum",sessions=21),718)
        dates,settings,spot,smiles,quotes=args
        # First day has a live collar but no eligible smile on any date.
        with self.assertRaisesRegex(ValueError,"smile disponibile"):
            run_pchip(dates[:1],settings,spot,{},quotes,liquidate=False)
        out=run_pchip(dates[:1],settings,spot,smiles,quotes,liquidate=False)
        self.assertEqual(len(out),1)
        self.assertTrue(np.isfinite(out.hedged_pnl).all())

    def test_futures_depth_caps_changes_not_inventory(self):
        args,kw,_,_,_=build(Scenario("minimum",sessions=21),718)
        dates,settings,*_=args
        ticker=settings["contracts"][1]
        cap={(day,ticker):1 for day in dates}
        out=run_pchip(*args,**kw,future_capacity=cap)
        self.assertLessEqual(out.second.diff().fillna(out.second.iloc[0]).abs().max(),1)
        self.assertTrue(out.future_orders_blocked.gt(0).any())


if __name__=="__main__":
    unittest.main()

