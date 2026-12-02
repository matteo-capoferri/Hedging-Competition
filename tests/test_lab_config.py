from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from backtest.backtesting import evaluate_collar
from config import TRAIN, TEST, add_data_args, selected_config
from main import load_market
from preprocessing.build_calendar import build_calendar, fixing_schedule, ice_sessions
from preprocessing.sofr import prepare_sofr


class LabConfigTests(unittest.TestCase):
    def test_only_final_fixing_uses_second_future(self):
        for config, first, roll, last, count in [
            (TRAIN, "2021-02-01", "2021-02-26", "2021-02-26", 20),
            (TEST, "2022-10-03", "2022-10-31", "2022-10-31", 21),
        ]:
            schedule = fixing_schedule(config)
            expected = pd.bdate_range(first, last)
            self.assertEqual(len(expected), count)
            self.assertEqual(schedule.date.tolist(), list(expected))
            self.assertEqual(schedule.future_ticker.tolist(), [
                config.contracts[int(day >= pd.Timestamp(roll))] for day in expected])
            self.assertEqual(schedule.future_ticker.eq(config.contracts[1]).sum(), 1)
            observed, future, steps = build_calendar(pd.Timestamp(last), config.contracts, schedule)
            self.assertEqual(len(observed), count)
            self.assertTrue(future.empty)
            self.assertEqual(len(steps), 0)

    def test_future_prices_cannot_change_today(self):
        schedule = fixing_schedule(TEST)
        day = pd.Timestamp("2022-10-25")
        index = pd.MultiIndex.from_product([schedule.date, TEST.contracts])
        spot = pd.DataFrame({"settlement": 72.}, index=index)
        smile = {"K": [55., 85.], "IV": [.35, .29]}
        smiles = {c: {d: smile.copy() for d in schedule.date} for c in TEST.contracts}
        args = dict(Kp=65., Kc=78., contracts=TEST.contracts, schedule=schedule, DF=.997)
        value, delta, vega = evaluate_collar(day, "mm", args, spot, smiles)
        spot.loc[index.get_level_values(0) > day] = 900.
        for history in smiles.values():
            for d in schedule.date[schedule.date > day]:
                history[d]["IV"] = [2., 3.]
        new_value, new_delta, new_vega = evaluate_collar(day, "mm", args, spot, smiles)
        np.testing.assert_equal((value, *delta, *vega), (new_value, *new_delta, *new_vega))

    def test_test_paths_and_last_fixing(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            parser = ArgumentParser()
            add_data_args(parser)
            config = selected_config(parser.parse_args([
                "--config", "test", "--parquet", str(root / "q.parquet"),
                "--excel", str(root / "f.xlsx"), "--sofr", str(root / "r.csv")]))
            days = ice_sessions(TEST.emission_date, pd.Timestamp("2022-10-31"))
            future_day = pd.Timestamp("2022-12-22")
            market_days = days.union([future_day])
            first, second = TEST.contracts
            front = pd.DataFrame(dict(date=market_days, settlement=70., bid=69.9, ask=70.1))
            front.to_excel(config.excel, sheet_name=first, index=False)
            # Issue-day smiles, subsequent settlements and an extra December market row.
            frames = []
            for ticker, dates in [(first, days[:1]), (second, market_days)]:
                frames.append(pd.DataFrame(dict(date=dates, option_ticker=ticker + "-call",
                    actual_underlying_ticker=ticker, expiration=future_day, strike=75.,
                    option_type="Call", settlement_price=4., underlying_settlement=70.,
                    time_to_expiry_days=(future_day - dates).days, option_bid=3.9,
                    option_ask=4.1, underlying_bid=69.9, underlying_ask=70.1)))
            pd.concat(frames).to_parquet(config.parquet, index=False)
            rates = pd.DataFrame(dict(observation_date=pd.bdate_range("2021-04-01", days[-1]), SOFR=1.))
            rates.to_csv(config.sofr, index=False)
            args, kwargs = load_market(config)
            self.assertEqual(args[0][0], TEST.emission_date)
            self.assertEqual(args[0][-1], kwargs["payment_date"])
            self.assertEqual(kwargs["payment_date"], pd.Timestamp("2022-10-31"))
            self.assertGreater(args[1]["Kp"], 0.)
            front.loc[front.date != days[-1]].to_excel(config.excel, sheet_name=first, index=False)
            with self.assertRaisesRegex(ValueError, "2022-10-31"):
                load_market(config)
            rates.loc[rates.observation_date != "2022-10-24"].to_csv(config.sofr, index=False)
            with self.assertRaisesRegex(ValueError, "2022-10-24"):
                prepare_sofr(config.sofr, days)
            with self.assertRaisesRegex(ValueError, "--parquet"):
                load_market(replace(config, parquet=None))
