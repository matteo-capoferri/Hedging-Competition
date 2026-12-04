"""Reproduce the operational comparison on independent, sequential synthetic tapes."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import argparse
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from . import submission
from .operational import run_pchip
from models.black76 import black_76


@dataclass(frozen=True)
class Scenario:
    name: str
    sessions: int = 72
    lost: float = 0.
    early: bool = False
    blackout: bool = False
    wider: bool = False
    extreme: bool = False
    substitute: bool = False
    positive_iv: bool = False


SCENARIOS = (
    Scenario("ordinary"),
    Scenario("loss_25", lost=.25),
    Scenario("loss_50", lost=.50),
    Scenario("loss_100", lost=1.),
    Scenario("same_future_substitutes", lost=1., substitute=True),
    Scenario("expiry_blocked_roll", early=True),
    Scenario("expiry_option_and_future_blackout", early=True, blackout=True),
    Scenario("wide_spread_joint_shocks_extreme", early=True, wider=True, extreme=True),
    Scenario("longer_expiry_and_blackout", sessions=243, early=True, blackout=True),
    Scenario("longer_high_correlation_price_iv", sessions=243, early=True, wider=True, positive_iv=True),
)


def build(scenario, seed):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2005-01-03", periods=scenario.sessions)
    futures = ("SYN1", "SYN2")
    fixing = pd.DataFrame(dict(date=dates[-20:], future_ticker=[futures[0]]*18+[futures[1]]*2))
    args = dict(contracts=futures, schedule=fixing, Kp=64., Kc=73., allow_proxies=False)
    end = dates[-1]
    expiries = [end + pd.Timedelta(days=12)]
    start = int(scenario.sessions * .40)
    roll = int(scenario.sessions * .65)
    dim = 1. if scenario.positive_iv else -1.
    if scenario.early:
        expiries.insert(0, dates[roll])
        start = roll - 24
    half = .09 if scenario.wider else .025
    growth_days = pd.Series(dates, index=dates).diff().dt.days.fillna(0)
    sofr = pd.DataFrame(dict(known_rate=.035, cash_growth=1+.035*growth_days/360), index=dates)
    drivers = rng.normal(size=(len(dates), 3))
    forward = 69. + np.cumsum(.39*drivers[:, 0])
    basis = 1. + .24*drivers[:, 1]
    if scenario.early:
        # A joint move around the liquidity window, different from the one used
        # in the decision grid; the old option becomes materially ITM.
        index = np.arange(len(dates))
        forward += 5. * np.clip((index-start)/max(1, roll-start), 0, 1)
        basis += np.where((index >= roll-2) & (index <= roll+3), .9, 0)
    if scenario.extreme:
        forward += np.where(np.arange(len(dates)) >= start, 14., 0.)
    ivs = .28 + np.cumsum(.002*dim*drivers[:, 0]+.0015*drivers[:, 2])
    underlying, rows, caps = [], [], {}
    smiles = {contract: {} for contract in futures}
    strikes = np.arange(55., 85., 2.)
    for i, day in enumerate(dates):
        outage = start <= i <= (roll+4 if scenario.early else start+8)
        for j, contract in enumerate(futures):
            f = round(forward[i]+j*basis[i], 2)
            future_half = .12 if scenario.wider else .015
            blocked = scenario.blackout and roll-1 <= i <= roll+3
            underlying.append((day, contract, f, np.nan if blocked else f-future_half,
                                                 np.nan if blocked else f+future_half))
            vol = ivs[i] + (.11 if scenario.extreme and i >= start else 0)
            smile = np.maximum(.09, vol - .20 * np.log(strikes/f) + .09*np.log(strikes/f)**2)
            smiles[contract][day] = {"K": strikes, "IV": smile}
            for expiry in expiries:
                dt = (expiry-day).days
                if dt < 0:
                    continue
                for k, sigma in zip(strikes, smile):
                    for kind in ("Put", "Call"):
                        ticker = f"{contract}-{expiry.date()}-{kind}-{k:g}"
                        intrinsic = max(0., (1 if kind == "Call" else -1)*(f-k))
                        value = black_76(f, k, dt/365, sigma, kind) if dt else intrinsic
                        bid, ask = max(.001, value-half), max(.002, value+half)
                        if scenario.early and outage:
                            bid = ask = np.nan
                        # Partial liquidity only limits new and rebalance fills;
                        # cap the entire order when the book is initially opened.
                        if scenario.lost and i <= 8:
                            if scenario.substitute:
                                if k in (63., 65., 71., 73., 75.):
                                    bid = ask = np.nan
                            else:
                                # Actual fractional depth is set below relative to
                                # the normal book's simultaneous actionable target.
                                caps[day, ticker] = scenario.lost
                        rows.append(dict(date=day, option_ticker=ticker, expiration=expiry,
                            actual_underlying_ticker=contract, strike=k, option_type=kind,
                            settlement_price=value, underlying_settlement=f,
                            time_to_expiry_days=dt, option_bid=bid, option_ask=ask,
                            underlying_bid=f-future_half, underlying_ask=f+future_half))
    raw = pd.DataFrame(rows)
    # The reference universe can contain indicative quotes and published marks
    # when the actual execution venue has no actionable sides.
    eligible = raw.loc[raw.time_to_expiry_days.gt(0)].copy()
    eligible["option_bid"] = eligible.option_bid.fillna((eligible.settlement_price-half).clip(.001))
    eligible["option_ask"] = eligible.option_ask.fillna((eligible.settlement_price+half).clip(.002))
    spot = pd.DataFrame(underlying, columns=["date", "ticker", "settlement", "bid", "ask"]
                        ).set_index(["date", "ticker"])
    return (dates, args, spot, smiles, eligible), dict(
        sofr=sofr, payment_date=end, marking_quotes=raw, calibration_quotes=eligible), caps, start, roll


def metrics(tape):
    compromise = tape.compromised.to_numpy()
    recovered = sum(value.notna().sum() for key, value in tape.items() if key.endswith("_substitute"))
    return dict(n=len(tape), mse=float(np.mean(tape.hedged_pnl**2)),
                rmse=float(np.sqrt(np.mean(tape.hedged_pnl**2))),
                cost=float(-tape.execution_pnl.sum()-tape.option_execution_pnl.sum()),
                future_turnover=int(tape.futures_turnover.sum()), option_turnover=int(tape.option_turnover.sum()),
                max_front=int(tape.front.abs().max()), max_second=int(tape.second.abs().max()),
                compromised=int(compromise.sum()), accepted=int(tape.emergency_active.sum()),
                longest_emergency=int(tape.emergency_run.max()), recovery_fills=int(recovered),
                nonempty_clearing_days=int(tape.clearing_events.ne("[]").sum()),
                blocked=int(tape.future_orders_blocked.sum()),
                accounting=float(tape.accounting_error.abs().max()),
                terminal_positions=tape.futures_positions.iloc[-1],
                terminal_options=int(tape.open_options.iloc[-1]))


def scenario_metrics(tape, scenario, start, roll):
    window = tape.iloc[1:11] if scenario.lost else tape.iloc[max(1, start):roll+7]
    score = metrics(tape)
    score["mse_window"] = float(np.mean(window.hedged_pnl**2))
    missing = tape.missing_delta_front.abs().dropna()
    score["risk_lots_max"] = float(missing.max() / 1000) if len(missing) else None
    score["pre_roll_available"] = int(sum(
        (series == "available").sum() for col, series in tape.items() if col.endswith("_preventive_roll")))
    score["pre_roll_cost"] = float(sum(
        series.sum() for col, series in tape.items() if col.endswith("_preventive_cost")))
    return score


def run(scenario, seed, destination, modes=("normal", "cap2", "emergency")):
    warnings.filterwarnings("ignore", message=r".*: using filtered quote.*", category=RuntimeWarning)
    args, kwargs, caps, start, roll = build(scenario, seed)
    if caps:
        clean = run_pchip(*args, **kwargs)
        for date, ticker in caps:
            row = clean.loc[date]
            need = max([abs(row[f"target_{slot}_quantity"] or 0)
                        for slot in ("put", "call", "may_put", "may_call")
                        if row[f"target_{slot}_ticker"] == ticker] or [0])
            # Sizes are evaluated from the simultaneous reference order. No
            # future return is needed anywhere in the trading decision.
            # Cap cumulative fills so the intended loss persists all nine days.
            previous = clean.loc[:date].iloc[-2] if date != clean.index[0] else None
            last_need = 0 if previous is None else max([abs(previous[f"target_{s}_quantity"] or 0)
                        for s in ("put", "call", "may_put", "may_call")
                        if previous[f"target_{s}_ticker"] == ticker] or [0])
            caps[date, ticker] = max(0, int((1-scenario.lost)*need) - int((1-scenario.lost)*last_need))
    result = {}
    for mode in modes:
        tape = run_pchip(*args, **kwargs, mode=mode, order_capacity=caps, assess_roll=True)
        tape.to_csv(destination / f"{scenario.name}_{seed}_{mode}.csv")
        result[mode] = scenario_metrics(tape, scenario, start, roll)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-cap2", action="store_true")
    parser.add_argument("--only-mode", choices=("normal", "cap2", "emergency"))
    parser.add_argument("--output-dir", type=Path, default=Path("output/operational/dynamic"))
    args = parser.parse_args()
    destination = args.output_dir
    destination.mkdir(parents=True, exist_ok=True)
    summary = destination / "results.json"
    mode = args.only_mode or ("cap2" if args.refresh_cap2 else None)
    if mode and summary.is_file():
        try:
            results = json.loads(summary.read_text(encoding="utf-8"))
        except ValueError:
            results = {}
    else:
        results = {}
    modes = (mode,) if mode else ("normal", "cap2", "emergency")
    with ProcessPoolExecutor(max_workers=4) as executor:
        jobs = {(scenario.name, seed): executor.submit(run, scenario, seed, destination, modes)
                for scenario in SCENARIOS for seed in (73, 147)}
        for scenario in SCENARIOS:
            for seed in (73, 147):
                group = results.setdefault(scenario.name, {}).setdefault(str(seed), {})
                group.update(jobs[scenario.name, seed].result())
            summary.write_text(json.dumps(results, indent=2), encoding="utf-8")
            print(scenario.name, flush=True)


if __name__ == "__main__":
    main()
