"""Compare the legacy smile policy with fixed carry limits of 1, 3 and 5 sessions."""
from argparse import ArgumentParser
import json
from pathlib import Path

import pandas as pd

from backtest.run_backtest_leg_hedging import run_backtest_leg_hedging
from config import add_data_args, selected_config
from main import load_market
from preprocessing.market_inputs import SmilePolicy
from reporting.backtest_report import finite_number, smile_statistics


def stress_inputs(args, kwargs):
    """Hide the collar's smile feed only. Keep the executable tape and option marks."""
    dates, arguments, spot, smiles, quotes = args
    contract = arguments["contracts"][0]
    atm_gap = dates[len(dates)*2//5:len(dates)*2//5 + 6]
    no_atm_gap = dates[len(dates)*13//20:len(dates)*13//20 + 11]
    gap = atm_gap.union(no_atm_gap)
    histories = smiles.copy()
    histories[contract] = {day: smile for day, smile in smiles[contract].items() if day not in gap}
    tape = kwargs["market_quotes"]
    atm_tape = tape.loc[~((tape.actual_underlying_ticker == contract) & tape.date.isin(no_atm_gap))]
    description = dict(contract=contract, smile_gap_with_atm=[str(d.date()) for d in atm_gap],
                       smile_gap_without_atm=[str(d.date()) for d in no_atm_gap])
    return (dates, arguments, spot, histories, quotes), dict(kwargs, smile_atm_quotes=atm_tape), description


def risk_statistics(frame, reference, barrels, index):
    subset = frame.loc[index]
    report = {}
    for leg in ("april", "may"):
        delta = subset[f"hedge_delta_{leg}"] + barrels * reference.loc[index, f"delta_{leg}"]
        vega = (subset[f"hedge_vega_{leg}"] + barrels *
                reference.loc[index, f"vega_{leg}_per_barrel"]) / 100
        report[leg] = {
            "delta_mean_abs_barrels": finite_number(delta.abs().mean()),
            "delta_peak_abs_barrels": finite_number(delta.abs().max()),
            "delta_supported_sessions": int(delta.notna().sum()),
            "vega_mean_abs_usd_per_vol_point": finite_number(vega.abs().mean()),
            "vega_peak_abs_usd_per_vol_point": finite_number(vega.abs().max()),
            "vega_supported_sessions": int(vega.notna().sum()),
        }
    return report


def mse(pnl, *, complete=False):
    return finite_number(pnl.pow(2).mean(skipna=not complete))


def comparison(config, output_dir):
    args, kwargs = load_market(config)
    dates = args[0]
    cases = {"natural": (args, kwargs, {}), "stress": stress_inputs(args, kwargs)}
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    for case, (case_args, case_kwargs, description) in cases.items():
        frames = {}
        for label, policy in [("legacy", None), *((str(n), SmilePolicy(n)) for n in (1, 3, 5))]:
            print(f"{case}: {label}", flush=True)
            frames[label] = run_backtest_leg_hedging(*case_args, **case_kwargs, smile_policy=policy)
            frames[label].to_csv(output_dir / f"{case}_{label}.csv")
        if case == "natural":
            # Use one untouched collar value and Greek path for both comparisons.
            reference = frames["legacy"]
        common_native = pd.concat([frame.hedged_pnl for frame in frames.values()], axis=1).notna().all(axis=1)
        if case == "stress":
            focus = pd.to_datetime(description["smile_gap_with_atm"] + description["smile_gap_without_atm"])
        else:
            focus = dates[reference.smile_april_source.eq("carried") | reference.smile_may_source.eq("carried")]
        rows = {}
        for label, frame in frames.items():
            hedge_cash_pnl = frame.cash - frame.cash.shift(fill_value=0.)
            common_mark_pnl = reference.collar_pnl + hedge_cash_pnl
            rows[label] = {
                "unsupported_collar_sessions": int(frame.collar_valuation_unsupported.sum()),
                "unsupported_daily_pnl_sessions": int(frame.hedged_pnl.isna().sum()),
                "native_mse_full_usd2": mse(frame.hedged_pnl, complete=True),
                "native_mse_common_sessions_usd2": mse(frame.loc[common_native, "hedged_pnl"]),
                "fixed_legacy_collar_mark_mse_usd2": mse(common_mark_pnl, complete=True),
                "fixed_legacy_collar_mark_mse_gap_usd2": mse(common_mark_pnl.loc[focus], complete=True),
                "final_hedge_cash_usd": float(frame.cash.iloc[-1]),
                "smile_fallbacks": smile_statistics(frame),
                "residual_risk_at_reference_greeks": risk_statistics(frame, reference, kwargs["barrels"], dates),
                "gap_residual_risk_at_reference_greeks": risk_statistics(frame, reference, kwargs["barrels"], focus),
            }
        report[case] = dict(sessions=len(dates), common_native_pnl_sessions=int(common_native.sum()),
                            gap_sessions=len(focus), gap=description, policies=rows)
        (output_dir / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    add_data_args(parser)
    parser.add_argument("--output-dir", type=Path, default=Path("output/smile_fallbacks"))
    cli = parser.parse_args()
    comparison(selected_config(cli), cli.output_dir)

