"""Compare front-option ranking modes on a shared market and valuation path."""
from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from backtest.option_selection import MODES, OptionSelectionPolicy
from backtest.run_backtest_leg_hedging import run_backtest_leg_hedging
from config import add_data_args, selected_config
from main import load_market
from reporting.backtest_report import save_backtest_report
from reporting.performance import finite_number, paired_report


def holdings_summary(frame):
    legs = ("put", "call", "may")
    stats = {}
    for leg in legs:
        quantity = frame[f"held_{leg}_quantity"]
        ticker = frame[f"held_{leg}_ticker"]
        active = quantity.ne(0)
        side = np.sign(quantity)
        starts = active & (side.ne(side.shift()) | ticker.ne(ticker.shift()).fillna(True))
        episodes = active[active].groupby(starts.cumsum()[active]).size()
        stale = frame[f"{leg}_stale_sessions"].gt(0)
        residual = frame[f"residual_vega_{leg}_leg"].dropna() / 100.
        stats[leg] = {
            "position_episodes": int(len(episodes)),
            "mean_holding_sessions": finite_number(episodes.mean()),
            "right_censored_episode": bool(active.iloc[-1]),
            "stale_sessions": int(stale.sum()),
            "max_abs_quantity_lots": int(quantity.abs().max()),
            "residual_vega_supported_sessions": len(residual),
            "mean_abs_residual_vega_usd_per_vol_point": finite_number(residual.abs().mean()),
            "rms_residual_vega_usd_per_vol_point": finite_number(np.sqrt(residual.pow(2).mean())),
        }
        status = f"{leg}_selection_status"
        if status in frame:
            stats[leg]["selection_status_counts"] = frame[status].value_counts().to_dict()
    quantities = frame[[f"held_{leg}_quantity" for leg in legs]].abs()
    stale = frame[[f"{leg}_stale_sessions" for leg in legs]].gt(0)
    return {
        "by_leg": stats,
        "max_gross_option_quantity_lots": int(quantities.sum(axis=1).max()),
        "days_with_stale_options": int(stale.any(axis=1).sum()),
    }


def compare(config, output_dir, alpha, max_lots):
    output_dir.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    market, kwargs = load_market(config)
    report = {"market_load_seconds": perf_counter() - start, "policies": {}}
    baseline = None
    periods = []
    for mode in MODES:
        policy = OptionSelectionPolicy(mode, alpha=alpha, max_lots=max_lots)
        print(f"Running {mode}", flush=True)
        frame = run_backtest_leg_hedging(*market, **kwargs, option_selection=policy)
        summary = save_backtest_report(frame, output_dir / mode)
        result = {
            "settings": vars(policy),
            "performance": summary["performance"],
            "option_execution_cost_usd": -summary["option_execution_pnl_usd"],
            "futures_execution_cost_usd": -summary["execution_pnl_usd"],
            "total_execution_cost_usd": summary["total_execution_cost_usd"],
            "futures_turnover_lots": summary["futures_turnover_lots"],
            "options_turnover_lots": summary["options_turnover_lots"],
            "max_accounting_error_usd": summary["max_accounting_error_usd"],
            "days_with_model_option_marks": summary["days_with_model_option_marks"],
            "runtime_seconds": summary["runtime_seconds"],
            **holdings_summary(frame),
        }
        if baseline is None:
            baseline = frame
        else:
            np.testing.assert_array_equal(frame.collar_value_per_barrel, baseline.collar_value_per_barrel)
            daily, paired = paired_report(baseline, frame)
            daily.to_csv(output_dir / f"paired_{mode}.csv", index_label="date")
            valid = daily.loc[daily.paired, "squared_error_difference_usd2"]
            for frequency in ("M", "Q"):
                for period, deltas in valid.groupby(valid.index.to_period(frequency)):
                    periods.append(dict(mode=mode, frequency=frequency, period=str(period), sessions=len(deltas),
                                        mean_squared_error_difference_usd2=deltas.mean(),
                                        contribution_to_full_mse_difference_usd2=deltas.sum()/len(valid)))
            result["paired_vs_legacy"] = paired
        report["policies"][mode] = result
    pd.DataFrame(periods).to_csv(output_dir / "temporal_contributions.csv", index=False)
    (output_dir / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    add_data_args(parser)
    parser.add_argument("--output-dir", type=Path, default=Path("output/option_selection"))
    parser.add_argument("--alpha", type=float, default=OptionSelectionPolicy.alpha)
    parser.add_argument("--max-lots", type=int, default=OptionSelectionPolicy.max_lots)
    args = parser.parse_args()
    compare(selected_config(args), args.output_dir, args.alpha, args.max_lots)
