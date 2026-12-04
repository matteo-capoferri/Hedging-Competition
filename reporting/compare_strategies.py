"""Replay the MM strategy with diagnostics or compare two saved backtests."""
from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import pandas as pd

from backtest.run_backtest_leg_hedging import run_backtest_leg_hedging
from config import add_data_args, selected_config
from main import load_market
from reporting.backtest_report import save_backtest_report
from reporting.performance import paired_report


def export_pair(output_dir, name, baseline, candidate, *, baseline_pnl="hedged_pnl"):
    daily, summary = paired_report(baseline, candidate, baseline_pnl=baseline_pnl)
    daily.to_csv(output_dir / f"paired_{name}.csv", index_label="date")
    (output_dir / f"paired_{name}.json").write_text(json.dumps(summary, indent=2, allow_nan=False),
                                                   encoding="utf-8")
    return summary


def run_diagnostics(config, output_dir, *, option_band=None):
    output_dir.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    print("Loading market data", flush=True)
    args, kwargs = load_market(config)
    market_load = perf_counter() - start
    print("Put/call control without attribution", flush=True)
    control = run_backtest_leg_hedging(*args, **kwargs)
    print("Put/call with attribution", flush=True)
    baseline = run_backtest_leg_hedging(*args, **kwargs, attribution=True)
    pd.testing.assert_frame_equal(control, baseline.loc[:, control.columns], check_exact=True)
    summary = save_backtest_report(baseline, output_dir / "put_call")
    report = {
        "market_load_seconds": market_load,
        "runtime_without_attribution_seconds": control.attrs["runtime_seconds"],
        "runtime_with_attribution_seconds": baseline.attrs["runtime_seconds"],
        "identical_backtest_columns": len(control.columns),
        "default_strategy": summary["performance"]["overall"],
        "put_call_vs_unhedged": export_pair(output_dir, "put_call_vs_unhedged", baseline, baseline,
                                            baseline_pnl="collar_pnl"),
    }
    if option_band is not None:
        dates, settings, spot, smiles, quotes = args
        settings = dict(settings, option_rebalance_tolerance=option_band)
        print(f"Existing put/call policy with a {option_band:g} option rebalance band", flush=True)
        band = run_backtest_leg_hedging(dates, settings, spot, smiles, quotes, **kwargs, attribution=True)
        band.attrs["strategy"] = f"put_call_band_{option_band:g}"
        band_summary = save_backtest_report(band, output_dir / "option_band")
        report["option_band"] = band_summary["performance"]["overall"]
        report["option_band_vs_default"] = export_pair(output_dir, "option_band_vs_default", baseline, band)
    (output_dir / "diagnostics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


def cli():
    parser = ArgumentParser(description=__doc__)
    add_data_args(parser)
    parser.add_argument("--output-dir", type=Path, default=Path("output/pnl_diagnostics"))
    parser.add_argument("--option-band", type=float, help="Compare the existing option rebalance tolerance setting")
    parser.add_argument("--baseline-csv", type=Path)
    parser.add_argument("--candidate-csv", type=Path)
    args = parser.parse_args()
    if args.baseline_csv is not None or args.candidate_csv is not None:
        if args.baseline_csv is None or args.candidate_csv is None:
            parser.error("Provide both CSV files for a saved-run comparison")
        reference = pd.read_csv(args.baseline_csv, index_col="date", parse_dates=["date"])
        candidate = pd.read_csv(args.candidate_csv, index_col="date", parse_dates=["date"])
        args.output_dir.mkdir(parents=True, exist_ok=True)
        export_pair(args.output_dir, "saved_strategies", reference, candidate)
    else:
        if args.option_band is not None and not 0 <= args.option_band < 1:
            parser.error("The option rebalance band must be in [0, 1)")
        run_diagnostics(selected_config(args), args.output_dir, option_band=args.option_band)


if __name__ == "__main__":
    cli()
