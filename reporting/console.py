"""Print the main backtest checks in reading order."""


def print_inception(config, settings, dates, liquidity_aware):
    """Print the pricing setup and the zero-cost strikes before the replay."""
    method = "Monte Carlo" if settings.get("pricing_method") == "monte-carlo" else "Moment matching"
    strategy = "Liquidity-aware" if liquidity_aware else "PCHIP Normal"
    tails = "bounded cubic PCHIP" if settings["smile_extrapolation"] == "pchip" else "flat endpoints"
    print("\n01  CONTRACT AND PRICING")
    print(f"    Put strike {settings['Kp']:,.4f}  |  Call strike {settings['Kc']:,.4f} USD/bbl")
    print(f"    {method}  |  {strategy}  |  Smile tails: {tails}")
    print(f"    {' / '.join(config.contracts)}  |  {dates[0]:%Y-%m-%d} to {dates[-1]:%Y-%m-%d}  |  "
          f"{len(dates):,} sessions", flush=True)


def print_results(report, output):
    """Print smile validation, mark counts and P&L from the exported summary."""
    smile = report["collar_smile"]
    marks = report["option_mark_coverage"]
    issue = report["inception_prices_per_barrel"]
    fixings = " | ".join(f"{ticker}: {count}" for ticker, count in report["roll"].items())
    print(f"    Fixings  {fixings}  |  Roll date: {report['roll_date']}")
    print(f"    Issue PV (USD/bbl)  Put {issue['long_put']:,.4f}  |  Short call {issue['short_call']:,.4f}"
          f"  |  Net {issue['net']:+.6f}")
    print("\n02  COLLAR VOLATILITY SMILES")
    print(f"    Daily pricing outside observed strikes    {smile['outside_range']:,} / {smile['lookups']:,} lookups")
    print(f"    Daily pricing with a previous smile      {smile['previous_smile']:,} lookups")
    audit = smile["edge_validation"]
    print(f"    Withheld edge nodes                      {audit['observations']:,}")
    if audit["observations"]:
        print(f"    {'Tail rule':<20} {'MAE (IV pp)':>14} {'RMSE (IV pp)':>15}")
        for key, label in (("flat", "Flat"), ("pchip", "Bounded PCHIP")):
            print(f"    {label:<20} {audit[key]['mae_iv_points']:>14.3f} {audit[key]['rmse_iv_points']:>15.3f}")

    print("\n03  LISTED OPTION MARKS")
    total = marks["observed"] + report["model_marks"]
    print(f"    Observed settlements                     {marks['observed']:,} / {total:,} ticker-sessions")
    print(f"    Theoretical Black-76 marks               {report['model_marks']:,} / {total:,} ticker-sessions")
    print(f"    Sessions with a theoretical mark         {report['modeled_sessions']:,} / {report['n']:,}")
    print(f"    Theoretical marks outside peer strikes   {marks['model_outside_peer_range']:,}")
    if "mark_audit" in report:
        validation = report["mark_audit"]["observed_minus_model_usd_per_barrel"]
        print("    Withheld settlements (Black-76 RMSE, USD/bbl)")
        for key, label in (("inside_strike_range", "Inside peer strikes"), ("extrapolated", "Outside peer strikes")):
            group = validation[key]
            if group["n"]:
                print(f"      {label:<24} {group['rmse']:>7.4f}  ({group['n']:,} observations)")

    print("\n04  BACKTEST AND ACCOUNTING")
    print(f"    Daily P&L RMSE                           {report['rmse']:>14,.2f} USD")
    print(f"    Daily P&L MSE                            {report['mse']:>14,.2f} USD^2")
    print(f"    Cumulative P&L                           {report['cumulative']:>14,.2f} USD")
    print(f"    Execution costs                          {report['costs']:>14,.2f} USD")
    print(f"    Terminal inventory                       {'Closed' if report['fully_closed'] else 'Open'}")
    print(f"    Max accounting residual                  {report['max_accounting_error']:.3g} USD")
    print(f"\n    Files: {output / 'submission.json'}")
    print(f"           {output / 'submission_daily.csv'}", flush=True)
