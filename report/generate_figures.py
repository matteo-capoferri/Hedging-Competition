"""Regenerate the vector figures and numeric summary from the training runs."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from config import TRAIN
from models.black76 import black_76
from models.estimate_rho import estimate_rho
from models.extract_smile import extract_smile
from preprocessing.build_calendar import build_calendar, fixing_schedule
from preprocessing.market_data import load_market_data
from pricing.make_collar_pricer_mm import make_collar_pricer_mm
from pricing.monte_carlo import make_collar_pricer_mc, prepare_scenarios
from pricing.select_vols import smile_vol
from reporting.smile_audit import audit_smiles


REPORT = Path(__file__).resolve().parent
OUTPUT = REPORT.parent / "output"
FIGURES = REPORT / "figures"
NAVY, TEAL, ORANGE = "#183350", "#0C746D", "#AA5127"
GRAY, GRID = "#556579", "#DFE6EC"
LEG_NAMES = ("put", "call", "may_put", "may_call")


def load_run(runs_dir, name):
    """Read and validate a training run, returning its JSON summary and dated CSV ledger."""
    folder = runs_dir / name
    summary = json.loads((folder / "submission.json").read_text(encoding="utf-8"))
    daily = pd.read_csv(folder / "submission_daily.csv", index_col="date", parse_dates=True)
    if summary["configuration"] != "train":
        raise ValueError(f"Expected a training run in {folder}")
    if len(daily) != summary["n"] or not daily.index.is_unique or daily.hedged_pnl.isna().any():
        raise ValueError(f"Inconsistent daily tape in {folder}")
    np.testing.assert_allclose(daily.hedged_pnl.pow(2).mean(), summary["mse"], rtol=0, atol=1e-5)
    return summary, daily


def format_number(value, places=0):
    return f"{value:,.{places}f}"


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", pad_inches=.18)
    plt.close(fig)


def setup_axis(axis, title, *, grid=True):
    axis.set_title(title, loc="left", pad=9, color=NAVY, fontweight="bold")
    if grid:
        axis.grid(axis="y", zorder=0)
        axis.set_axisbelow(True)
    axis.spines[["right", "top"]].set_visible(False)


def dates_axis(axis):
    locator = mdates.AutoDateLocator(minticks=4, maxticks=6)
    axis.xaxis.set_major_locator(locator)
    axis.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def contract_figure(summary, schedule):
    """Use the collar strikes and fixing schedule to write the payoff and calendar figure."""
    fig, (payoff, calendar) = plt.subplots(1, 2, figsize=(7.1, 3.05), layout="constrained")
    setup_axis(payoff, "Collar payoff")
    average = np.linspace(25, 100, 350)
    put = np.maximum(summary["Kp"] - average, 0)
    call = -np.maximum(average - summary["Kc"], 0)
    values = put + call
    payoff.plot(average, values, color=NAVY, lw=2.3, label="Collar")
    payoff.plot(average, put, color=TEAL, lw=1.3, ls="--", label="Long put")
    payoff.plot(average, call, color=ORANGE, lw=1.3, ls=":", label="Short call")
    payoff.fill_between(average, values, where=values > 0, color=TEAL, alpha=.16)
    payoff.fill_between(average, values, where=values < 0, color=ORANGE, alpha=.17)
    payoff.axhline(0, color=GRAY, lw=.7)
    for key, text, color in [("Kp", "Put strike", TEAL), ("Kc", "Call strike", ORANGE)]:
        x = summary[key]
        payoff.axvline(x, ls="--", color=color, lw=1)
        payoff.text(x, 15, f"{text}\n{format_number(x, 2)}", color=color, ha="center", fontsize=8,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    payoff.set(xlabel="Average of fixings (USD/bbl)", ylabel="Payoff (USD/bbl)", ylim=(-24, 23))
    payoff.legend(frameon=False, loc="lower left", fontsize=7)

    setup_axis(calendar, "February 2021 fixings", grid=False)
    for offset, date in enumerate(schedule.date):
        row, weekday = divmod((date - schedule.date.iloc[0]).days, 7)
        color = NAVY if schedule.future_ticker.iloc[offset] == TRAIN.contracts[0] else TEAL
        calendar.scatter(weekday, 3 - row, s=440, marker="s", color=color)
        calendar.text(weekday, 3 - row, str(date.day), color="white", ha="center", va="center", fontsize=8)
    for col, label in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri"]):
        calendar.text(col, 3.65, label, ha="center", va="center", color=GRAY, fontsize=8)
    for row, (ticker, count) in enumerate(summary["roll"].items()):
        color = NAVY if ticker == TRAIN.contracts[0] else TEAL
        calendar.text(.65 + 2.5 * row, -.65, f"{ticker}  ·  {count}", color=color, ha="center", weight="bold")
    calendar.set(xlim=(-.55, 4.55), ylim=(-.92, 3.95))
    calendar.set_axis_off()
    save(fig, "01_contract")


def data_figure(market, smiles):
    """Save issuance-day quote counts and implied-volatility curves from the filtered data."""
    fig, (flow, curve) = plt.subplots(1, 2, figsize=(7.1, 3.1), layout="constrained")
    day = TRAIN.emission_date
    universes = [market.marking_quotes, market.trading_quotes, market.calibration_quotes]
    count = [q.loc[q.date.eq(day) & q.actual_underlying_ticker.isin(TRAIN.contracts)].shape[0] for q in universes]
    setup_axis(flow, "Quote filters", grid=False)
    labels = ["Raw quotes for marking", "Eligible for trading", "Eligible for calibration"]
    for i, (label, n, color) in enumerate(zip(labels, count, [GRAY, NAVY, TEAL])):
        y = 2 - i
        flow.barh(y, n, color=color, height=.28, alpha=.92)
        flow.text(0, y + .24, label, color=NAVY, fontsize=8.5)
        flow.text(n + max(count) * .03, y, str(n), va="center", weight="bold", color=color)
    flow.set(xlim=(0, max(count) * 1.17), ylim=(-.4, 2.65))
    flow.set_axis_off()

    setup_axis(curve, "Implied volatility at inception")
    for ticker, color in zip(TRAIN.contracts, [NAVY, TEAL]):
        smile = smiles[ticker][day]
        forward = market.spot.at[(day, ticker), "settlement"]
        x, y = np.asarray(smile["K"]) / forward, 100 * np.asarray(smile["IV"])
        mesh = np.linspace(x.min(), x.max(), 200)
        curve.plot(mesh, PchipInterpolator(x, y)(mesh), color=color, label=ticker, lw=1.6)
        curve.scatter(x, y, color=color, s=15, zorder=3)
    curve.axvline(1, color=GRAY, lw=.8, ls="--")
    curve.set(xlabel="Moneyness K/F", ylabel="Implied volatility (%)")
    curve.legend(frameon=False, loc="best")
    save(fig, "02_data_smile")


def pricing_figure(summary, market, smiles, schedule, daily):
    """Reprice candidate put strikes and plot their issue values alongside the daily deltas."""
    fig, (value, delta) = plt.subplots(1, 2, figsize=(7.1, 3.05), layout="constrained")
    day = TRAIN.emission_date
    prices = [market.spot.at[(day, ticker), "settlement"] for ticker in TRAIN.contracts]
    markets = [(price, smiles[ticker][day]) for price, ticker in zip(prices, TRAIN.contracts)]
    rho = estimate_rho(day, market.spot, TRAIN.contracts)
    _, future, steps = build_calendar(day, TRAIN.contracts, schedule)
    uses_front = future.future_ticker.eq(TRAIN.contracts[0]).to_numpy()
    strikes = np.linspace(summary["Kp"] - 12, summary["Kp"] + 12, 150)
    values = [make_collar_pricer_mm([], uses_front, steps, *markets,
                                    dict(Kp=k, Kc=summary["Kc"], DF=daily.discount_factor.iloc[0],
                                         correlation=rho))(*prices) for k in strikes]
    scenarios = prepare_scenarios(uses_front, steps, 10_000, rho, 42)
    simulated = [make_collar_pricer_mc([], uses_front, *markets,
                                       dict(Kp=k, Kc=summary["Kc"], DF=daily.discount_factor.iloc[0]),
                                       scenarios)(*prices) for k in strikes]
    setup_axis(value, "Finding the zero-cost strike")
    value.axhline(0, color=GRAY, lw=.8)
    value.axvline(summary["Kp"], color=TEAL, ls="--", lw=1)
    value.plot(strikes, values, lw=2.2, color=NAVY, label="Moment matching")
    value.plot(strikes, simulated, lw=1.5, color=ORANGE, ls="--", label="Monte Carlo")
    value.scatter([summary["Kp"]], [0], color=TEAL, zorder=3)
    value.set(xlabel="Put strike (USD/bbl)", ylabel="Collar value (USD/bbl)")
    value.legend(frameon=False, loc="upper left")
    setup_axis(delta, "Collar delta by future")
    for column, ticker, color in zip(("delta_front", "delta_second"), TRAIN.contracts, (NAVY, TEAL)):
        delta.plot(daily.index, daily[column], color=color, label=ticker, lw=1.5)
    delta.set(ylabel="Delta per barrel of notional")
    dates_axis(delta)
    delta.legend(frameon=False, loc="lower right")
    save(fig, "03_pricing_risk")


def smile_tails_figure(smiles, sessions):
    """Illustrate a held-out edge and compare the two rules on all eligible edges."""
    fig, (curve, errors) = plt.subplots(1, 2, figsize=(7.1, 2.85), layout="constrained")
    setup_axis(curve, "Estimating the last strike")
    full = smiles[TRAIN.contracts[0]][TRAIN.emission_date]
    training = {key: values[:-1] for key, values in full.items()}
    first, edge, held_out = training["K"][-3], training["K"][-1], full["K"][-1]
    inside = np.linspace(first, edge, 100)
    outside = np.linspace(edge, held_out + held_out - edge, 100)
    curve.plot(inside, [100 * smile_vol(k, training) for k in inside], color=NAVY)
    for method, color, label in (("flat", GRAY, "Flat tail"), ("pchip", TEAL, "PCHIP tail")):
        curve.plot(outside, [100 * smile_vol(k, training, method) for k in outside],
                   color=color, ls="--", lw=1.8, label=label)
    curve.scatter(training["K"][-3:], np.asarray(training["IV"][-3:]) * 100, color=NAVY, zorder=3)
    curve.scatter(held_out, full["IV"][-1] * 100, color=ORANGE, marker="D", label="Held-out node", zorder=4)
    curve.set(xlabel="Strike (USD/bbl)", ylabel="Implied volatility (%)")
    curve.legend(frameon=False)

    check = audit_smiles(smiles, sessions)
    setup_axis(errors, f"Test on {format_number(check['observations'])} held-out nodes")
    for offset, method, color, label in ((-.17, "flat", GRAY, "Flat tail"),
                                         (.17, "pchip", TEAL, "PCHIP tail")):
        stats = check[method]
        errors.bar(np.arange(2) + offset, [stats["mae_iv_points"], stats["rmse_iv_points"]],
                   color=color, width=.32, label=label)
    errors.set(xticks=[0, 1], xticklabels=["MAE", "RMSE"], ylabel="Volatility percentage points")
    errors.margins(y=.16)
    errors.legend(frameon=False, loc="upper left")
    save(fig, "08_smile_tails")


def vanilla_validation_figure():
    """Compare the Monte Carlo and moment-matching engines with Black-76 at one fixing."""
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.5), sharey=True, layout="constrained")
    forward, strike, sigma = 60., 65., .3
    smile = {"K": [40., 90.], "IV": [sigma, sigma]}
    market = (forward, smile)
    fixing = np.array([True])
    sizes = [1_000, 10_000, 60_000]
    settings = dict(Kp=0., Kc=strike, DF=1.)
    for maturity, axis in zip((.25, .75, 1.5), axes):
        setup_axis(axis, f"T = {format_number(maturity, 2)} years")
        benchmark = black_76(forward, strike, maturity, sigma, "Call")
        analytic = make_collar_pricer_mm([], fixing, [maturity], market, market, settings)
        values, bands = [], []
        for size in sizes:
            scenarios = prepare_scenarios(fixing, [maturity], size, correlation=0., seed=42)
            monte_carlo = make_collar_pricer_mc([], fixing, market, market, settings, scenarios)
            values.append(-monte_carlo(forward, forward) - benchmark)
            shocks = scenarios[1][:, 0]
            payouts = np.maximum(forward * np.exp(-.5 * sigma**2 * maturity + sigma * shocks) - strike, 0.)
            half = size // 2
            pairs = (payouts[:half] + payouts[half:]) / 2
            bands.append(1.96 * pairs.std(ddof=1) / np.sqrt(half))
        axis.axhline(0, color=GRAY, lw=1, ls="--")
        axis.axhline(-analytic(forward, forward) - benchmark, color=NAVY, lw=.8)
        axis.errorbar(range(3), values, yerr=bands, fmt="o", capsize=3, color=TEAL)
        axis.set(xticks=range(3), xticklabels=["1", "10", "60"], xlabel="Paths (thousands)")
    axes[0].set_ylabel("Price − Black-76 (USD/bbl)")
    save(fig, "09_vanilla_validation")


def liquidity_figure(market, daily):
    """Save the largest raw-quote reduction case from the replay and its observed bid/ask."""
    fig, (inventory, quote) = plt.subplots(1, 2, figsize=(7.1, 3.0), layout="constrained")
    reductions = daily[[f"{leg}_raw_reduction_lots" for leg in LEG_NAMES]].stack()
    day, column = reductions.idxmax()
    leg = column.removesuffix("_raw_reduction_lots")
    ticker = daily.at[day, f"held_{leg}_ticker"]
    position = daily.index.get_loc(day)
    window = daily.iloc[position - 1:position + 5]
    x = np.arange(len(window))
    setup_axis(inventory, f"{ticker.removesuffix(' Comdty')} · position and target")
    inventory.plot(x, window[f"target_{leg}_quantity"], "o--", label="Target", color=GRAY, ms=4)
    inventory.step(x, window[f"held_{leg}_quantity"], where="mid", label="Held", color=TEAL, lw=2)
    inventory.scatter(x, window[f"held_{leg}_quantity"], color=TEAL, s=15)
    inventory.annotate(f"{int(reductions.at[(day, column)])} lots reduced", (1, window[f"held_{leg}_quantity"].iloc[1]),
                       xytext=(1.35, window[f"held_{leg}_quantity"].iloc[0] * .72), color=NAVY,
                       arrowprops=dict(arrowstyle="->", color=GRAY), fontsize=8)
    inventory.set(xticks=x, xticklabels=window.index.strftime("%d/%m"), ylabel="Lots at close")
    inventory.legend(frameon=False, loc="upper right")

    row = market.marking_quotes.loc[lambda q: q.date.eq(day) & q.option_ticker.eq(ticker)].iloc[0]
    prices = [row.option_bid, row.settlement_price, row.option_ask]
    setup_axis(quote, f"{day:%d/%m/%Y} · raw quotes", grid=False)
    quote.plot([prices[0], prices[2]], [0, 0], color=GRID, lw=4, solid_capstyle="round")
    for x_value, label, color, y, va in zip(prices, ["Bid", "Settlement", "Ask"],
                                            [TEAL, GRAY, NAVY], [.22, -.2, .22], ["bottom", "top", "bottom"]):
        quote.scatter(x_value, 0, color=color, zorder=3, s=42)
        quote.text(x_value, y, f"{label}\n{format_number(x_value, 2)}", ha="center", va=va, color=color, fontsize=8)
    spread = 100 * (prices[2] - prices[0]) / ((prices[0] + prices[2]) / 2)
    quote.text(.5, .15, f"Relative spread {format_number(spread, 0)}%\nEntry limit 50%",
               transform=quote.transAxes, ha="center", color=GRAY, fontsize=8)
    pad = (prices[2] - prices[0]) * .35
    quote.set(xlim=(prices[0] - pad, prices[2] + pad), ylim=(-1, .95), yticks=[], xlabel="USD/bbl")
    quote.spines[["left"]].set_visible(False)
    save(fig, "04_liquidity")


def ledger_figure(daily):
    """Save P&L waterfalls for inception and the largest later absolute daily move."""
    issue = daily.index[0]
    move = daily.loc[daily.index != issue, "hedged_pnl"].abs().idxmax()
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.25), layout="constrained")
    for ax, day, title in zip(axes, (issue, move), ("Inception", "Market shock")):
        row = daily.loc[day]
        components = np.asarray([row.collar_pnl, row.options_pnl, row.futures_pnl,
                                 row.option_execution_pnl + row.execution_pnl, row.interest_pnl]) / 1000
        levels = np.r_[0, np.cumsum(components)]
        setup_axis(ax, f"{title} · {day:%d/%m/%Y}")
        for i, value in enumerate(components):
            ax.bar(i, value, bottom=levels[i], width=.63, color=TEAL if value >= 0 else ORANGE, zorder=2)
            ax.plot([i + .315, i + .685], [levels[i + 1]] * 2, color=GRAY, lw=.75)
        ax.bar(5, levels[-1], color=NAVY, width=.63)
        ax.axhline(0, color=GRAY, lw=.7)
        ax.set(xticks=range(6), xticklabels=["Collar", "Options", "Futures", "Costs", "SOFR", "Net"],
               ylabel="P&L (thousand USD)")
        ax.tick_params(axis="x", labelsize=7.4)
        below = levels[-1] < 0
        ax.annotate(format_number(levels[-1], 1), (5, levels[-1]), xytext=(0, -6 if below else 6),
                    textcoords="offset points", ha="center", va="top" if below else "bottom",
                    color=NAVY, fontsize=8, weight="bold")
        pad = np.ptp(levels) * .14
        ax.set_ylim(levels.min() - pad, levels.max() + pad)
    save(fig, "05_ledger")


def results_figure(benchmark, daily):
    """Compare cumulative P&L and monthly contributions to total MSE on matching dates."""
    fig, (pnl, squared) = plt.subplots(1, 2, figsize=(7.1, 3.05), layout="constrained")
    setup_axis(pnl, "Cumulative P&L")
    setup_axis(squared, "Monthly contribution to MSE")
    colors = [GRAY, TEAL]
    labels = ["PCHIP Normal", "Liquidity-aware"]
    for frame, color, label in zip((benchmark, daily), colors, labels):
        pnl.plot(frame.index, frame.hedged_pnl.cumsum() / 1000, lw=1.6, color=color, label=label)
    dates_axis(pnl)
    pnl.set(ylabel="Thousand USD")
    pnl.legend(frameon=False, loc="best")

    index = daily.index.to_period("M")
    x = np.arange(index.nunique())
    for offset, frame, color in zip((-.2, .2), (benchmark, daily), colors):
        contributions = frame.hedged_pnl.pow(2).groupby(index).sum() / len(daily) / 1e6
        squared.bar(x + offset, contributions, width=.38, color=color)
    ticks = x[::3]
    months = [f"{month.month:02d}/{month.year % 100:02d}" for month in index.unique()[::3]]
    squared.set(xticks=ticks, xticklabels=months, ylabel="Million USD²")
    save(fig, "06_results")


def audit_figure(baseline, variant):
    """Plot validation errors and stressed RMSE from the two audit summaries."""
    fig, (marks, stress) = plt.subplots(1, 2, figsize=(7.1, 3.15), layout="constrained")
    setup_axis(marks, "Leave-one-out mark errors")
    errors = variant["mark_audit"]["observed_minus_model_usd_per_barrel"]
    for i, data in enumerate(errors.values()):
        marks.plot([data["p10"], data["p90"]], [i, i], color=TEAL, lw=4, solid_capstyle="round")
        marks.scatter(data["median"], i, color=NAVY, s=44, zorder=3)
    marks.axvline(0, color=GRAY, lw=.75, ls="--")
    marks.set(yticks=[0, 1], yticklabels=[f"Inside range\n(n = {errors['inside_strike_range']['n']})",
                                         f"Outside range\n(n = {errors['extrapolated']['n']})"],
              xlim=(-.012, .134), ylim=(-.55, 1.62), xlabel="Settlement − model (USD/bbl)")

    setup_axis(stress, "RMSE with fills held fixed")
    for offset, summary, color, label in [(-.18, baseline, GRAY, "PCHIP Normal"),
                                           (.18, variant, TEAL, "Liquidity-aware")]:
        scenarios = summary["mark_audit"]["fixed_book_scenarios"]
        values = [summary["rmse"], scenarios["p90"]["rmse"],
                  max(v["rmse"] for k, v in scenarios.items() if k.startswith("alternating"))]
        stress.bar(np.arange(3) + offset, np.array(values) / 1000, color=color, width=.34, label=label)
    stress.set(xticks=[0, 1, 2], xticklabels=["Central", "P90", "Alternating"], ylabel="Thousand USD")
    stress.legend(frameon=False, loc="upper left")
    save(fig, "07_mark_audit")


def write_facts(baseline, benchmark, variant, daily, cubic, cubic_daily, monte_carlo):
    """Write the numbers used in the report from matching training replays."""
    sq = benchmark.hedged_pnl.pow(2)
    cases = daily[[f"{leg}_raw_reduction_lots" for leg in LEG_NAMES]].stack()
    smile = variant["collar_smile"]
    edge = smile["edge_validation"]
    marks = variant["option_mark_coverage"]
    facts = {
        "ReportSessions": (variant["n"], 0), "ReportKput": (variant["Kp"], 4), "ReportKcall": (variant["Kc"], 0),
        "FrontFixings": (variant["roll"][TRAIN.contracts[0]], 0),
        "IssuePV": (variant["inception_prices_per_barrel"]["long_put"], 4),
        "MCPut": (monte_carlo["Kp"], 4), "CubicPut": (cubic["Kp"], 4),
        "SmileAuditNodes": (edge["observations"], 0),
        "FlatWingRMSE": (edge["flat"]["rmse_iv_points"], 3),
        "CubicWingRMSE": (edge["pchip"]["rmse_iv_points"], 3),
        "SmileLookups": (smile["lookups"], 0), "SmileOutsideLookups": (smile["outside_range"], 0),
        "BaseMSE": (baseline["mse"] / 1e6, 2), "VariantMSE": (variant["mse"] / 1e6, 2),
        "CubicMSE": (cubic["mse"] / 1e6, 2),
        "FlatPostOpenMSE": (daily.hedged_pnl.iloc[1:].pow(2).mean() / 1e6, 2),
        "CubicPostOpenMSE": (cubic_daily.hedged_pnl.iloc[1:].pow(2).mean() / 1e6, 2),
        "BaseCost": (baseline["costs"], 0), "VariantCost": (variant["costs"], 0),
        "BaseCumulative": (baseline["cumulative"], 0), "VariantCumulative": (variant["cumulative"], 0),
        "BaseMarks": (baseline["model_marks"], 0), "VariantMarks": (variant["model_marks"], 0),
        "TotalMarks": (marks["observed"] + variant["model_marks"], 0),
        "MarkOutsidePeers": (marks["model_outside_peer_range"], 0),
        "MarkDays": (variant["modeled_sessions"], 0), "OpeningShare": (100 * sq.iloc[0] / sq.sum(), 1),
        "LargestReduction": (cases.max(), 0),
        "VariantStressMSE": (variant["mark_audit"]["fixed_book_scenarios"]["p90"]["mse"] / 1e6, 2),
    }
    macros = [r"\newcommand{" + "\\" + key + "}{" + format_number(value, places) + "}"
              for key, (value, places) in facts.items()]
    date = cases.idxmax()[0]
    macros.append(r"\newcommand{\LargestReductionDate}{" + f"{date.day} {date:%B %Y}" + "}")
    (REPORT / "facts.tex").write_text("% Generated by python -m report.generate_figures.\n"
                                      + "\n".join(macros) + "\n", encoding="utf-8")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=OUTPUT)
    runs_dir = parser.parse_args().runs_dir
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 8.5,
                         "axes.edgecolor": GRID, "xtick.color": GRAY, "ytick.color": GRAY,
                         "grid.color": GRID, "grid.linewidth": .65, "legend.fontsize": 8,
                         "pdf.fonttype": 42})
    baseline, benchmark = load_run(runs_dir, "benchmark_mark_audit")
    variant, daily = load_run(runs_dir, "liquidity_aware")
    cubic, cubic_daily = load_run(runs_dir, "liquidity_aware_pchip_tails")
    monte_carlo, monte_carlo_daily = load_run(runs_dir, "monte_carlo")
    schedule = fixing_schedule(TRAIN)
    expected_roll = schedule.future_ticker.value_counts().to_dict()
    expected_roll_date = schedule.loc[schedule.future_ticker.eq(TRAIN.contracts[1]), "date"].iloc[0].date()
    for summary, frame in ((baseline, benchmark), (variant, daily), (cubic, cubic_daily),
                           (monte_carlo, monte_carlo_daily)):
        if (summary["roll"] != expected_roll or summary.get("roll_date") != str(expected_roll_date)
                or not frame.index.equals(daily.index) or summary["Kc"] != variant["Kc"]):
            raise ValueError("Regenerate the training runs with the current fixing schedule and call strike")
    if baseline["Kp"] != variant["Kp"]:
        raise ValueError("The flat-tail hedge comparison requires the same put strike")
    market = load_market_data(TRAIN)
    sample = market.calibration_quotes.loc[lambda q: q.actual_underlying_ticker.isin(TRAIN.contracts)]
    smiles = extract_smile(sample)

    contract_figure(variant, schedule)
    data_figure(market, smiles)
    smile_tails_figure(smiles, daily.index)
    pricing_figure(variant, market, smiles, schedule, daily)
    vanilla_validation_figure()
    liquidity_figure(market, daily)
    ledger_figure(daily)
    results_figure(benchmark, daily)
    audit_figure(baseline, variant)
    write_facts(baseline, benchmark, variant, daily, cubic, cubic_daily, monte_carlo)


if __name__ == "__main__":
    main()
