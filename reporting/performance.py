"""P&L metrics and daily paired comparisons on explicitly matched sessions."""
from math import isfinite

import numpy as np
import pandas as pd


def finite_number(value):
    return float(value) if isfinite(value) else None


def volatility_regime(front):
    """Lagged annualized 20-session volatility, with fixed ex-ante thresholds."""
    log_price = np.log(front.where(front > 0))
    vol = log_price.diff().rolling(20).std(ddof=1).shift(1) * np.sqrt(252)
    regimes = pd.cut(vol, [-np.inf, .25, .50, np.inf], right=False, labels=["low", "medium", "high"])
    return vol, regimes.astype("string").fillna("unclassified")


def pnl_metrics(pnl, reference=None):
    supported = pnl.dropna()
    mse = supported.pow(2).mean()
    score = None
    if reference is not None:
        paired = pd.concat([pnl, reference], axis=1).dropna()
        unhedged_mse = paired.iloc[:, 1].pow(2).mean()
        if unhedged_mse > 0:
            score = finite_number(1 - paired.iloc[:, 0].pow(2).mean() / unhedged_mse)
    return {
        "sessions": len(pnl),
        "supported_sessions": len(supported),
        "mse_usd2": finite_number(mse),
        "rmse_usd": finite_number(np.sqrt(mse)),
        "bias_usd": finite_number(supported.mean()),
        "variance_usd2": finite_number(supported.var(ddof=0)),
        "cumulative_supported_pnl_usd": finite_number(supported.sum(min_count=1)),
        "mse_reduction_vs_unhedged": score,
    }


def tail_concentration(frame, pnl, components=()):
    squared = pnl.dropna().pow(2)
    total = squared.sum()
    result = {}
    for count in (1, 5, 10):
        worst = squared.nlargest(count)
        entry = {
            "sessions": len(worst),
            "dates": [str(day.date()) for day in worst.index],
            "share_squared_pnl": finite_number(worst.sum() / total) if total > 0 else None,
            "contribution_to_mse_usd2": finite_number(worst.sum() / len(squared)) if len(squared) else None,
            "pnl_usd": finite_number(pnl.loc[worst.index].sum(min_count=1)),
        }
        if components and len(worst):
            selected = frame.loc[worst.index, list(components)].mul(pnl.loc[worst.index], axis=0)
            entry["component_contribution_to_mse_usd2"] = {
                name: finite_number(value) for name, value in (selected.sum(min_count=1) / len(squared)).items()
            }
        result[str(count)] = entry
    return result


def performance(frame, pnl_column="hedged_pnl", components=()):
    pnl = frame[pnl_column]
    collar = frame["collar_pnl"]
    result = {
        "overall": pnl_metrics(pnl, collar),
        "by_quarter": {str(name): pnl_metrics(group[pnl_column], group.collar_pnl)
                       for name, group in frame.groupby(frame.index.to_period("Q"))},
        "worst_days": tail_concentration(frame, pnl, components),
    }
    if "front_future_settlement" in frame:
        _, regimes = volatility_regime(frame.front_future_settlement)
        result["by_volatility_regime"] = {name: pnl_metrics(group[pnl_column], group.collar_pnl)
                                          for name, group in frame.groupby(regimes, sort=True)}
    return result


def paired_report(baseline, candidate, *, baseline_pnl="hedged_pnl", candidate_pnl="hedged_pnl"):
    """Match same-session P&L with a common contractual collar and marking path."""
    for frame in (baseline, candidate):
        if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.has_duplicates or frame.index.hasnans:
            raise ValueError("Paired comparisons require unique, valid dates")
    if "collar_value_per_barrel" in baseline and "collar_value_per_barrel" in candidate:
        valuations = pd.concat([baseline.collar_value_per_barrel, candidate.collar_value_per_barrel],
                               axis=1, join="inner").dropna()
        if valuations.empty or not np.allclose(valuations.iloc[:, 0], valuations.iloc[:, 1], atol=1e-10, rtol=0.):
            raise ValueError("Strategies must have the same collar valuation basis on overlapping sessions")
    daily = pd.concat({"baseline_pnl_usd": baseline[baseline_pnl],
                       "candidate_pnl_usd": candidate[candidate_pnl]}, axis=1).sort_index()
    daily["pnl_difference_usd"] = daily.candidate_pnl_usd - daily.baseline_pnl_usd
    daily["squared_error_difference_usd2"] = daily.candidate_pnl_usd.pow(2) - daily.baseline_pnl_usd.pow(2)
    daily["paired"] = daily[["baseline_pnl_usd", "candidate_pnl_usd"]].notna().all(axis=1)
    if "front_future_settlement" in baseline:
        _, regime = volatility_regime(baseline.front_future_settlement.sort_index())
        daily["volatility_regime"] = regime.reindex(daily.index, fill_value="unclassified")
    elif "front_future_settlement" in candidate:
        _, regime = volatility_regime(candidate.front_future_settlement.sort_index())
        daily["volatility_regime"] = regime.reindex(daily.index, fill_value="unclassified")

    def summarize(part):
        valid = part.loc[part.paired]
        delta = valid.squared_error_difference_usd2
        old_mse = valid.baseline_pnl_usd.pow(2).mean()
        return dict(sessions=len(part), paired_sessions=len(valid), baseline_mse_usd2=finite_number(old_mse),
                    candidate_mse_usd2=finite_number(valid.candidate_pnl_usd.pow(2).mean()),
                    mse_difference_usd2=finite_number(delta.mean()),
                    mse_difference_fraction=finite_number(delta.mean()/old_mse) if old_mse > 0 else None,
                    mean_daily_pnl_difference_usd=finite_number(valid.pnl_difference_usd.mean()),
                    candidate_wins=int((delta < 0).sum()), baseline_wins=int((delta > 0).sum()),
                    ties=int((delta == 0).sum()))

    summary = dict(overall=summarize(daily),
                   by_quarter={str(q): summarize(part) for q, part in daily.groupby(daily.index.to_period("Q"))})
    if "volatility_regime" in daily:
        summary["by_volatility_regime"] = {name: summarize(part)
                                           for name, part in daily.groupby("volatility_regime", sort=True)}
    return daily, summary
