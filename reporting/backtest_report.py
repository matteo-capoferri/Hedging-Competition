import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backtest.pnl_attribution import COMPONENTS, PREFIX
from reporting.performance import finite_number, performance, volatility_regime


def smile_statistics(backtest):
    report = {}
    for leg in ("april", "may"):
        column = f"smile_{leg}_source"
        if column not in backtest:
            continue
        source = backtest[column].dropna()
        active = source.loc[source != "inactive"]
        counts = {key: int(count) for key, count in active.value_counts().items()}
        stale = source.isin(("carried", "atm_updated", "proxy_updated"))
        stale_ages = backtest.loc[stale[stale].index, f"smile_{leg}_age_sessions"]
        stale_runs = stale.groupby((~stale).cumsum()).sum()
        report[leg] = {
            "active_sessions": len(active),
            "source_counts": counts,
            "source_frequencies": {key: count / len(active) for key, count in counts.items()},
            "mean_stale_shape_age_sessions": finite_number(stale_ages.mean()),
            "max_stale_shape_age_sessions": finite_number(stale_ages.max()),
            "longest_supported_stale_run_sessions": int(stale_runs.max()) if len(stale_runs) else 0,
            "quality_counts": backtest.loc[active.index, f"smile_{leg}_quality"].value_counts().to_dict(),
        }
    return report


def lagged_risk_moves(backtest):
    """Approximate daily futures risk with the previous close's actual book."""
    move_a = backtest.front_future_settlement.diff()
    move_b = backtest.second_future_settlement.diff()
    risk_columns = ["risk_post_delta_april", "risk_post_delta_may", "risk_post_gamma_april",
                    "risk_post_gamma_may", "risk_post_cross_gamma"]
    prior = backtest[risk_columns].shift(1)
    delta_pnl = prior.risk_post_delta_april * move_a + prior.risk_post_delta_may * move_b
    gamma_pnl = .5 * (prior.risk_post_gamma_april * move_a.pow(2)
                      + 2 * prior.risk_post_cross_gamma * move_a * move_b
                      + prior.risk_post_gamma_may * move_b.pow(2))
    return {"lagged_delta_pnl_approx_usd": delta_pnl, "lagged_gamma_pnl_approx_usd": gamma_pnl}


def save_attribution_report(backtest, output_dir):
    columns = [PREFIX + name for name in COMPONENTS]
    pnl = backtest["hedged_pnl"]
    values = backtest.loc[pnl.notna(), columns]
    if not np.allclose(values.sum(axis=1, skipna=False), pnl.loc[values.index], atol=1e-6, rtol=0.):
        raise ValueError("The daily attribution export does not reconcile with P&L")
    x = values.to_numpy()
    moments = (x.T @ x / len(x)) if len(x) else np.full((len(columns), len(columns)), np.nan)
    if len(x) and not np.isclose(moments.sum(), pnl.loc[values.index].pow(2).mean(), rtol=1e-12):
        raise ValueError("The second moment matrix does not reconcile with MSE")
    matrix = pd.DataFrame(moments, index=COMPONENTS, columns=COMPONENTS)
    matrix.rename_axis("component").to_csv(output_dir / "attribution_second_moments.csv")
    contributions = matrix.sum(axis=1, skipna=False)
    mse = contributions.sum(skipna=False)
    components = pd.DataFrame({
        "bias_usd": values.mean().to_numpy(),
        "mean_absolute_pnl_usd": values.abs().mean().to_numpy(),
        "standalone_mse_usd2": np.diag(moments),
        "net_mse_contribution_usd2": contributions,
        "net_mse_share": contributions / mse if mse > 0 else np.nan,
    }, index=matrix.index)
    components.rename_axis("component").to_csv(output_dir / "attribution_components.csv")
    summary = {
        "paired_intervals": len(values),
        "max_reconciliation_error_usd": finite_number(backtest.attribution_error.abs().max()),
        "attribution_status_counts": backtest.attribution_status.value_counts().to_dict(),
        "unsupported_option_intervals": int(backtest.attribution_options_unsupported.sum()),
        "net_mse_share": {key: finite_number(value) for key, value in components.net_mse_share.items()},
    }
    if "attribution_options" in backtest.attrs:
        detail = pd.DataFrame(backtest.attrs["attribution_options"])
        if detail.empty:
            detail = pd.DataFrame(columns=["date", "leg", "ticker", "lots_t_minus_1"])
        else:
            summary["option_mark_sources"] = detail.current_mark_source.value_counts().to_dict()
            summary["option_theory_sources"] = detail.current_theory_source.value_counts().to_dict()
            summary["option_smile_splits"] = detail.smile_split.value_counts().to_dict()
            column = PREFIX + "smile_shape"
            if column in detail:
                option_shapes = detail.groupby(["leg", "date"])[column].sum()
                shares = {}
                for name, by_leg in option_shapes.groupby(level="leg"):
                    aligned = by_leg.droplevel("leg").reindex(values.index, fill_value=0.)
                    shares[name] = (finite_number((aligned * pnl.loc[values.index]).sum() / (len(x) * mse))
                                    if mse > 0 else None)
                summary["option_shape_net_mse_share_by_leg"] = shares
        detail.to_csv(output_dir / "attribution_options.csv", index=False)
    summary["lagged_risk_approximation"] = {}
    for name, approximation in lagged_risk_moves(backtest).items():
        paired = pd.concat([approximation.rename("approximation"), pnl], axis=1).dropna()
        denominator = paired.hedged_pnl.pow(2).mean()
        summary["lagged_risk_approximation"][name] = {
            "paired_sessions": len(paired),
            "rms_usd": finite_number(np.sqrt(paired.approximation.pow(2).mean())),
            "net_mse_share": finite_number((paired.approximation * paired.hedged_pnl).mean() / denominator)
                             if denominator > 0 else None,
        }
    return summary


def save_backtest_report(backtest, output_dir):
    """Esporta i risultati gia' calcolati, senza rivalutare il portafoglio."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    daily = backtest
    if "front_future_settlement" in backtest:
        vol, regimes = volatility_regime(backtest.front_future_settlement)
        daily = backtest.assign(lagged_realized_volatility=vol, volatility_regime=regimes)
    attributed = PREFIX + "issuance" in backtest
    if attributed:
        daily = daily.assign(**lagged_risk_moves(backtest))
    daily.to_csv(output_dir / "daily_backtest.csv")
    worst_dates = backtest["hedged_pnl"].pow(2).nlargest(10).index
    daily.loc[worst_dates].to_csv(output_dir / "worst_days.csv")
    summary = {
        "sessions": len(backtest),
        "start": str(backtest.index[0].date()),
        "end": str(backtest.index[-1].date()),
        "hedged_mean_squared_pnl_usd2": finite_number(backtest.hedged_pnl.pow(2).mean(skipna=False)),
        "hedged_mse_supported_sessions_usd2": finite_number(backtest.hedged_pnl.pow(2).mean()),
        "unhedged_mean_squared_pnl_usd2": finite_number(backtest.collar_pnl.pow(2).mean(skipna=False)),
        "daily_pnl_supported_sessions": int(backtest.hedged_pnl.notna().sum()),
        "cumulative_pnl_usd": finite_number(backtest.portfolio_value.iloc[-1]),
        "final_portfolio_value_usd": finite_number(backtest.portfolio_value.iloc[-1]),
        "execution_pnl_usd": float(backtest["execution_pnl"].sum()),
        "option_execution_pnl_usd": float(backtest["option_execution_pnl"].sum()),
        "options_pnl_usd": float(backtest["options_pnl"].sum()),
        "interest_pnl_usd": float(backtest["interest_pnl"].sum()),
        # Monitoraggio contabile dei dati reali; le diagnostiche degli ordini sono nei test.
        "max_accounting_error_usd": finite_number(backtest.accounting_error.abs().max()),
    }
    summary["strategy"] = backtest.attrs.get("strategy", "unspecified")
    summary["runtime_seconds"] = backtest.attrs.get("runtime_seconds")
    summary["attribution_seconds"] = backtest.attrs.get("attribution_seconds")
    summary["total_execution_cost_usd"] = -(summary["execution_pnl_usd"] + summary["option_execution_pnl_usd"])
    for instrument in ("futures", "options"):
        column = f"{instrument}_turnover_lots"
        if column in backtest:
            summary[column] = int(backtest[column].sum())
    summary["performance"] = performance(backtest, components=tuple(PREFIX + n for n in COMPONENTS) if attributed else ())
    if attributed:
        summary["attribution"] = save_attribution_report(backtest, output_dir)
    if "collar_valuation_unsupported" in backtest:
        summary["unsupported_collar_sessions"] = int(backtest.collar_valuation_unsupported.sum())
        summary["smile_fallbacks"] = smile_statistics(backtest)
    if "model_option_marks" in backtest:
        summary["days_with_model_option_marks"] = int(backtest.model_option_marks.gt(0).sum())
        summary["days_with_extrapolated_option_ivs"] = int(backtest.extrapolated_option_ivs.gt(0).sum())
        summary["option_mark_sources"] = {}
        for leg in ("put", "call", "may"):
            source = f"held_{leg}_mark_source"
            if source in backtest:
                summary["option_mark_sources"][leg] = {
                    "post_trade_source_counts": backtest[source].value_counts().to_dict(),
                    "stale_holding_sessions": int(backtest[f"{leg}_stale_sessions"].gt(0).sum()),
                    "longest_stale_holding_sessions": int(backtest[f"{leg}_stale_sessions"].max()),
                }
        summary["valuation_basis"] = (
            "Current settlements; missing marks use same-day same-expiry Black IV. "
            "Model marks also simulate futures-style cash settlement and funding. "
            "Results with model marks require independent validation."
        )
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )

    fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True)
    backtest["portfolio_value"].plot(ax=axes[0], title="Valore del portafoglio")
    axes[0].set_ylabel("USD")
    backtest["hedged_pnl"].plot(ax=axes[1], title="P&L giornaliero")
    axes[1].set_ylabel("USD")
    backtest[["collar_pnl", "hedged_pnl"]].pow(2).plot(
        ax=axes[2], title="P&L giornaliero al quadrato"
    )
    axes[2].set_ylabel("USD squared")
    backtest[["position_april", "position_may"]].plot(
        ax=axes[3], title="Posizioni futures", drawstyle="steps-post"
    )
    axes[3].set_ylabel("Contratti")
    for axis in axes:
        axis.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "backtest.png", dpi=150)
    plt.close(fig)
    return summary
