"""Run from the repo root: python -m experiments.futures_overlay.run."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import pandas as pd

from .archive import AUDIT, SOURCE_COMMIT, TrainingMarket, check_accounting, rebalance_future
from .attribution import allocate
from .market_risk import ALPHAS, CONVENTIONS, futures_targets

OUT = AUDIT.parent / "futures_overlay"
ROTATION = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2)


def ledger(book, targets, futures, growth, lot, spread=1., blackout=0):
    pos = np.zeros(2, dtype=int)
    cash = 0.
    records = []
    for i, (q, (bid, ask, mark)) in enumerate(zip(targets, futures)):
        close = pos.copy()
        execution = 0.
        blocked = 0
        for j in range(2):
            b = mark[j] + spread * (bid[j] - mark[j])
            a = mark[j] + spread * (ask[j] - mark[j])
            if blackout and 0 < i < len(targets) - 1 and i % blackout == 0:
                a = b = np.nan
            close[j], cost = rebalance_future(pos[j], q[j], b, a, mark[j], lot)
            execution += cost
            blocked += close[j] != q[j]
        change = mark - futures[i-1, 2] if i else np.zeros(2)
        futures_pnl = pos * lot * change
        time_cost = cash * (growth[i] - 1)
        cash += (futures_pnl.sum() + execution + time_cost
                 + book.option_execution_pnl.iloc[i] + book.options_pnl.iloc[i])
        pnl = book.collar_pnl.iloc[i] + futures_pnl.sum() + execution + time_cost
        pnl += book.option_execution_pnl.iloc[i] + book.options_pnl.iloc[i]
        records.append(dict(front=int(close[0]), second=int(close[1]), futures_execution=execution,
                            futures_pnl_front=futures_pnl[0], futures_pnl_second=futures_pnl[1],
                            funding=time_cost, cash=cash, hedged_pnl=pnl, blocked=int(blocked),
                            portfolio_value=book.collar_value_usd.iloc[i] + cash,
                            turnover_front=abs(close[0]-pos[0]), turnover_second=abs(close[1]-pos[1])))
        pos = close
    result = pd.DataFrame(records, index=book.index)
    result["accounting_error"] = check_accounting(result)
    if np.any(pos):
        raise ValueError("The training tape must permit the final liquidation")
    return result


def rms(values):
    return float(np.sqrt(np.mean(np.asarray(values)**2)))


def scores(s):
    v = np.asarray(s)
    return dict(n=len(v), mse=rms(v)**2, rmse=rms(v), bias=float(v.mean()), variance=float(v.var()),
                cumulative=float(v.sum()))


def compare(old, new):
    x, y = np.asarray(old), np.asarray(new)
    diff = x*x - y*y
    scale = np.mean(x*x)
    return dict(n=len(x), mse_old=float(scale), mse_new=float(np.mean(y*y)),
                saving=float(np.mean(diff)), fraction=float(np.mean(diff) / scale) if scale else None,
                wins=int((diff > 0).sum()), ties=int((diff == 0).sum()))


def splits(old, new, key):
    frame = pd.DataFrame(dict(old=old, new=new, label=key))
    return {str(k): compare(g.old, g.new) for k, g in frame.groupby("label", observed=True)}


def bootstrap(old, new):
    x, y = np.asarray(old), np.asarray(new)
    d = x*x-y*y
    rng = np.random.default_rng(20261203)
    result = {}
    for block in (5, 10, 20):
        starts = rng.integers(0, len(d) - block + 1, (6000, int(np.ceil(len(d)/block))))
        ii = (starts[..., None] + np.arange(block)).reshape(6000, -1)[:, :len(d)]
        values = d[ii].mean(axis=1)
        result[str(block)] = np.quantile(values, [.025, .975]).tolist()
    return result


def projection(residual, x):
    found, _, _, _ = np.linalg.lstsq(x, -residual, rcond=None)
    orth = x @ ROTATION
    scale = np.sqrt(np.mean(orth**2, axis=0))
    return dict(raw_moment_condition=float(np.linalg.cond(x.T @ x / len(x))),
                level_spread_moment_condition=float(np.linalg.cond(orth.T @ orth / len(x))),
                scaled_level_spread_moment_condition=float(np.linalg.cond((orth/scale).T @ (orth/scale)/len(x))),
                level_spread_rms=scale.tolist(), positions=found.tolist(),
                level_spread_positions=(ROTATION.T @ found).tolist(),
                score=scores(residual+x@found),
                by_leg=[compare(residual, residual+x[:, j]*np.linalg.lstsq(x[:, [j]], -residual, rcond=None)[0][0])
                        for j in range(2)])


def held(row):
    return [(row[c], int(row[c.replace("_ticker", "_quantity")])) for c in row.index
            if c.startswith("held_") and c.endswith("_ticker") and pd.notna(row[c])
            and row[c.replace("_ticker", "_quantity")]]


def stress(state, portfolio, native_second, lot):
    """Fixed-book shocks plus explicit disappearances/ageing of option protection."""
    zero = np.zeros(2)
    if len(portfolio.options):
        without_front = tuple(o for o in portfolio.options if not o.weights[0] or o.proxy)
    else:
        without_front = ()
    no_front_options = replace(portfolio, options=without_front)
    collar_only = replace(portfolio, options=())
    shocks = [
        ("up", (10, 10), {}, portfolio), ("down", (-10, -10), {}, portfolio),
        ("spread_widen", (5, -5), {}, portfolio), ("spread_narrow", (-5, 5), {}, portfolio),
        ("vol_up", (0, 0), dict(level=.05), portfolio), ("vol_down", (0, 0), dict(level=-.05), portfolio),
        ("skew_up", (0, 0), dict(skew=.03), portfolio), ("skew_down", (0, 0), dict(skew=-.03), portfolio),
        ("rho_down", (0, 0), dict(rho=-.15), portfolio), ("rho_up", (0, 0), dict(rho=.15), portfolio),
        ("selloff_combined", (-10, -8), dict(level=.05, skew=-.03, rho=-.15), portfolio),
        ("selloff_extended_90", (-10, -8), dict(level=.05, skew=-.03, rho=-.15, days=90), portfolio),
        ("selloff_extended_180", (-10, -8), dict(level=.05, skew=-.03, rho=-.15, days=180), portfolio),
        ("front_options_absent", (5, -5), {}, no_front_options),
        ("all_options_absent", (-5, -5), {}, collar_only),
        ("all_options_absent_longer", (-5, -5), dict(days=180), collar_only),
    ]
    rows = []
    for name, d, params, p in shocks:
        moves = np.array(d)
        for conv in CONVENTIONS[:2]:
            # If maturities were longer, reset risk from that state before trading.
            days = params.get("days", 0)
            center = p.values(zero, conv, days=days).sum()
            shock_pnl = p.values(moves, conv, **params).sum() - center
            dx = p.forwards[0]*.0001
            up = p.values(np.array([dx, 0.]), conv, days=days).sum()
            down = p.values(np.array([-dx, 0.]), conv, days=days).sum()
            delta = (up-down)/(2*dx)
            for a in ALPHAS:
                front = round(-a*delta/lot)
                pnl = shock_pnl + lot*np.dot([front, native_second], moves)
                rows.append(dict(date=state.today, convention=conv, scenario=name, alpha=a, pnl=pnl,
                                 delta_front=delta, front_lots=front, option_count=len(p.options)))
    return rows


def metrics(book, base, strategy, risk, conv):
    f = strategy
    q = f[["front", "second"]].to_numpy()
    d = risk[[f"{conv}_net_front", f"{conv}_net_second"]].to_numpy()
    actual = d + q*risk.attrs["lot"]
    f = f.assign(delta_front=actual[:,0], delta_second=actual[:,1],
                 level_delta=actual.sum(axis=1), spread_delta=(actual[:,0]-actual[:,1])/2)
    net = base.hedged_pnl
    vals = scores(f.hedged_pnl)
    vals.update(paired=compare(net, f.hedged_pnl), bootstrap=bootstrap(net, f.hedged_pnl),
                futures_cost=-float(f.futures_execution.sum()),
                total_execution=-float(f.futures_execution.sum()+book.option_execution_pnl.sum()),
                turnover=f[["turnover_front", "turnover_second"]].sum().astype(int).tolist(),
                peak=np.abs(q).max(axis=0).tolist(),
                blocked=int(f.blocked.gt(0).sum()),
                max_reconciliation=float(f.accounting_error.abs().max()),
                delta_post_rms=[rms(actual[:,j]) for j in range(2)],
                level_delta_rms=rms(f.level_delta), spread_delta_rms=rms(f.spread_delta),
                contributors=f.hedged_pnl.pow(2).nlargest(5).div(f.hedged_pnl.pow(2).sum()).rename(index=str).to_dict(),
                quarter=splits(net, f.hedged_pnl, book.index.to_period("Q")),
                call_moneyness=splits(net, f.hedged_pnl, risk.call_bucket),
                maturity=splits(net, f.hedged_pnl, risk.maturity_bucket),
                walk_forward={str(d.date()): compare(net.iloc[i:i+45], f.hedged_pnl.iloc[i:i+45])
                              for i, d in enumerate(book.index) if i>=60 and (i-60)%45==0})
    return f, vals


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    tape = AUDIT / "c23884c_18_2" / "replay.csv"
    market = TrainingMarket()
    if not tape.is_file():
        from backtest.run_backtest_leg_hedging import run_backtest_leg_hedging
        book = run_backtest_leg_hedging(market.dates, market.settings, market.spot, market.smiles,
                                        market.trading, **market.kw)
        tape.parent.mkdir(exist_ok=True, parents=True)
        book.to_csv(tape)
    book = pd.read_csv(tape, index_col="date", parse_dates=True)
    assert len(book) == 297 and book.hedged_pnl.notna().all()
    assert book.index.equals(market.dates)
    book["collar_value_usd"] = book.collar_value_per_barrel * market.barrels
    raw_futures = market.spot[["bid", "ask", "settlement"]].unstack().reindex(book.index)
    fut = np.stack([raw_futures[field].reindex(columns=market.contracts).to_numpy()
                    for field in ("bid", "ask", "settlement")], axis=1)
    growth = market.kw["sofr"].cash_growth.to_numpy()
    native_q = book[["position_april", "position_may"]].to_numpy(dtype=int, copy=True)
    native = ledger(book, native_q, fut, growth, market.lot)
    np.testing.assert_allclose(native.hedged_pnl, book.hedged_pnl, rtol=0., atol=2e-7)
    baseline_q = native_q.copy()
    baseline_q[:,0] = 0
    base = ledger(book, baseline_q, fut, growth, market.lot)
    expected = 443_806_178.10913557
    np.testing.assert_allclose(scores(base.hedged_pnl)["mse"], expected, atol=.001, rtol=0.)
    risk_rows, attribution, stress_rows = [], [], []
    prev_state = None
    prev_book = ()
    for i, (today, row) in enumerate(book.iterrows()):
        active = held(row)
        state = market.collar(today)
        portfolio = market.portfolio(state, active)
        zero = np.zeros(2)
        shape = portfolio.values(zero, "sticky_moneyness")
        np.testing.assert_allclose(shape[0], row.collar_value_usd, rtol=0., atol=1e-6)
        for conv in CONVENTIONS[1:]:
            np.testing.assert_allclose(shape, portfolio.values(zero, conv), rtol=0., atol=1e-6)
        result = dict(date=today, held_count=len(active), proxy_count=sum(o.proxy for o in portfolio.options),
                      absent_curve_count=sum(len(o.strikes)<2 for o in portfolio.options),
                      maturity_days=(market.kw["payment_date"]-today).days,
                      moneyness=np.log(state.forwards[0]/row.target_call_strike)
                      if pd.notna(row.target_call_strike) and row.target_call_strike>0 else np.nan,
                      previous_front_pnl=native.futures_pnl_front.iloc[i])
        for conv in CONVENTIONS:
            delta, components = portfolio.delta(conv, .0001)
            finer, _ = portfolio.delta(conv, .00005)
            result[f"{conv}_bump_error"] = np.abs(delta-finer).max()
            for j, leg in enumerate(("front", "second")):
                result[f"{conv}_net_{leg}"] = delta[j]
                result[f"{conv}_collar_{leg}"] = components[0,j]
                result[f"{conv}_options_{leg}"] = delta[j]-components[0,j]
                result[f"{conv}_native_post_{leg}"] = delta[j]+native_q[i,j]*market.lot
                result[f"{conv}_benchmark_post_{leg}"] = delta[j]+baseline_q[i,j]*market.lot
            after = delta + market.lot*baseline_q[i]
            result[f"{conv}_benchmark_level"] = after.sum()
            result[f"{conv}_benchmark_spread"] = (after[0]-after[1])/2
        risk_rows.append(result)
        attribution.append(allocate(market, prev_state, state, prev_book, row.option_execution_pnl,
                                    row.collar_pnl, row.options_pnl))
        if i in (0, 25, 50, 75, 100, 125, 150, 175, 200, 225, 250, 275):
            stress_rows.extend(stress(state, portfolio, baseline_q[i,1], market.lot))
        prev_state = state
        prev_book = [(ticker, o) for (ticker, _), o in zip(active, portfolio.options)]
        if (i+1) % 50 == 0:
            print(f"Revalued {i+1} frozen option books", flush=True)

    risk = pd.DataFrame(risk_rows).set_index("date")
    risk.attrs["lot"] = market.lot
    risk["call_bucket"] = pd.cut(risk.moneyness.shift(), [-np.inf,-.35,-.2,-.10,.10,np.inf]).astype("string").fillna("unclassified")
    risk["maturity_bucket"] = pd.cut(risk.maturity_days.shift(), [-1,90,180,270,500]).astype("string").fillna("unclassified")
    for conv in CONVENTIONS[:2]:
        for leg in ("front", "second"):
            risk[f"{conv}_minus_legacy_{leg}"] = risk[f"{conv}_net_{leg}"] - risk[f"legacy_net_{leg}"]
    risk.to_csv(OUT/"daily_delta.csv")
    pd.DataFrame(stress_rows).to_csv(OUT/"synthetic_stress.csv", index=False)

    base.to_csv(OUT/"benchmark_daily.csv")
    summary = {"benchmark_sha256": sha256((OUT/"benchmark_daily.csv").read_bytes()).hexdigest(),
               "option_book_sha256": sha256(tape.read_bytes()).hexdigest(),
               "roll": market.settings["schedule"].future_ticker.value_counts().to_dict(),
               "put_strike":market.settings["Kp"], "source_commit":SOURCE_COMMIT,
               "metrics": {}, "attribution": {}}
    all_pnl = {}
    for conv in CONVENTIONS:
        d = risk[f"{conv}_net_front"].to_numpy()
        for a in ALPHAS:
            target = futures_targets(baseline_q, d, a, market.lot)
            actual = ledger(book, target, fut, growth, market.lot)
            if a == 0:
                pd.testing.assert_frame_equal(actual, base, check_exact=True)
            if conv == "legacy" and a == 1:
                np.testing.assert_array_equal(target, native_q)
                pd.testing.assert_frame_equal(actual, native, check_exact=True)
            name = f"{conv}_{a:.2f}"
            actual, result = metrics(book, base, actual, risk, conv)
            summary["metrics"][name] = result
            all_pnl[name] = actual.hedged_pnl
            result["execution_stress"] = {}
            for label, widen, missing in (("wide2x",2.,0),("wide3x",3.,0),("one_in_five",1.,5),("combined",2.,5)):
                s = ledger(book, target, fut, growth, market.lot, widen, missing)
                b = ledger(book, baseline_q, fut, growth, market.lot, widen, missing)
                result["execution_stress"][label] = dict(paired=compare(b.hedged_pnl,s.hedged_pnl),
                    blocked=int(s.blocked.gt(0).sum()), peak=s[["front","second"]].abs().max().astype(int).tolist())
            parts = pd.DataFrame(attribution, index=book.index)
            q_prev = actual[["front","second"]].shift(fill_value=0).to_numpy()
            df = np.diff(fut[:,2,:], axis=0, prepend=fut[:1,2,:])
            levels = df.mean(axis=1)
            curve_spread = df[:,0]-df[:,1]
            parts["curve_level"] += market.lot*q_prev.sum(axis=1)*levels
            parts["calendar_spread"] += .5*market.lot*(q_prev[:,0]-q_prev[:,1])*curve_spread
            parts["funding"] = actual.funding
            parts["futures_execution"] = actual.futures_execution
            error = float((parts.sum(axis=1)-actual.hedged_pnl).abs().max())
            assert error < 1e-6
            mom = parts.T@parts/len(parts)
            summary["attribution"][name] = dict(error=error, net=mom.sum(axis=1).to_dict(),
                                                  standalone=pd.Series(np.diag(mom),index=mom.index).to_dict())
            if (conv=="sticky_moneyness" and a==0) or (conv in CONVENTIONS[:2] and a==.25):
                parts.to_csv(OUT/f"attribution_{name}.csv")
                mom.to_csv(OUT/f"second_moments_{name}.csv")
            actual.to_csv(OUT/f"positions_{name}.csv")
    pd.DataFrame(all_pnl).to_csv(OUT/"paired_pnl.csv")

    x = market.lot*np.diff(fut[:,2,:], axis=0, prepend=fut[:1,2,:])
    e = base.hedged_pnl.to_numpy()
    summary["projection_ex_post"] = projection(e, x)
    summary["projection_quarters_ex_post"] = {str(q):projection(e[sel], x[sel])
        for q in book.index.to_period("Q").unique() if (sel:=book.index.to_period("Q")==q).sum() > 2}
    summary["causal_market_condition"] = [
        dict(date=str(date.date()), condition=float(np.linalg.cond(x[i-60:i].T @ x[i-60:i] / 60)))
        for i,date in enumerate(book.index) if i>=60]
    summary["risk"] = {conv:{leg:dict(pre_rms=rms(risk[f"{conv}_net_{leg}"]),
                                       post_baseline_rms=rms(risk[f"{conv}_benchmark_post_{leg}"]),
                                       post_legacy_rms=rms(risk[f"{conv}_native_post_{leg}"]),
                                       max_pre=float(risk[f"{conv}_net_{leg}"].abs().max()))
                              for leg in ("front","second")} for conv in CONVENTIONS}
    summary["native_front_pnl_mse"] = float(native.futures_pnl_front.pow(2).mean())
    summary["native_front_pnl_cross_twice"] = float(2*(native.futures_pnl_front*base.hedged_pnl).mean())
    summary["diagnostics"] = dict(proxy_sessions=int(risk.proxy_count.gt(0).sum()),
        low_slope_support_sessions=int(risk.absent_curve_count.gt(0).sum()),
        bump_errors={conv:float(risk[f"{conv}_bump_error"].max()) for conv in CONVENTIONS})
    (OUT/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Completed controlled experiment with {len(book)} sessions.", flush=True)


if __name__ == "__main__":
    run()




