"""Replay the same option strategy with periodic loss of executable quotes."""
import json
import warnings

import numpy as np

from .archive import TrainingMarket
from .market_risk import ALPHAS, CONVENTIONS, blended_second_targets, futures_targets
from .run import OUT, compare, held, ledger, scores
from backtest.run_backtest_leg_hedging import run_backtest_leg_hedging


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    market = TrainingMarket()
    unavailable = market.dates[5:-2:5]
    mark = market.raw.copy()
    mark.loc[mark.date.isin(unavailable), ["option_bid", "option_ask"]] = np.nan
    trade = market.trading.loc[~market.trading.date.isin(unavailable)]
    settings = dict(market.kw, marking_quotes=mark)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r".*: using filtered quote.*", category=RuntimeWarning)
        book = run_backtest_leg_hedging(market.dates, market.settings, market.spot, market.smiles, trade, **settings)
    book["collar_value_usd"] = book.collar_value_per_barrel * market.barrels
    raw_futures = market.spot[["bid", "ask", "settlement"]].unstack().reindex(book.index)
    fut = np.stack([raw_futures[field].reindex(columns=market.contracts).to_numpy()
                    for field in ("bid", "ask", "settlement")], axis=1)
    growth = market.kw["sofr"].cash_growth.to_numpy()
    native = book[["position_april", "position_may"]].to_numpy(dtype=int, copy=True)
    native_replay = ledger(book, native, fut, growth, market.lot)
    np.testing.assert_allclose(native_replay.hedged_pnl, book.hedged_pnl, atol=2e-7, rtol=0.)
    native[:, 0] = 0
    base = ledger(book, native, fut, growth, market.lot)
    values = {conv: [] for conv in CONVENTIONS[:2]}
    for today, row in book.iterrows():
        p = market.portfolio(market.collar(today), held(row))
        for conv in values:
            values[conv].append(p.delta(conv, .0001)[0])
    result = {"blackout_sessions": len(unavailable), "mark_model_sessions": int(book.model_option_marks.gt(0).sum()),
              "baseline": scores(base.hedged_pnl), "strategies": {}}
    for conv, delta in values.items():
        for alpha in ALPHAS:
            target = futures_targets(native, np.array(delta)[:, 0], alpha, market.lot)
            s = ledger(book, target, fut, growth, market.lot)
            result["strategies"][f"{conv}_{alpha:.2f}"] = compare(base.hedged_pnl, s.hedged_pnl)
    result["second_only"] = {}
    for conv, delta in values.items():
        for alpha in (.5, 1.):
            target = blended_second_targets(native, np.array(delta)[:, 1], alpha, market.lot)
            s = ledger(book, target, fut, growth, market.lot)
            result["second_only"][f"{conv}_{alpha:.2f}"] = compare(base.hedged_pnl, s.hedged_pnl)
    (OUT/"option_blackout.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("Completed option quote blackout", flush=True)


if __name__ == "__main__":
    main()



