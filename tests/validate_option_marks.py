"""Controllo del fallback sui ticker effettivamente scelti: nasconde il prezzo target.

Eseguire dopo il backtest: python -m tests.validate_option_marks --backtest ...
Non seleziona parametri e non certifica dati mancanti: misura gli errori osservabili.
"""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import pandas as pd

from backtest.option_marks import model_option_quote
from preprocessing.market_data import prepare_market_data


def validate_option_marks(quotes, raw, spot, tickers, dates):
    """Leave-one-ticker-out, stessa data/future/scadenza, nessuna IV target.

    Include anche quotazioni target escluse dal filtro IV. Le variazioni sono
    confrontate solo fra sedute consecutive, mai attraverso buchi di dati.
    """
    dates = pd.DatetimeIndex(dates).sort_values()
    session = {day: index for index, day in enumerate(dates)}
    rows = []
    targets = raw.loc[raw.option_ticker.isin(tickers) & raw.date.isin(dates)]
    for day, daily_raw in targets.groupby('date'):
        daily = quotes.loc[quotes.date == day]
        for _, option in daily_raw.iterrows():
            if not np.isfinite(option.settlement_price) or option.settlement_price < 0:
                continue
            record = dict(date=day, ticker=option.option_ticker,
                          observed=float(option.settlement_price), session=session[day])
            try:
                estimate = model_option_quote(day, option, daily, spot)
                record.update(estimated=float(estimate.settlement_price),
                              extrapolated=bool(estimate.iv_extrapolated), error=None)
            except ValueError as exc:
                record.update(estimated=np.nan, extrapolated=None, error=str(exc))
            rows.append(record)
    result = pd.DataFrame(rows).sort_values(['ticker', 'date'])
    result['price_error'] = result.estimated - result.observed
    grouped = result.groupby('ticker')
    consecutive = grouped.session.diff().eq(1)
    result['change_error'] = grouped.price_error.diff().where(consecutive)
    return result


def validation_summary(result):
    summary = {'observations': len(result), 'failed_estimates': int(result.estimated.isna().sum()),
               'units': 'USD/barrel; change errors only on consecutive market sessions',
               'limitation': 'Observed-date validation, not proof of accuracy in long missing-data gaps.'}
    for label, subset in [('all', result), ('interpolated', result.loc[result.extrapolated.eq(False)]),
                          ('extrapolated', result.loc[result.extrapolated.eq(True)])]:
        errors = subset.price_error.dropna()
        changes = subset.change_error.dropna()
        summary[label] = dict(
            count=len(errors), price_mae=float(errors.abs().mean()) if len(errors) else None,
            price_max_abs=float(errors.abs().max()) if len(errors) else None,
            consecutive_changes=len(changes),
            change_rmse=float(np.sqrt(changes.pow(2).mean())) if len(changes) else None)
    return summary


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--backtest', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, default=Path('..'))
    args = parser.parse_args()
    backtest = pd.read_csv(args.backtest, parse_dates=['date'])
    ticker_columns = [c for c in backtest if c.startswith('held_') and c.endswith('_ticker')]
    tickers = set(backtest[ticker_columns].stack().dropna())
    quotes, spot = prepare_market_data(args.data_dir, backtest.date.min(), ('COJ21', 'COK21'), all_options=True)
    raw = pd.read_parquet(args.data_dir / 'unpivoted_bid_offer_train_clean.parquet')
    raw['date'] = pd.to_datetime(raw.date)
    raw['expiration'] = pd.to_datetime(raw.expiration)
    result = validate_option_marks(quotes, raw, spot, tickers, backtest.date)
    result.to_csv(args.backtest.parent / 'mark_validation.csv', index=False)
    summary = validation_summary(result)
    (args.backtest.parent / 'mark_validation_summary.json').write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(summary, indent=2))
