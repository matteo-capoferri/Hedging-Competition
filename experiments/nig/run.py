"""Esecuzione: python -m experiments.nig.run --paths 32768 --seed 42."""
from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from main import DATA_DIR, SOFR_FILE, EMISSION_DATE, CONTRACTS, CALL_STRIKE
from backtest.run_backtest_leg_hedging import run_backtest_leg_hedging
from models.estimate_rho import estimate_rho
from models.extract_smile import extract_smile
from preprocessing.build_calendar import build_calendar
from preprocessing.market_data import prepare_market_data
from preprocessing.sofr import prepare_sofr
from pricing.calculate_collar_strike_mm import calculate_collar_strike_mm
from .engine import NIGHedge, run_with_nig
from .model import Settings


def load_market(data_dir):
    quotes, spot = prepare_market_data(data_dir, EMISSION_DATE, CONTRACTS, all_options=True)
    smiles = extract_smile(quotes.loc[quotes.actual_underlying_ticker.isin(CONTRACTS)])
    _, future, steps = build_calendar(EMISSION_DATE, CONTRACTS)
    strike = calculate_collar_strike_mm(
        *(spot.at[(EMISSION_DATE, c), 'settlement'] for c in CONTRACTS),
        smiles, EMISSION_DATE, CONTRACTS, future, steps, CALL_STRIKE,
        correlation=estimate_rho(EMISSION_DATE, spot, CONTRACTS))
    dates = spot.index.get_level_values('date').unique().sort_values()
    dates = dates[(dates >= EMISSION_DATE) & (dates <= future.date.max())]
    raw = pd.read_parquet(data_dir/'unpivoted_bid_offer_train_clean.parquet',
                         columns=['date', 'option_ticker', 'settlement_price', 'option_bid', 'option_ask'])
    raw['date'] = pd.to_datetime(raw.date)
    args = (dates, dict(Kp=strike, Kc=CALL_STRIKE, contracts=CONTRACTS), spot, smiles, quotes)
    kwargs = dict(sofr=prepare_sofr(SOFR_FILE, dates), payment_date=future.date.max(), market_quotes=raw)
    return args, kwargs


def metrics(frame):
    return dict(sessions=len(frame), mse=float(frame.hedged_pnl.pow(2).mean()),
                cumulative_pnl=float(frame.hedged_pnl.sum()),
                worst_daily_loss=float(frame.hedged_pnl.min()),
                execution_cost=float(-(frame.execution_pnl+frame.option_execution_pnl).sum()),
                max_accounting_error=float(frame.accounting_error.abs().max()))


def main(data_dir, settings):
    output = Path(__file__).resolve().parent/'output'/f'paths_{settings.paths}_seed_{settings.seed}'
    output.mkdir(parents=True, exist_ok=True)
    args, kwargs = load_market(data_dir)
    print('Dati caricati; backtest GBM di riferimento', flush=True)
    baseline = run_backtest_leg_hedging(*args, **kwargs)
    baseline.to_csv(output/'gbm.csv')
    hedge = NIGHedge(args[-1], settings)
    result = run_with_nig(hedge, *args, **kwargs)
    result.to_csv(output/'nig.csv')
    diagnostics = pd.DataFrame(hedge.records).set_index('date')
    diagnostics.to_csv(output/'diagnostics.csv')
    if not np.isfinite(result.hedged_pnl).all():
        raise ValueError('P&L non finito')
    if not np.allclose(result.collar_value_per_barrel, baseline.collar_value_per_barrel, rtol=0, atol=1e-12):
        raise ValueError('La valorizzazione comune è cambiata')
    report = dict(settings=asdict(settings), put_strike=args[1]['Kp'], gbm=metrics(baseline),
                  nig=metrics(result), reasons=diagnostics.reason.value_counts().to_dict())
    report['mse_change_percent'] = 100*(report['nig']['mse']/report['gbm']['mse']-1)
    # Sottoperiodi descrittivi; non sono anni indipendenti fuori campione.
    report['by_year'] = {str(year): dict(gbm=metrics(baseline.loc[part.index]), nig=metrics(part))
                         for year, part in result.groupby(result.index.year)}
    (output/'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DATA_DIR)
    parser.add_argument('--paths', type=int, default=Settings.paths)
    parser.add_argument('--seed', type=int, default=Settings.seed)
    cli = parser.parse_args()
    main(cli.data_dir, Settings(paths=cli.paths, seed=cli.seed))
