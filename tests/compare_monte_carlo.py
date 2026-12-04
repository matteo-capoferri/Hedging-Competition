"""Confronto manuale: python -m tests.compare_monte_carlo --benchmark-only."""
from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter
from types import FunctionType

import numpy as np
import pandas as pd

from backtest.backtesting import prepare_day
from backtest.run_backtest_leg_hedging import run_backtest_leg_hedging
from config import add_data_args, selected_config
from main import load_market
from experiments.nig.run import metrics
from sensitivities.collar_leg_sensitivities import collar_leg_sensitivities


def main(config, paths, seeds, benchmark_only):
    output = Path(__file__).resolve().parents[1]/'output'/'monte_carlo'
    output.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    args, kwargs = load_market(config)
    dates, arguments, spot, smiles, quotes = args
    print(f'Caricamento: {perf_counter()-start:.1f} s', flush=True)
    if benchmark_only:
        rows = []
        for day in dates[[0, len(dates)//2, len(dates)-2]]:
            _, daily, _ = prepare_day(day, arguments, spot, quotes, kwargs['sofr'], kwargs['payment_date'])
            for method in ('mm', 'MonteCarlo'):
                for count in ([paths] if method == 'mm' else sorted({paths, 100000})):
                    start = perf_counter()
                    legs = collar_leg_sensitivities(day, dict(daily, method=method, n_paths=count, seed=seeds[0]), spot, smiles)
                    row = dict(date=str(day.date()), method=method, paths=count, seconds=perf_counter()-start,
                               value=sum(leg['value'] for leg in legs.values()),
                               deltas=(legs['put']['deltas']+legs['call']['deltas']).tolist(),
                               vegas=(legs['put']['vegas']+legs['call']['vegas']).tolist())
                    rows.append(row)
                    print(json.dumps(row), flush=True)
        (output/'timing.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
        return

    start = perf_counter()
    # Keep the historical common valuation for this pricing-model experiment.
    kwargs["smile_policy"] = None
    baseline = run_backtest_leg_hedging(*args, **kwargs)
    baseline.to_csv(output/'mm.csv')
    report = dict(mm=dict(**metrics(baseline), seconds=perf_counter()-start), monte_carlo={})
    for seed in seeds:
        diagnostics = []

        def greeks(today, settings, spot, smiles):
            reference = collar_leg_sensitivities(today, settings, spot, smiles)
            simulated = collar_leg_sensitivities(today,
                dict(settings, method='MonteCarlo', n_paths=paths, seed=seed), spot, smiles)
            diagnostics.append(dict(date=today, mc_value=sum(v['value'] for v in simulated.values()),
                                    mm_value=sum(v['value'] for v in reference.values())))
            # Cambiano solo le coperture: medesimo contratto e medesima valorizzazione MM.
            for name in reference:
                reference[name]['deltas'] = simulated[name]['deltas']
                reference[name]['vegas'] = simulated[name]['vegas']
            if len(diagnostics) % 50 == 0:
                print(f'Seed {seed}: {len(diagnostics)} sedute', flush=True)
            return reference

        original = run_backtest_leg_hedging
        run = FunctionType(original.__code__, dict(original.__globals__, collar_leg_sensitivities=greeks),
                           original.__name__, original.__defaults__, original.__closure__)
        run.__kwdefaults__ = original.__kwdefaults__
        start = perf_counter()
        frame = run(*args, **kwargs)
        elapsed = perf_counter()-start
        np.testing.assert_array_equal(frame.collar_value_per_barrel, baseline.collar_value_per_barrel)
        if not frame.filter(regex='held_.*quantity|position_').iloc[-1].eq(0).all():
            raise ValueError('Posizioni finali aperte')
        frame.to_csv(output/f'mc_{paths}_{seed}.csv')
        pd.DataFrame(diagnostics).to_csv(output/f'prices_{paths}_{seed}.csv', index=False)
        result = dict(**metrics(frame), seconds=elapsed,
                      mse_change_percent=100*(frame.hedged_pnl.pow(2).mean()/report['mm']['mse']-1))
        report['monte_carlo'][str(seed)] = result
        report['paths'] = paths
        (output/f'summary_{paths}.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--paths', type=int, default=25000)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 7])
    parser.add_argument('--benchmark-only', action='store_true')
    add_data_args(parser)
    cli = parser.parse_args()
    main(selected_config(cli), cli.paths, cli.seeds, cli.benchmark_only)
