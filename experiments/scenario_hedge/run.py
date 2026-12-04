"""python -m experiments.scenario_hedge.run --penalties 0.5 1 2"""
from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from backtest.run_backtest_leg_hedging import run_backtest_leg_hedging
from config import add_data_args, selected_config
from main import load_market
from experiments.nig.run import metrics
from .experiment import ScenarioHedge, Settings, run_experiment


def main(config, penalties):
    output = Path(__file__).resolve().parent/'output'
    output.mkdir(parents=True, exist_ok=True)
    args, kwargs = load_market(config)  # Solo preparazione condivisa; nessun modello NIG eseguito.
    kwargs["smile_policy"] = None  # Keep the existing common GBM valuation for this experiment.
    print('GBM di riferimento', flush=True)
    baseline = run_backtest_leg_hedging(*args, **kwargs)
    baseline.to_csv(output/'gbm.csv')
    report = {'gbm': metrics(baseline), 'experiments': {}}
    for penalty in penalties:
        print(f'Scenari: penalty={penalty}', flush=True)
        hedge = ScenarioHedge(Settings(penalty=penalty))
        frame = run_experiment(hedge, *args, **kwargs)
        diagnostics = pd.DataFrame(hedge.records).set_index('date')
        frame.to_csv(output/f'penalty_{penalty:g}.csv')
        diagnostics.to_csv(output/f'diagnostics_{penalty:g}.csv')
        np.testing.assert_array_equal(frame.collar_value_per_barrel, baseline.collar_value_per_barrel)
        if not np.isfinite(frame.hedged_pnl).all() or frame.accounting_error.abs().max() > 1e-6:
            raise ValueError('P&L o contabilità non validi')
        if not frame.filter(regex='held_.*quantity|position_').iloc[-1].eq(0).all():
            raise ValueError('Posizioni finali aperte')
        result = dict(settings=asdict(hedge.settings), **metrics(frame),
                      reasons=diagnostics.reason.value_counts().to_dict(),
                      changed_days=int(diagnostics.get('changed', pd.Series(dtype=float)).gt(0).sum()))
        result['mse_change_percent'] = 100*(result['mse']/report['gbm']['mse']-1)
        # Sottoperiodi descrittivi: il dataset è già noto, non è un nuovo test indipendente.
        result['by_quarter'] = {str(p): dict(gbm=metrics(baseline.loc[part.index]), scenario=metrics(part))
                               for p, part in frame.groupby(frame.index.to_period('Q'))}
        report['experiments'][str(penalty)] = result
        (output/'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps({k:v for k,v in result.items() if k != 'by_quarter'}, indent=2), flush=True)
    return report


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    add_data_args(parser)
    parser.add_argument('--penalties', type=float, nargs='+', default=[.5, 1., 2.])
    cli = parser.parse_args()
    main(selected_config(cli), cli.penalties)
